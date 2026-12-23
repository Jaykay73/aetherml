"""Package a verified .aether project as a standalone signed Android APK."""

from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import secrets
import struct
from tempfile import NamedTemporaryFile, TemporaryDirectory
import urllib.error
import urllib.request
import zipfile
import zlib

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from cryptography.x509.oid import NameOID
from PIL import Image, ImageDraw, UnidentifiedImageError

from . import __version__
from .compatibility import TARGET
from .schema import SpecError
from .targets import preflight

PUBLISHER_CERT_SHA256 = "d54184e2846d552140d9ad1c678f626f853b5c56ba6cdce368051e741d628339"
TEMPLATE_MAX_BYTES = 128 * 1024 * 1024
TEMPLATE_RELEASE_URL = f"https://github.com/Jaykay73/aetherml/releases/download/v{__version__}/AetherML.apk"
TEMPLATE_RELEASE_URLS = (TEMPLATE_RELEASE_URL,)
ALIGN_NATIVE_LIB = 16384
ALIGN_STORED = 4
_CHUNK_SIZE = 1024 * 1024
_SIG_ECDSA_SHA256 = 0x0201
_APK_V2_BLOCK_ID = 0x7109871A
_APK_SIG_BLOCK_MAGIC = b"APK Sig Block 42"
_PACKAGE_SEGMENT_RE = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+$")
_HEX_COLOR_RE = re.compile(r"^#?([0-9a-fA-F]{6})$")
_LAUNCHER_DENSITIES = (
    ("mdpi", 48),
    ("hdpi", 72),
    ("xhdpi", 96),
    ("xxhdpi", 144),
    ("xxxhdpi", 192),
)


_DENSITY_DPI = {
    "mdpi": 160,
    "hdpi": 240,
    "xhdpi": 320,
    "xxhdpi": 480,
    "xxxhdpi": 640,
}
_DPI_TO_DENSITY = {dpi: name for name, dpi in _DENSITY_DPI.items()}
_RES_TABLE_TYPE = 0x0002
_RES_STRING_POOL_TYPE = 0x0001
_RES_TABLE_PACKAGE_TYPE = 0x0200
_RES_TABLE_TYPE_TYPE = 0x0201


def _read_arsc_string_pool(buf: bytes, start: int) -> list[str]:
    if start + 28 > len(buf):
        return []
    ctype, hdr_size, chunk_size = struct.unpack_from("<HHI", buf, start)
    if ctype != _RES_STRING_POOL_TYPE or hdr_size < 28 or start + chunk_size > len(buf):
        return []
    scount, _, flags, sstart, _ = struct.unpack_from("<IIIII", buf, start + 8)
    utf8 = bool(flags & (1 << 8))
    strings_abs = start + sstart
    offsets_base = start + hdr_size
    if offsets_base + scount * 4 > start + chunk_size:
        return []
    out: list[str] = []
    for i in range(scount):
        rel = struct.unpack_from("<I", buf, offsets_base + i * 4)[0]
        p = strings_abs + rel
        if p >= start + chunk_size:
            out.append("")
            continue
        if utf8:
            b0 = buf[p]
            p += 2 if (b0 & 0x80) else 1
            if p >= start + chunk_size:
                out.append("")
                continue
            l0 = buf[p]
            p += 1
            if l0 & 0x80:
                if p >= start + chunk_size:
                    out.append("")
                    continue
                blen = ((l0 & 0x7F) << 8) | buf[p]
                p += 1
            else:
                blen = l0
            out.append(buf[p:p + blen].decode("utf-8", errors="replace"))
        else:
            if p + 2 > start + chunk_size:
                out.append("")
                continue
            hi = struct.unpack_from("<H", buf, p)[0]
            p += 2
            if hi & 0x8000:
                if p + 2 > start + chunk_size:
                    out.append("")
                    continue
                lo = struct.unpack_from("<H", buf, p)[0]
                p += 2
                clen = ((hi & 0x7FFF) << 16) | lo
            else:
                clen = hi
            out.append(buf[p:p + clen * 2].decode("utf-16le", errors="replace"))
    return out


def _resolve_arsc_icon_overrides(icon_overrides: dict[str, bytes], arsc_bytes: bytes) -> dict[str, bytes]:
    """Map logical launcher icon PNGs onto the actual ZIP paths recorded in resources.arsc."""
    merged = dict(icon_overrides)
    if len(arsc_bytes) < 12:
        return merged
    root_type, root_hdr, root_size = struct.unpack_from("<HHI", arsc_bytes, 0)
    if root_type != _RES_TABLE_TYPE or root_hdr < 12 or root_size > len(arsc_bytes):
        return merged

    pos = root_hdr
    global_strings: list[str] = []
    while pos + 8 <= root_size:
        ctype, chdr, csize = struct.unpack_from("<HHI", arsc_bytes, pos)
        if csize < 8 or pos + csize > root_size:
            break
        if ctype == _RES_STRING_POOL_TYPE:
            global_strings = _read_arsc_string_pool(arsc_bytes, pos)
        elif ctype == _RES_TABLE_PACKAGE_TYPE and chdr >= 284 and pos + 284 <= pos + csize:
            type_off, _, key_off = struct.unpack_from("<III", arsc_bytes, pos + 268)
            type_strings = _read_arsc_string_pool(arsc_bytes, pos + type_off)
            key_strings = _read_arsc_string_pool(arsc_bytes, pos + key_off)
            sub = pos + chdr
            pkg_end = pos + csize
            while sub + 8 <= pkg_end:
                st, shdr, ssize = struct.unpack_from("<HHI", arsc_bytes, sub)
                if ssize < 8 or sub + ssize > pkg_end:
                    break
                if st == _RES_TABLE_TYPE_TYPE and shdr >= 36 and sub + 36 <= sub + ssize:
                    tid, tflags, _, ecount, estart = struct.unpack_from("<BBHII", arsc_bytes, sub + 8)
                    density = struct.unpack_from("<H", arsc_bytes, sub + 34)[0]
                    tname = type_strings[tid - 1] if 1 <= tid <= len(type_strings) else ""
                    if tname in ("drawable", "mipmap"):
                        off_base = sub + shdr
                        for idx in range(ecount):
                            if tflags & 0x01:
                                if off_base + (idx + 1) * 4 > sub + ssize:
                                    break
                                _, off16 = struct.unpack_from("<HH", arsc_bytes, off_base + idx * 4)
                                eoff = off16 * 4
                            elif tflags & 0x02:
                                if off_base + (idx + 1) * 2 > sub + ssize:
                                    break
                                off16 = struct.unpack_from("<H", arsc_bytes, off_base + idx * 2)[0]
                                if off16 == 0xFFFF:
                                    continue
                                eoff = off16 * 4
                            else:
                                if off_base + (idx + 1) * 4 > sub + ssize:
                                    break
                                off32 = struct.unpack_from("<I", arsc_bytes, off_base + idx * 4)[0]
                                if off32 == 0xFFFFFFFF:
                                    continue
                                eoff = off32
                            epos = sub + estart + eoff
                            if epos + 8 > sub + ssize:
                                continue
                            esize, eflags = struct.unpack_from("<HH", arsc_bytes, epos)
                            if eflags & 0x0008:
                                key_idx = esize
                                dtype = (eflags >> 8) & 0xFF
                                data = struct.unpack_from("<I", arsc_bytes, epos + 4)[0]
                            elif eflags & 0x0001:
                                continue
                            else:
                                if epos + esize + 8 > sub + ssize:
                                    continue
                                key_idx = struct.unpack_from("<I", arsc_bytes, epos + 4)[0]
                                _, _, dtype, data = struct.unpack_from("<HBBI", arsc_bytes, epos + esize)
                            if dtype != 0x03 or not (0 <= key_idx < len(key_strings)) or not (0 <= data < len(global_strings)):
                                continue
                            kname = key_strings[key_idx]
                            res_path = global_strings[data]
                            if not res_path.lower().endswith(".png"):
                                continue
                            canonical = None
                            if tname == "drawable" and kname in ("ic_launcher_foreground", "ic_launcher_background"):
                                canonical = f"res/drawable-nodpi-v4/{kname}.png"
                            elif tname == "mipmap" and kname in ("ic_launcher", "ic_launcher_round"):
                                dname = _DPI_TO_DENSITY.get(density)
                                if dname is not None:
                                    canonical = f"res/mipmap-{dname}-v4/{kname}.png"
                            if canonical is not None and canonical in icon_overrides:
                                merged[res_path] = icon_overrides[canonical]
                sub += ssize
        pos += csize
    return merged


def normalize_hex_color(value: str) -> str:
    """Validate and canonicalize a 6-digit hex RGB color string to #RRGGBB."""
    raw = (value or "").strip()
    match = _HEX_COLOR_RE.match(raw)
    if not match:
        raise SpecError(f"Invalid --accent-color {value!r}: expected a 6-digit hex color like #0F766E.")
    return f"#{match.group(1).upper()}"


def _hex_to_rgba(hex_color: str) -> tuple[int, int, int, int]:
    norm = normalize_hex_color(hex_color)
    rgb = int(norm[1:], 16)
    return ((rgb >> 16) & 0xFF, (rgb >> 8) & 0xFF, rgb & 0xFF, 255)


def _relative_luminance(rgb: tuple[int, ...]) -> float:
    def _lin(ch: int) -> float:
        c = ch / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(rgb[0]) + 0.7152 * _lin(rgb[1]) + 0.0722 * _lin(rgb[2])


def _encode_png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _supersampled_circle_mask(size: int) -> Image.Image:
    scale = 4
    big = Image.new("L", (size * scale, size * scale), 0)
    draw = ImageDraw.Draw(big)
    draw.ellipse((0, 0, size * scale - 1, size * scale - 1), fill=255)
    return big.resize((size, size), Image.Resampling.LANCZOS)


def _supersampled_round_rect_mask(size: int, radius_ratio: float) -> Image.Image:
    scale = 4
    big = Image.new("L", (size * scale, size * scale), 0)
    draw = ImageDraw.Draw(big)
    rad = max(1, round(size * scale * radius_ratio))
    draw.rounded_rectangle((0, 0, size * scale - 1, size * scale - 1), radius=rad, fill=255)
    return big.resize((size, size), Image.Resampling.LANCZOS)


def _render_square_icon(
    square: Image.Image,
    size: int,
    has_transparency: bool,
    bg_rgba: tuple[int, int, int, int],
    radius_ratio: float,
) -> bytes:
    if has_transparency:
        mask = _supersampled_round_rect_mask(size, radius_ratio)
        canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        bg = Image.new("RGBA", (size, size), bg_rgba)
        canvas.paste(bg, (0, 0), mask)
        fg_size = max(1, round(size * 0.76))
        offset = (size - fg_size) // 2
        fg = square.resize((fg_size, fg_size), Image.Resampling.LANCZOS)
        canvas.paste(fg, (offset, offset), fg)
        return _encode_png(canvas)
    return _encode_png(square.resize((size, size), Image.Resampling.LANCZOS))


def _render_round_icon(
    square: Image.Image,
    size: int,
    has_transparency: bool,
    bg_rgba: tuple[int, int, int, int],
) -> bytes:
    mask = _supersampled_circle_mask(size)
    if has_transparency:
        canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        bg = Image.new("RGBA", (size, size), bg_rgba)
        canvas.paste(bg, (0, 0), mask)
        fg_size = max(1, round(size * 0.76))
        offset = (size - fg_size) // 2
        fg = square.resize((fg_size, fg_size), Image.Resampling.LANCZOS)
        canvas.paste(fg, (offset, offset), fg)
        return _encode_png(canvas)
    resized = square.resize((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(resized, (0, 0), mask)
    return _encode_png(canvas)


def _render_in_app_icon(
    square: Image.Image,
    size: int,
    has_transparency: bool,
    bg_rgba: tuple[int, int, int, int],
) -> bytes:
    if has_transparency:
        return _render_square_icon(square, size, True, bg_rgba, 0.22)
    mask = _supersampled_round_rect_mask(size, 0.22)
    resized = square.resize((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(resized, (0, 0), mask)
    return _encode_png(canvas)


def build_icon_assets(icon_path: Path, accent_color: str | None = None) -> tuple[dict[str, bytes], bytes]:
    """Build Android adaptive/legacy launcher icon PNGs and in-app brand icon from a source image."""
    path = Path(icon_path).resolve()
    if not path.is_file():
        raise SpecError(f"App icon not found: {icon_path}")
    try:
        with Image.open(path) as opened:
            rgba = opened.convert("RGBA")
    except (OSError, UnidentifiedImageError) as error:
        raise SpecError(f"Could not read app icon {icon_path}: {error}") from error

    w, h = rgba.size
    if w <= 0 or h <= 0:
        raise SpecError(f"Invalid app icon dimensions for {icon_path}.")
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    square = rgba.crop((left, top, left + side, top + side))

    step = max(1, side // 32)
    has_transparency = False
    lum_sum = 0.0
    opaque_count = 0
    pixels = square.load()
    for py in range(0, side, step):
        for px in range(0, side, step):
            r, g, b, a = pixels[px, py]
            if a < 250:
                has_transparency = True
            if a >= 200:
                lum_sum += _relative_luminance((r, g, b))
                opaque_count += 1
    avg_lum = (lum_sum / opaque_count) if opaque_count > 0 else 0.5

    if accent_color is not None:
        bg_rgba = _hex_to_rgba(accent_color)
    elif has_transparency:
        bg_rgba = (255, 255, 255, 255) if avg_lum < 0.45 else (0x05, 0x11, 0x20, 255)
    else:
        r0, g0, b0, _ = pixels[0, 0]
        bg_rgba = (r0, g0, b0, 255)

    entries: dict[str, bytes] = {}

    # Adaptive foreground (432x432) and background (432x432)
    if has_transparency:
        fg_canvas = Image.new("RGBA", (432, 432), (0, 0, 0, 0))
        fg_inner = square.resize((288, 288), Image.Resampling.LANCZOS)
        fg_canvas.paste(fg_inner, (72, 72), fg_inner)
        fg_bytes = _encode_png(fg_canvas)
    else:
        fg_bytes = _encode_png(square.resize((432, 432), Image.Resampling.LANCZOS))
    bg_bytes = _encode_png(Image.new("RGBA", (432, 432), bg_rgba))
    entries["res/drawable-nodpi-v4/ic_launcher_foreground.png"] = fg_bytes
    entries["res/drawable-nodpi/ic_launcher_foreground.png"] = fg_bytes
    entries["res/drawable-nodpi-v4/ic_launcher_background.png"] = bg_bytes
    entries["res/drawable-nodpi/ic_launcher_background.png"] = bg_bytes

    for density, px in _LAUNCHER_DENSITIES:
        sq_bytes = _render_square_icon(square, px, has_transparency, bg_rgba, 0.20)
        rnd_bytes = _render_round_icon(square, px, has_transparency, bg_rgba)
        entries[f"res/mipmap-{density}-v4/ic_launcher.png"] = sq_bytes
        entries[f"res/mipmap-{density}/ic_launcher.png"] = sq_bytes
        entries[f"res/mipmap-{density}-v4/ic_launcher_round.png"] = rnd_bytes
        entries[f"res/mipmap-{density}/ic_launcher_round.png"] = rnd_bytes

    in_app_icon_png = _render_in_app_icon(square, 192, has_transparency, bg_rgba)
    return entries, in_app_icon_png


def sanitize_app_id(project_id: str) -> str:
    """Derive a valid, collision-resistant Android applicationId from a project ID."""
    raw = project_id or ""
    lower = raw.lower()
    cleaned = re.sub(r"[^a-z0-9_]+", "_", lower)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"m_{cleaned}"
    suffix = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:6]
    if cleaned == lower and len(cleaned) <= 32:
        segment = cleaned
    else:
        stem = cleaned[:24].rstrip("_") or "m"
        segment = f"{stem}_{suffix}"
    return f"dev.aether.app.{segment}"


def validate_app_id(app_id: str) -> str:
    """Validate an explicit Android applicationId for standalone export."""
    value = (app_id or "").strip()
    if value == "dev.aether.mobile":
        raise SpecError("Standalone app ID cannot reuse dev.aether.mobile.")
    if len(value) > 80 or not _PACKAGE_SEGMENT_RE.match(value):
        raise SpecError(
            "Invalid --app-id: use dot-separated lowercase segments (e.g. dev.aether.app.house_price)."
        )
    return value


def standalone_replacements(app_name: str, app_id: str) -> dict[str, str]:
    """Return the exact AXML string-pool replacements for standalone packaging."""
    short = hashlib.sha256(app_id.encode("utf-8")).hexdigest()[:8]
    return {
        "AetherML": app_name,
        "dev.aether.mobile": app_id,
        "dev.aether.mobile.DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION": (
            f"{app_id}.DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION"
        ),
        "dev.aether.mobile.androidx-startup": f"{app_id}.androidx-startup",
        "dev.aether.mobile.fileprovider": f"{app_id}.fileprovider",
        "aether": f"aether-{short}",
    }


def _decode_utf16(buf: bytes, pos: int) -> str:
    hi = struct.unpack_from("<H", buf, pos)[0]
    offset = pos + 2
    if hi & 0x8000:
        lo = struct.unpack_from("<H", buf, offset)[0]
        offset += 2
        char_len = ((hi & 0x7FFF) << 16) | lo
    else:
        char_len = hi
    return buf[offset:offset + char_len * 2].decode("utf-16-le")


def _encode_utf16(value: str) -> bytes:
    raw = value.encode("utf-16-le")
    char_len = len(raw) // 2
    if char_len > 0x7FFF:
        header = struct.pack("<HH", 0x8000 | ((char_len >> 16) & 0x7FFF), char_len & 0xFFFF)
    else:
        header = struct.pack("<H", char_len)
    return header + raw + b"\x00\x00"


def _decode_utf8(buf: bytes, pos: int) -> str:
    p = pos
    if buf[p] & 0x80:
        p += 2
    else:
        p += 1
    b0 = buf[p]
    p += 1
    if b0 & 0x80:
        byte_len = ((b0 & 0x7F) << 8) | buf[p]
        p += 1
    else:
        byte_len = b0
    return buf[p:p + byte_len].decode("utf-8")


def _write_varlen8(value: int) -> bytes:
    if value > 0x7F:
        return bytes((0x80 | ((value >> 8) & 0x7F), value & 0xFF))
    return bytes((value & 0xFF,))


def _encode_utf8(value: str) -> bytes:
    raw = value.encode("utf-8")
    utf16_len = len(value.encode("utf-16-le")) // 2
    return _write_varlen8(utf16_len) + _write_varlen8(len(raw)) + raw + b"\x00"


def patch_axml(data: bytes, replacements: dict[str, str]) -> bytes:
    """Patch string entries inside a compiled Android binary XML (AXML) buffer."""
    if len(data) < 36:
        raise SpecError("Invalid compiled AndroidManifest.xml (too small).")
    xml_type, xml_hdr_size, _ = struct.unpack_from("<HHI", data, 0)
    if xml_type != 0x0003 or xml_hdr_size < 8:
        raise SpecError("Unexpected binary AndroidManifest.xml root header.")

    sp_start = xml_hdr_size
    sp_type, sp_hdr_size, sp_chunk_size = struct.unpack_from("<HHI", data, sp_start)
    if sp_type != 0x0001 or sp_hdr_size < 28 or sp_start + sp_chunk_size > len(data):
        raise SpecError("Corrupt AXML string pool chunk.")

    string_count, style_count, flags, strings_start_rel, styles_start_rel = struct.unpack_from(
        "<IIIII", data, sp_start + 8
    )
    utf8 = bool(flags & (1 << 8))
    offsets_base = sp_start + sp_hdr_size
    strings_abs = sp_start + strings_start_rel
    styles_abs = (sp_start + styles_start_rel) if (style_count > 0 and styles_start_rel > 0) else (sp_start + sp_chunk_size)

    decoder = _decode_utf8 if utf8 else _decode_utf16
    encoder = _encode_utf8 if utf8 else _encode_utf16

    strings = []
    for i in range(string_count):
        rel = struct.unpack_from("<I", data, offsets_base + i * 4)[0]
        val = decoder(data, strings_abs + rel)
        strings.append(replacements.get(val, val))

    encoded_parts = []
    new_offsets = []
    cursor = 0
    for s in strings:
        new_offsets.append(cursor)
        item = encoder(s)
        encoded_parts.append(item)
        cursor += len(item)
    string_bytes = b"".join(encoded_parts)

    style_section = data[styles_abs:sp_start + sp_chunk_size] if style_count > 0 else b""
    new_strings_start = sp_hdr_size + (string_count + style_count) * 4
    padded_strings_end = new_strings_start + len(string_bytes)
    pad_before_styles = (4 - (padded_strings_end % 4)) % 4 if style_section else 0
    new_styles_start = (padded_strings_end + pad_before_styles) if style_section else 0
    unpadded_total = (new_styles_start + len(style_section)) if style_section else padded_strings_end
    sp_tail_pad = (4 - (unpadded_total % 4)) % 4
    new_sp_chunk_size = unpadded_total + sp_tail_pad

    sp_header = bytearray(data[sp_start:sp_start + sp_hdr_size])
    struct.pack_into("<I", sp_header, 4, new_sp_chunk_size)
    struct.pack_into("<I", sp_header, 16, flags & ~1)
    struct.pack_into("<I", sp_header, 20, new_strings_start)
    struct.pack_into("<I", sp_header, 24, new_styles_start)

    new_offsets_bytes = struct.pack(f"<{string_count}I", *new_offsets) if string_count else b""
    style_offsets_bytes = data[offsets_base + string_count * 4:offsets_base + (string_count + style_count) * 4]

    rest = data[sp_start + sp_chunk_size:]
    out = bytearray()
    out.extend(data[:sp_start])
    out.extend(sp_header)
    out.extend(new_offsets_bytes)
    out.extend(style_offsets_bytes)
    out.extend(string_bytes)
    out.extend(b"\x00" * pad_before_styles)
    out.extend(style_section)
    out.extend(b"\x00" * sp_tail_pad)
    out.extend(rest)
    struct.pack_into("<I", out, 4, len(out))
    return bytes(out)


def _write_file_atomic(path: Path, data: bytes, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as tf:
        tmp_path = Path(tf.name)
        tf.write(data)
    try:
        if mode is not None and os.name == "posix":
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def load_or_create_signing_identity(
    key_path: Path | None = None,
    cert_path: Path | None = None,
) -> tuple[ec.EllipticCurvePrivateKey, bytes, bytes]:
    """Load user or cached EC P-256 key and X.509 v3 DER certificate, creating one if absent."""
    if (key_path is None) != (cert_path is None):
        raise SpecError("Supply both --key and --cert together, or omit both to use the cached local key.")
    default_dir = Path.home() / ".aetherml"
    k_path = Path(key_path) if key_path else default_dir / "standalone-signing-key.pem"
    c_path = Path(cert_path) if cert_path else default_dir / "standalone-signing-cert.pem"

    if key_path is not None and not k_path.is_file():
        raise SpecError(f"Signing private key not found: {k_path}")
    if cert_path is not None and not c_path.is_file():
        raise SpecError(f"Signing certificate not found: {c_path}")

    if k_path.is_file() and c_path.is_file():
        try:
            private_key = serialization.load_pem_private_key(k_path.read_bytes(), password=None)
        except TypeError as err:
            raise SpecError(
                f"Signing private key {k_path} appears to be password-encrypted; supply an unencrypted PEM key."
            ) from err
        except (ValueError, OSError) as err:
            raise SpecError(f"Could not load signing private key {k_path}: {err}") from err
        try:
            cert = x509.load_pem_x509_certificate(c_path.read_bytes())
        except (ValueError, OSError) as err:
            raise SpecError(f"Could not load signing certificate {c_path}: {err}") from err
        if not isinstance(private_key, ec.EllipticCurvePrivateKey) or not isinstance(
            private_key.curve, ec.SECP256R1
        ):
            raise SpecError("Standalone APK signing requires an EC P-256 (SECP256R1) private key.")
        key_spki = private_key.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        cert_spki = cert.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        if key_spki != cert_spki:
            raise SpecError("Signing private key does not match the provided certificate.")
        return (
            private_key,
            cert.public_bytes(serialization.Encoding.DER),
            cert_spki,
        )

    private_key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.now(timezone.utc)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "AetherML Standalone")])
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=365 * 25))
        .sign(private_key, hashes.SHA256())
    )
    k_path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        os.chmod(k_path.parent, 0o700)
    _write_file_atomic(
        k_path,
        private_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
        mode=0o600,
    )
    _write_file_atomic(c_path, cert.public_bytes(serialization.Encoding.PEM), mode=0o644)
    return (
        private_key,
        cert.public_bytes(serialization.Encoding.DER),
        private_key.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        ),
    )


def _should_skip_entry(name: str, keep_runtime: str) -> bool:
    if name.startswith("META-INF/"):
        upper = name.upper()
        if upper == "META-INF/MANIFEST.MF" or upper.endswith((".SF", ".RSA", ".DSA", ".EC")):
            return True
    if name.startswith("assets/standalone/") or name.startswith("assets/demo/"):
        return True
    if name.startswith("lib/") and name.endswith(".so"):
        if keep_runtime == "onnx" and name.endswith("/libtensorflowlite_jni.so"):
            return True
        if keep_runtime == "litert" and (
            name.endswith("/libonnxruntime.so") or name.endswith("/libonnxruntime4j_jni.so")
        ):
            return True
    return False


def _raw_deflate(data: bytes) -> bytes:
    comp = zlib.compressobj(level=zlib.Z_BEST_COMPRESSION, method=zlib.DEFLATED, wbits=-zlib.MAX_WBITS)
    return comp.compress(data) + comp.flush()


class _AlignedZipWriter:
    def __init__(self, path: Path):
        self._fp = open(path, "wb")
        self._offset = 0
        self._records: list[tuple[bytes, int, int, int, int, int]] = []

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.close()

    def __enter__(self) -> "_AlignedZipWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _write(self, chunk: bytes) -> None:
        self._fp.write(chunk)
        self._offset += len(chunk)

    def _write_lfh(self, name_bytes: bytes, method: int, crc: int, comp_size: int, uncomp_size: int, align: int) -> int:
        lfh_offset = self._offset
        extra_len = 0
        if method == 0 and align > 1:
            data_pos = lfh_offset + 30 + len(name_bytes)
            rem = data_pos % align
            if rem != 0:
                extra_len = align - rem
        header = struct.pack(
            "<IHHHHHIIIHH",
            0x04034B50,
            20,
            0x0800,
            method,
            0,
            0x0021,
            crc,
            comp_size,
            uncomp_size,
            len(name_bytes),
            extra_len,
        )
        self._write(header)
        self._write(name_bytes)
        if extra_len:
            self._write(b"\x00" * extra_len)
        return lfh_offset

    def add_stored_stream(self, name: str, src_fp, size: int, crc: int, align: int) -> None:
        name_bytes = name.encode("utf-8")
        lfh_offset = self._write_lfh(name_bytes, 0, crc, size, size, align)
        copied = 0
        while True:
            buf = src_fp.read(65536)
            if not buf:
                break
            self._write(buf)
            copied += len(buf)
        if copied != size:
            raise SpecError(f"Short read copying ZIP entry {name!r}.")
        self._records.append((name_bytes, 0, crc, size, size, lfh_offset))

    def add_stored_bytes(self, name: str, raw: bytes, align: int) -> None:
        name_bytes = name.encode("utf-8")
        crc = zlib.crc32(raw) & 0xFFFFFFFF
        lfh_offset = self._write_lfh(name_bytes, 0, crc, len(raw), len(raw), align)
        self._write(raw)
        self._records.append((name_bytes, 0, crc, len(raw), len(raw), lfh_offset))

    def add_stored_file(self, name: str, file_path: Path, align: int) -> None:
        crc = 0
        size = 0
        with open(file_path, "rb") as fp:
            while True:
                buf = fp.read(65536)
                if not buf:
                    break
                crc = zlib.crc32(buf, crc)
                size += len(buf)
        with open(file_path, "rb") as fp:
            self.add_stored_stream(name, fp, size, crc & 0xFFFFFFFF, align)

    def add_deflated_bytes(self, name: str, raw: bytes) -> None:
        name_bytes = name.encode("utf-8")
        crc = zlib.crc32(raw) & 0xFFFFFFFF
        comp = _raw_deflate(raw)
        lfh_offset = self._write_lfh(name_bytes, 8, crc, len(comp), len(raw), 1)
        self._write(comp)
        self._records.append((name_bytes, 8, crc, len(comp), len(raw), lfh_offset))

    def finish(self) -> tuple[int, int, int]:
        cd_offset = self._offset
        for name_bytes, method, crc, comp_size, uncomp_size, lfh_offset in self._records:
            cd = struct.pack(
                "<IHHHHHHIIIHHHHHII",
                0x02014B50,
                20,
                20,
                0x0800,
                method,
                0,
                0x0021,
                crc,
                comp_size,
                uncomp_size,
                len(name_bytes),
                0,
                0,
                0,
                0,
                0,
                lfh_offset,
            )
            self._write(cd)
            self._write(name_bytes)
        eocd_offset = self._offset
        cd_size = eocd_offset - cd_offset
        eocd = struct.pack(
            "<IHHHHIIH",
            0x06054B50,
            0,
            0,
            len(self._records),
            len(self._records),
            cd_size,
            cd_offset,
            0,
        )
        self._write(eocd)
        total = self._offset
        self.close()
        return cd_offset, eocd_offset, total


def _lp32(payload: bytes) -> bytes:
    return struct.pack("<I", len(payload)) + payload


def _compute_v2_digest(apk_path: Path, cd_offset: int, eocd_offset: int, total_len: int) -> bytes:
    sections = (cd_offset, eocd_offset - cd_offset, total_len - eocd_offset)
    total_chunks = sum((s + _CHUNK_SIZE - 1) // _CHUNK_SIZE for s in sections)
    top_parts = [b"\x5a" + struct.pack("<I", total_chunks)]
    with open(apk_path, "rb") as fp:
        for sec_len in sections:
            rem = sec_len
            while rem > 0:
                want = min(_CHUNK_SIZE, rem)
                chunk = fp.read(want)
                if len(chunk) != want:
                    raise SpecError("Unexpected EOF hashing unsigned APK.")
                h = hashlib.sha256()
                h.update(b"\xa5" + struct.pack("<I", want))
                h.update(chunk)
                top_parts.append(h.digest())
                rem -= want
    return hashlib.sha256(b"".join(top_parts)).digest()


def sign_apk_v2(
    unsigned_path: Path,
    cd_offset: int,
    eocd_offset: int,
    total_len: int,
    output_path: Path,
    private_key: ec.EllipticCurvePrivateKey,
    cert_der: bytes,
    spki_der: bytes,
) -> None:
    """Sign an aligned unsigned APK using APK Signature Scheme v2."""
    content_digest = _compute_v2_digest(unsigned_path, cd_offset, eocd_offset, total_len)
    digests = _lp32(struct.pack("<I", _SIG_ECDSA_SHA256) + _lp32(content_digest))
    certs = _lp32(cert_der)
    signed_data = _lp32(digests) + _lp32(certs) + struct.pack("<I", 0)

    signature_bytes = private_key.sign(signed_data, ec.ECDSA(hashes.SHA256()))
    signatures = _lp32(struct.pack("<I", _SIG_ECDSA_SHA256) + _lp32(signature_bytes))
    signer = _lp32(signed_data) + _lp32(signatures) + _lp32(spki_der)
    v2_block = _lp32(_lp32(signer))

    pair_len = 4 + len(v2_block)
    size_of_block = 8 + pair_len + 8 + len(_APK_SIG_BLOCK_MAGIC)
    signing_block = (
        struct.pack("<QQI", size_of_block, pair_len, _APK_V2_BLOCK_ID)
        + v2_block
        + struct.pack("<Q", size_of_block)
        + _APK_SIG_BLOCK_MAGIC
    )

    with open(unsigned_path, "rb") as src:
        src.seek(eocd_offset)
        eocd = bytearray(src.read(total_len - eocd_offset))
    if len(eocd) < 22 or struct.unpack_from("<I", eocd, 0)[0] != 0x06054B50:
        raise SpecError("Invalid EOCD in generated APK.")
    struct.pack_into("<I", eocd, 16, cd_offset + len(signing_block))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(unsigned_path, "rb") as src, open(output_path, "wb") as dst:
        rem = cd_offset
        while rem > 0:
            buf = src.read(min(65536, rem))
            if not buf:
                raise SpecError("Unexpected EOF writing Section 1.")
            dst.write(buf)
            rem -= len(buf)
        dst.write(signing_block)
        rem = eocd_offset - cd_offset
        while rem > 0:
            buf = src.read(min(65536, rem))
            if not buf:
                raise SpecError("Unexpected EOF writing Central Directory.")
            dst.write(buf)
            rem -= len(buf)
        dst.write(eocd)


def _read_lp32(buf: bytes, pos: int) -> tuple[bytes, int]:
    if pos + 4 > len(buf):
        raise SpecError("Truncated length-prefixed field in APK Signature Scheme v2 block.")
    length = struct.unpack_from("<I", buf, pos)[0]
    end = pos + 4 + length
    if end > len(buf):
        raise SpecError("Invalid length-prefixed field in APK Signature Scheme v2 block.")
    return buf[pos + 4:end], end


def _compute_signed_v2_digest(
    apk_path: Path,
    block_start: int,
    cd_offset: int,
    eocd_offset: int,
    total_len: int,
    hash_alg: str,
) -> bytes:
    """Compute APK Signature Scheme v2 content digest over Sections 1, 3, and patched EOCD (Section 4)."""
    hash_fn = hashlib.sha256 if hash_alg == "sha256" else hashlib.sha512
    sec1_len = block_start
    sec3_len = eocd_offset - cd_offset
    sec4_len = total_len - eocd_offset
    total_chunks = sum((s + _CHUNK_SIZE - 1) // _CHUNK_SIZE for s in (sec1_len, sec3_len, sec4_len))
    top_parts = [b"\x5a" + struct.pack("<I", total_chunks)]

    with open(apk_path, "rb") as fp:
        # Section 1: [0, block_start)
        rem = sec1_len
        while rem > 0:
            want = min(_CHUNK_SIZE, rem)
            chunk = fp.read(want)
            if len(chunk) != want:
                raise SpecError("Unexpected EOF hashing APK Section 1.")
            h = hash_fn()
            h.update(b"\xa5" + struct.pack("<I", want))
            h.update(chunk)
            top_parts.append(h.digest())
            rem -= want

        # Section 3: Central Directory [cd_offset, eocd_offset)
        fp.seek(cd_offset)
        rem = sec3_len
        while rem > 0:
            want = min(_CHUNK_SIZE, rem)
            chunk = fp.read(want)
            if len(chunk) != want:
                raise SpecError("Unexpected EOF hashing APK Central Directory.")
            h = hash_fn()
            h.update(b"\xa5" + struct.pack("<I", want))
            h.update(chunk)
            top_parts.append(h.digest())
            rem -= want

        # Section 4: EOCD with cd_offset patched back to pre-signing block_start
        fp.seek(eocd_offset)
        eocd = bytearray(fp.read(sec4_len))
        if len(eocd) != sec4_len or len(eocd) < 22:
            raise SpecError("Unexpected EOF reading APK EOCD.")
        struct.pack_into("<I", eocd, 16, block_start)
        pos = 0
        while pos < len(eocd):
            chunk = bytes(eocd[pos:pos + _CHUNK_SIZE])
            h = hash_fn()
            h.update(b"\xa5" + struct.pack("<I", len(chunk)))
            h.update(chunk)
            top_parts.append(h.digest())
            pos += len(chunk)

    return hash_fn(b"".join(top_parts)).digest()


def _verify_v2_sig_bytes(public_key, alg_id: int, signature: bytes, signed_data: bytes) -> str | None:
    """Verify a single APK v2 signature entry; return digest hash name ('sha256'/'sha512') or None if unsupported."""
    try:
        if alg_id == 0x0101 and isinstance(public_key, rsa.RSAPublicKey):
            public_key.verify(
                signature, signed_data,
                padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
                hashes.SHA256(),
            )
            return "sha256"
        if alg_id == 0x0102 and isinstance(public_key, rsa.RSAPublicKey):
            public_key.verify(
                signature, signed_data,
                padding.PSS(mgf=padding.MGF1(hashes.SHA512()), salt_length=64),
                hashes.SHA512(),
            )
            return "sha512"
        if alg_id == 0x0103 and isinstance(public_key, rsa.RSAPublicKey):
            public_key.verify(signature, signed_data, padding.PKCS1v15(), hashes.SHA256())
            return "sha256"
        if alg_id == 0x0104 and isinstance(public_key, rsa.RSAPublicKey):
            public_key.verify(signature, signed_data, padding.PKCS1v15(), hashes.SHA512())
            return "sha512"
        if alg_id == 0x0201 and isinstance(public_key, ec.EllipticCurvePublicKey):
            public_key.verify(signature, signed_data, ec.ECDSA(hashes.SHA256()))
            return "sha256"
        if alg_id == 0x0202 and isinstance(public_key, ec.EllipticCurvePublicKey):
            public_key.verify(signature, signed_data, ec.ECDSA(hashes.SHA512()))
            return "sha512"
    except InvalidSignature as err:
        raise SpecError("Template APK v2 cryptographic signature verification failed.") from err
    return None


def verify_apk_v2_signature(apk_path: Path, expected_cert_sha256: str | None = PUBLISHER_CERT_SHA256) -> str:
    """Verify APK Signature Scheme v2 signature, content digest, and optional certificate SHA-256 pin."""
    path = Path(apk_path)
    if not path.is_file():
        raise SpecError(f"APK not found for signature verification: {path}")
    total_len = path.stat().st_size
    if total_len < 64:
        raise SpecError("Template APK is too small to contain an APK Signature Scheme v2 block.")

    tail_len = min(total_len, 65557)
    with open(path, "rb") as fp:
        fp.seek(total_len - tail_len)
        tail = fp.read(tail_len)
        eocd_rel = -1
        for pos in range(len(tail) - 22, -1, -1):
            if tail[pos:pos + 4] == b"PK\x05\x06":
                comment_len = struct.unpack_from("<H", tail, pos + 20)[0]
                if pos + 22 + comment_len == len(tail):
                    eocd_rel = pos
                    break
        if eocd_rel < 0:
            raise SpecError("Template APK is missing a valid ZIP End of Central Directory.")
        eocd_offset = total_len - tail_len + eocd_rel
        cd_size, cd_offset = struct.unpack_from("<II", tail, eocd_rel + 12)
        if cd_offset + cd_size != eocd_offset or cd_offset < 32:
            raise SpecError("Template APK Central Directory offset is inconsistent.")

        fp.seek(cd_offset - 24)
        footer = fp.read(24)
        footer_size = struct.unpack_from("<Q", footer, 0)[0]
        if footer[8:24] != _APK_SIG_BLOCK_MAGIC:
            raise SpecError("Template APK is missing an APK Signature Scheme v2 signing block.")
        block_start = cd_offset - (footer_size + 8)
        if block_start < 0 or footer_size < 24 or footer_size > 16 * 1024 * 1024:
            raise SpecError("Template APK signing block size is invalid.")
        fp.seek(block_start)
        header_size = struct.unpack("<Q", fp.read(8))[0]
        if header_size != footer_size:
            raise SpecError("Template APK signing block header/footer size mismatch.")
        pairs_bytes = fp.read(footer_size - 24)

    v2_block = None
    pos = 0
    while pos < len(pairs_bytes):
        if pos + 12 > len(pairs_bytes):
            raise SpecError("Corrupt APK Signing Block pair header.")
        pair_len = struct.unpack_from("<Q", pairs_bytes, pos)[0]
        pos += 8
        if pair_len < 4 or pos + pair_len > len(pairs_bytes):
            raise SpecError("Corrupt APK Signing Block pair length.")
        pair_id = struct.unpack_from("<I", pairs_bytes, pos)[0]
        pair_val = pairs_bytes[pos + 4:pos + pair_len]
        pos += pair_len
        if pair_id == _APK_V2_BLOCK_ID:
            v2_block = pair_val
    if v2_block is None:
        raise SpecError("Template APK does not contain an APK Signature Scheme v2 entry.")

    signers_blob, _ = _read_lp32(v2_block, 0)
    if not signers_blob:
        raise SpecError("Template APK v2 block contains no signers.")

    s_pos = 0
    digest_cache: dict[str, bytes] = {}
    verified_certs: list[str] = []
    while s_pos < len(signers_blob):
        signer_blob, s_pos = _read_lp32(signers_blob, s_pos)
        signed_data, off = _read_lp32(signer_blob, 0)
        signatures_blob, off = _read_lp32(signer_blob, off)
        spki_der, _ = _read_lp32(signer_blob, off)

        digests_blob, sd_off = _read_lp32(signed_data, 0)
        certs_blob, _ = _read_lp32(signed_data, sd_off)
        if not certs_blob:
            raise SpecError("Template APK v2 signer contains no certificate.")
        cert_der, _ = _read_lp32(certs_blob, 0)
        cert_sha256 = hashlib.sha256(cert_der).hexdigest()
        try:
            cert = x509.load_der_x509_certificate(cert_der)
        except ValueError as err:
            raise SpecError("Template APK v2 certificate could not be parsed.") from err
        cert_spki = cert.public_key().public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        )
        if cert_spki != spki_der:
            raise SpecError("Template APK v2 certificate public key does not match signer public key.")

        digests_by_alg: dict[int, bytes] = {}
        d_pos = 0
        while d_pos < len(digests_blob):
            item, d_pos = _read_lp32(digests_blob, d_pos)
            if len(item) < 8:
                raise SpecError("Malformed digest entry in APK v2 block.")
            alg_id = struct.unpack_from("<I", item, 0)[0]
            dig_val, _ = _read_lp32(item, 4)
            digests_by_alg[alg_id] = dig_val

        verified_any = False
        sig_pos = 0
        while sig_pos < len(signatures_blob):
            item, sig_pos = _read_lp32(signatures_blob, sig_pos)
            if len(item) < 8:
                raise SpecError("Malformed signature entry in APK v2 block.")
            alg_id = struct.unpack_from("<I", item, 0)[0]
            sig_bytes, _ = _read_lp32(item, 4)
            hash_alg = _verify_v2_sig_bytes(cert.public_key(), alg_id, sig_bytes, signed_data)
            if hash_alg is None:
                continue
            expected_dig = digests_by_alg.get(alg_id)
            if expected_dig is None:
                raise SpecError("Template APK v2 signature algorithm missing matching content digest.")
            actual_dig = digest_cache.get(hash_alg)
            if actual_dig is None:
                actual_dig = _compute_signed_v2_digest(
                    path, block_start, cd_offset, eocd_offset, total_len, hash_alg
                )
                digest_cache[hash_alg] = actual_dig
            if not secrets.compare_digest(actual_dig, expected_dig):
                raise SpecError("Template APK v2 content digest mismatch (file may be corrupted or tampered).")
            verified_any = True

        if not verified_any:
            raise SpecError("Template APK v2 signer uses no supported signature algorithm.")
        verified_certs.append(cert_sha256)

    if expected_cert_sha256 is not None:
        pin = expected_cert_sha256.strip().lower()
        if not any(secrets.compare_digest(c, pin) for c in verified_certs):
            raise SpecError(
                f"Template APK signing certificate fingerprint mismatch "
                f"(expected {pin}, got {', '.join(verified_certs)})."
            )
    return verified_certs[0]


def resolve_template_apk(template_apk: Path | None = None) -> Path:
    """Locate or download the signed base AetherML APK used as the standalone template."""
    if template_apk is not None:
        path = Path(template_apk).resolve()
        if not path.is_file():
            raise SpecError(f"Template APK not found: {path}")
        return path

    env_path = os.environ.get("AETHER_TEMPLATE_APK", "").strip()
    if env_path:
        path = Path(env_path).resolve()
        if path.is_file():
            return path

    repo_apk = Path(__file__).resolve().parent.parent / "android/build/outputs/apk/release/AetherML-release.apk"
    if repo_apk.is_file():
        return repo_apk

    cache_dir = Path.home() / ".aetherml" / "templates"
    cached = cache_dir / f"AetherML-v{__version__}.apk"
    if cached.is_file():
        try:
            verify_apk_v2_signature(cached, PUBLISHER_CERT_SHA256)
            return cached
        except SpecError:
            cached.unlink(missing_ok=True)

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    last_error: Exception | None = None
    for url in TEMPLATE_RELEASE_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": f"aether-mobile/{__version__}"})
            with NamedTemporaryFile(
                dir=cache_dir, prefix=f"AetherML-v{__version__}-", suffix=".apk.part", delete=False
            ) as tmp_fp:
                tmp_path = Path(tmp_fp.name)
                downloaded = 0
                with urllib.request.urlopen(req, timeout=60) as resp:
                    while chunk := resp.read(65536):
                        downloaded += len(chunk)
                        if downloaded > TEMPLATE_MAX_BYTES:
                            raise SpecError(
                                f"Downloaded template APK exceeded maximum allowed size ({TEMPLATE_MAX_BYTES} bytes)."
                            )
                        tmp_fp.write(chunk)
            verify_apk_v2_signature(tmp_path, PUBLISHER_CERT_SHA256)
            os.replace(tmp_path, cached)
            tmp_path = None
            return cached
        except (urllib.error.URLError, OSError, SpecError) as err:
            last_error = err
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            tmp_path = None
    raise SpecError(
        "Could not locate or verify the AetherML.apk template. "
        "Pass --template path/to/AetherML.apk for offline APK export."
        + (f" ({last_error})" if last_error else "")
    )


def export_standalone_apk(
    bundle_path: str | Path,
    output_path: str | Path | None = None,
    *,
    app_name: str | None = None,
    app_id: str | None = None,
    template_apk: str | Path | None = None,
    show_dev_tools: bool = False,
    icon_path: str | Path | None = None,
    accent_color: str | None = None,
    key_path: str | Path | None = None,
    cert_path: str | Path | None = None,
    target: str | None = TARGET,
) -> dict:
    """Repackage a verified .aether bundle into an installable standalone Android APK."""
    bundle = Path(bundle_path).resolve()
    if not bundle.is_file():
        raise SpecError(f"Bundle not found: {bundle}")

    norm_accent = normalize_hex_color(accent_color) if accent_color is not None else None
    icon_overrides: dict[str, bytes] = {}
    in_app_icon_png: bytes | None = None
    if icon_path is not None:
        icon_overrides, in_app_icon_png = build_icon_assets(Path(icon_path), norm_accent)

    report = preflight(bundle, target)[1]
    if not report.get("compatible"):
        reasons = "; ".join(item["message"] for item in report.get("findings", []) if item.get("status") != "ok")
        raise SpecError(reasons or "This bundle is not compatible with Android standalone export.", report=report)

    with zipfile.ZipFile(bundle) as bz:
        manifest = json.loads(bz.read("manifest.json").decode("utf-8"))
    proj_meta = manifest["project"]
    resolved_name = (app_name or "").strip() or proj_meta["name"]
    resolved_id = validate_app_id(app_id) if app_id else sanitize_app_id(proj_meta["id"])
    keep_runtime = (report.get("runtime") or {}).get("id") or ""
    replacements = standalone_replacements(resolved_name, resolved_id)

    template = resolve_template_apk(Path(template_apk) if template_apk else None)
    if output_path is None:
        slug = re.sub(r"[^a-z0-9]+", "-", resolved_name.lower()).strip("-") or "aether-model"
        out = Path.cwd() / f"{slug}-standalone.apk"
    else:
        out = Path(output_path).resolve()

    bundle_sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
    config_payload: dict[str, object] = {
        "mode": "standalone",
        "app_name": resolved_name,
        "show_dev_tools": bool(show_dev_tools),
        "bundle_asset": "standalone/project.aether",
        "bundle_sha256": bundle_sha,
    }
    if norm_accent is not None:
        config_payload["accent_color"] = norm_accent
    if in_app_icon_png is not None:
        config_payload["icon_asset"] = "standalone/icon.png"
    config_bytes = (json.dumps(config_payload, indent=2) + "\n").encode("utf-8")

    private_key, cert_der, spki_der = load_or_create_signing_identity(
        Path(key_path) if key_path else None,
        Path(cert_path) if cert_path else None,
    )

    launcher_icons_replaced = 0
    with TemporaryDirectory() as tmp:
        unsigned_path = Path(tmp) / "unsigned.apk"
        with _AlignedZipWriter(unsigned_path) as writer:
            with zipfile.ZipFile(template, "r") as tpl_zip:
                effective_icon_overrides = icon_overrides
                if icon_overrides and "resources.arsc" in tpl_zip.namelist():
                    effective_icon_overrides = _resolve_arsc_icon_overrides(
                        icon_overrides, tpl_zip.read("resources.arsc")
                    )
                for info in tpl_zip.infolist():
                    if info.is_dir() or _should_skip_entry(info.filename, keep_runtime):
                        continue
                    if info.filename == "AndroidManifest.xml":
                        patched = patch_axml(tpl_zip.read(info.filename), replacements)
                        writer.add_deflated_bytes("AndroidManifest.xml", patched)
                    elif info.filename in effective_icon_overrides:
                        replacement = effective_icon_overrides[info.filename]
                        launcher_icons_replaced += 1
                        if info.compress_type == zipfile.ZIP_STORED:
                            writer.add_stored_bytes(info.filename, replacement, ALIGN_STORED)
                        else:
                            writer.add_deflated_bytes(info.filename, replacement)
                    elif info.compress_type == zipfile.ZIP_STORED:
                        align = ALIGN_NATIVE_LIB if (info.filename.startswith("lib/") and info.filename.endswith(".so")) else ALIGN_STORED
                        with tpl_zip.open(info, "r") as member_fp:
                            writer.add_stored_stream(info.filename, member_fp, info.file_size, info.CRC, align)
                    else:
                        writer.add_deflated_bytes(info.filename, tpl_zip.read(info.filename))
            if in_app_icon_png is not None:
                writer.add_stored_bytes("assets/standalone/icon.png", in_app_icon_png, ALIGN_STORED)
            writer.add_stored_file("assets/standalone/project.aether", bundle, ALIGN_STORED)
            writer.add_deflated_bytes("assets/standalone/config.json", config_bytes)
            cd_offset, eocd_offset, total_len = writer.finish()

        sign_apk_v2(unsigned_path, cd_offset, eocd_offset, total_len, out, private_key, cert_der, spki_der)

    template_bytes = template.stat().st_size
    size_bytes = out.stat().st_size
    return {
        "output": str(out),
        "app_name": resolved_name,
        "app_id": resolved_id,
        "project_id": proj_meta["id"],
        "project_version": proj_meta["version"],
        "runtime": keep_runtime,
        "show_dev_tools": bool(show_dev_tools),
        "accent_color": norm_accent,
        "custom_icon": in_app_icon_png is not None,
        "launcher_icons_replaced": launcher_icons_replaced,
        "size_bytes": size_bytes,
        "template_bytes": template_bytes,
        "saved_bytes": template_bytes - size_bytes,
        "bundle_sha256": bundle_sha,
    }
