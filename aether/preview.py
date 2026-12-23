"""Serve one bundle over TLS to a phone that scanned the project QR."""

from datetime import datetime, timedelta, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import ipaddress
from pathlib import Path
import secrets
import shutil
import socket
import ssl
import sys
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import monotonic, sleep
from urllib.parse import quote, urlencode, urlsplit

from .compatibility import TARGET
from .android_profile import BUNDLE_LIMIT
from .schema import PipelineError
from .targets import preflight


DEFAULT_APP_URL = "https://jaykay73.github.io/aetherml/open.html"

LOCAL_NETWORKS = [ipaddress.ip_network(network) for network in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8",
)]

_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_LINK_LOCAL_NETWORK = ipaddress.ip_network("169.254.0.0/16")
_PRIVATE_B_NETWORK = ipaddress.ip_network("172.16.0.0/12")


def _looks_virtual_ipv4(address):
    if address.is_loopback:
        return False
    return (
        address in _PRIVATE_B_NETWORK
        or address in _LINK_LOCAL_NETWORK
        or address in _CGNAT_NETWORK
    )


def local_address(host):
    if host is None:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
            route.connect(("192.0.2.1", 9))
            host = route.getsockname()[0]
    try:
        address = ipaddress.IPv4Address(host)
    except ipaddress.AddressValueError as error:
        raise PipelineError("Use the laptop's IPv4 address on the same network as your phone.") from error
    if not any(address in network for network in LOCAL_NETWORKS):
        raise PipelineError("Use a private LAN or loopback IPv4 address for preview.")
    return address


def _certificate(address, folder):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "Aether local preview")])
    now = datetime.now(timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name).issuer_name(name).public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(hours=1))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(address)]), critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_file = folder / "certificate.pem"
    key_file = folder / "key.pem"
    cert_file.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
    ))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(cert_file, key_file)
    return context, certificate.fingerprint(hashes.SHA256()).hex()


def _requests(snapshot, token, expires, completed):
    lock = Lock()
    route = "/bundle/" + token
    size = snapshot.stat().st_size

    class Request(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path != route:
                self.send_error(404)
                return
            if not lock.acquire(blocking=False):
                self.send_error(409, "Download already in progress")
                return
            try:
                if completed.is_set() or monotonic() >= expires:
                    self.send_error(410, "Project QR expired")
                    return
                self.connection.settimeout(15)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(size))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with snapshot.open("rb") as source:
                    shutil.copyfileobj(source, self.wfile, length=65536)
                self.wfile.flush()
                completed.set()
            except OSError:
                pass
            finally:
                lock.release()

    return Request


class _PreviewServer(ThreadingHTTPServer):
    daemon_threads = False
    max_connections = 8

    def __init__(self, *args):
        self.connections = set()
        self.connections_lock = Lock()
        super().__init__(*args)

    def get_request(self):
        connection, address = self.socket.accept()
        connection.settimeout(5)
        try:
            return self.context.wrap_socket(connection, server_side=True, do_handshake_on_connect=False), address
        except OSError:
            connection.close()
            raise

    def process_request(self, request, address):
        with self.connections_lock:
            if len(self.connections) >= self.max_connections:
                request.close()
                return
            self.connections.add(request)
        try:
            super().process_request(request, address)
        except Exception:
            with self.connections_lock:
                self.connections.discard(request)
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            with self.connections_lock:
                self.connections.discard(request)

    def server_close(self):
        with self.connections_lock:
            for connection in self.connections:
                try:
                    connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        super().server_close()

    def handle_error(self, request, client_address):
        _, error, _ = sys.exc_info()
        if isinstance(error, (ConnectionResetError, BrokenPipeError, TimeoutError, ssl.SSLError, OSError)):
            host = client_address[0] if isinstance(client_address, tuple) and client_address else "client"
            print(f"Preview connection closed by {host}: {type(error).__name__}", file=sys.stderr)
            return
        super().handle_error(request, client_address)


def _can_encode_blocks(encoding):
    try:
        "\u2580\u2584\u2588".encode(encoding or "utf-8")
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def render_terminal_qr(payload, encoding=None):
    try:
        import qrcode
    except ImportError as error:
        raise PipelineError("Missing QR/TLS dependencies. Reinstall with: pip install aether-mobile") from error
    qr = qrcode.QRCode(border=2)
    qr.add_data(payload)
    qr.make(fit=True)
    target_encoding = sys.stdout.encoding if encoding is None else encoding
    if _can_encode_blocks(target_encoding):
        buffer = io.StringIO()
        qr.print_ascii(out=buffer, invert=True)
        return buffer.getvalue().rstrip("\n")
    return "\n".join(
        "".join("  " if cell else "##" for cell in row)
        for row in qr.get_matrix()
    )


def _validate_https_url(value, label, *, allow_fragment=True):
    parsed = urlsplit(value)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or (not allow_fragment and parsed.fragment)
    ):
        raise PipelineError(label)


def serve(
    bundle,
    host,
    port,
    qr_dir=None,
    seconds=300,
    install_url=None,
    target=TARGET,
    *,
    terminal_qr=False,
    app_url=None,
    stop_event=None,
):
    try:
        import qrcode
        import cryptography  # noqa: F401
    except ImportError as error:
        raise PipelineError("Missing QR/TLS dependencies. Reinstall with: pip install aether-mobile") from error
    if not 0 <= port <= 65535 or not 1 <= seconds <= 1800:
        raise PipelineError("Choose a valid port and a preview duration up to 1,800 seconds.")
    if install_url:
        _validate_https_url(install_url, "The install QR needs an HTTPS app installation page.")
    if app_url:
        _validate_https_url(
            app_url,
            "The app URL needs an HTTPS page URL without credentials or a fragment.",
            allow_fragment=False,
        )
    resolved_qr_dir = Path(qr_dir).resolve() if qr_dir is not None else None
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        snapshot = folder / "project.aether"
        with Path(bundle).open("rb") as source, snapshot.open("wb") as output:
            size = 0
            while chunk := source.read(1024 * 1024):
                size += len(chunk)
                if size > BUNDLE_LIMIT:
                    raise PipelineError("The project exceeds the Android download size limit.")
                output.write(chunk)
        manifest, report = preflight(snapshot, target)
        address = local_address(host)
        with snapshot.open("rb") as project_file:
            digest = hashlib.file_digest(project_file, "sha256").hexdigest()
        context, pin = _certificate(address, folder)
        token = secrets.token_urlsafe(24)
        completed = Event()
        expires = monotonic() + seconds
        handler = _requests(snapshot, token, expires, completed)
        with _PreviewServer((str(address), port), handler) as server:
            server.context = context
            server.timeout = 0.5
            url = f"https://{address}:{server.server_port}/bundle/{token}"
            project = manifest["project"]
            fields = {
                "url": url, "pin": pin, "sha256": digest,
                "name": project["name"], "version": project["version"],
            }
            runtime = report.get("runtime") or manifest.get("compatibility", {}).get("runtime")
            if runtime is not None:
                fields["runtime"] = f"{runtime['id']}@{runtime['version']}"
            pairing = "aether://import?" + urlencode(fields, quote_via=quote)
            if len(pairing) > 2048:
                raise PipelineError("The project name or version is too long for the Android QR code.")
            qr_payload = f"{app_url}#{pairing}" if app_url else pairing
            if len(qr_payload) > 2560:
                raise PipelineError("The combined app URL and project pairing link exceeds the QR size limit.")
            if resolved_qr_dir is not None:
                resolved_qr_dir.mkdir(parents=True, exist_ok=True)
                qr = resolved_qr_dir / "project-qr.png"
                qrcode.make(qr_payload, box_size=10, border=4).save(qr)
                if install_url:
                    install_qr = resolved_qr_dir / "install-qr.png"
                    qrcode.make(install_url, box_size=10, border=4).save(install_qr)
                    print(f"Install QR: {install_qr}", flush=True)
                print(f"Project QR: {qr}", flush=True)
            print(f"Listening on {address}:{server.server_port} for {seconds} seconds.", flush=True)
            if terminal_qr:
                runtime_label = f"{runtime['id']} {runtime['version']}" if runtime is not None else "unknown"
                print(
                    f"Serving {project['name']} v{project['version']} "
                    f"({runtime_label}, {size / (1024 * 1024):.2f} MiB)",
                    flush=True,
                )
                print(render_terminal_qr(qr_payload), flush=True)
                if app_url:
                    print("Scan with your phone camera (or AetherML -> Scan project QR).", flush=True)
                else:
                    print("Raw LAN QR: scan with AetherML -> Scan project QR.", flush=True)
                if _looks_virtual_ipv4(address):
                    print(
                        f"Note: {address} looks like a virtual/VPN adapter (Docker, WSL, or Tailscale). "
                        f"If your phone cannot connect, pass --host <your-wifi-ip>.",
                        flush=True,
                    )
                print(
                    f"Can't connect? Confirm same Wi-Fi & allow port {server.server_port} in your firewall, "
                    "or run 'aether package' and tap 'Import .aether file' in AetherML.",
                    flush=True,
                )
            while not completed.is_set() and (stop_event is None or not stop_event.is_set()) and monotonic() < expires:
                server.handle_request()
        if stop_event is not None and stop_event.is_set():
            print("File change detected; reloading bundle...", flush=True)
        else:
            print("Download finished." if completed.is_set() else "Project QR expired.", flush=True)
    return completed.is_set()


def collect_watch_paths(project_path, pipeline=None):
    """Return existing files (.py definition + referenced models/examples) to watch for changes."""
    root_file = Path(project_path).resolve()
    paths = {root_file}
    if pipeline is not None:
        base = pipeline.root
        for index, bound in enumerate(pipeline._steps):
            step = bound.step
            artifact_fn = getattr(step, "artifact", None)
            if callable(artifact_fn):
                candidate = base / artifact_fn(index)
                if candidate.is_file():
                    paths.add(candidate.resolve())
        for example in pipeline.examples:
            for item in pipeline.inputs:
                if item.kind in ("image", "audio"):
                    val = example.inputs.get(item.name)
                    if val is not None:
                        rel = val.path if hasattr(val, "path") else str(val)
                        candidate = base / rel
                        if candidate.is_file():
                            paths.add(candidate.resolve())
    return sorted(paths)


def _snapshot_mtimes(paths):
    snap = {}
    for path in paths:
        try:
            st = path.stat()
            snap[path] = (st.st_mtime_ns, st.st_size)
        except OSError:
            snap[path] = None
    return snap


def serve_watch(
    project_path,
    load_pipeline_fn,
    host,
    port,
    qr_dir=None,
    seconds=300,
    install_url=None,
    target=TARGET,
    *,
    terminal_qr=True,
    app_url=None,
    poll_interval=0.75,
):
    """Rebuild and re-serve automatically whenever the project definition or assets change."""
    source_path = Path(project_path).resolve()
    while True:
        watched = [source_path]
        pipeline = None
        bundle_dir = None
        stop_event = Event()
        reloaded = Event()
        try:
            if source_path.suffix.lower() == ".py":
                pipeline = load_pipeline_fn(source_path)
                watched = collect_watch_paths(source_path, pipeline)
                bundle_dir = TemporaryDirectory()
                bundle = pipeline.package(Path(bundle_dir.name) / "project.aether", target=None if target == "desktop" else target)
            else:
                bundle = source_path
            initial = _snapshot_mtimes(watched)

            def _monitor():
                while not stop_event.is_set():
                    sleep(poll_interval)
                    if _snapshot_mtimes(watched) != initial:
                        reloaded.set()
                        stop_event.set()
                        return

            watcher = Thread(target=_monitor, daemon=True)
            watcher.start()
            try:
                serve(
                    bundle, host, port, qr_dir, seconds, install_url, target,
                    terminal_qr=terminal_qr, app_url=app_url, stop_event=stop_event,
                )
            finally:
                stop_event.set()
                watcher.join(timeout=1.5)
            if not reloaded.is_set():
                return
        except (PipelineError, OSError, ImportError, ValueError, SyntaxError) as error:
            print(f"[watch] Build/serve error: {error}", flush=True)
            print("[watch] Waiting for file changes...", flush=True)
            baseline = _snapshot_mtimes(watched)
            while _snapshot_mtimes(watched) == baseline:
                sleep(poll_interval)
        finally:
            if bundle_dir is not None:
                bundle_dir.cleanup()
