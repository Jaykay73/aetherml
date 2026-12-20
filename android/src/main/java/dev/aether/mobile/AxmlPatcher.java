package dev.aether.mobile;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Pure-Java patcher for compiled Android binary XML (AXML) string pools.
 * Replaces manifest strings (package name, app label, authorities, scheme) without needing AAPT2.
 */
final class AxmlPatcher {
    private static final int RES_XML_TYPE = 0x0003;
    private static final int RES_STRING_POOL_TYPE = 0x0001;
    private static final int UTF8_FLAG = 1 << 8;
    private static final int SORTED_FLAG = 1;

    private AxmlPatcher() {}

    static String sanitizeAppName(String raw, String fallback) {
        String cleaned = cleanAppName(raw);
        if (!cleaned.isEmpty()) {
            return cleaned;
        }
        String fb = cleanAppName(fallback);
        return fb.isEmpty() ? "AetherML App" : fb;
    }

    private static String cleanAppName(String raw) {
        if (raw == null) return "";
        StringBuilder sb = new StringBuilder(Math.min(raw.length(), 80));
        for (int i = 0; i < raw.length(); i++) {
            char c = raw.charAt(i);
            if (c < 0x20 || c == 0x7F) {
                continue;
            }
            sb.append(c);
        }
        String trimmed = sb.toString().trim();
        if (trimmed.length() > 80) {
            int cut = 80;
            if (Character.isHighSurrogate(trimmed.charAt(cut - 1))) {
                cut--;
            }
            trimmed = trimmed.substring(0, cut).trim();
        }
        return trimmed;
    }

    static String sanitizePackageId(String projectId) {
        String raw = projectId == null ? "" : projectId;
        String lower = raw.toLowerCase(Locale.ROOT);
        String cleaned = lower.replaceAll("[^a-z0-9_]+", "_")
                .replaceAll("_+", "_")
                .replaceAll("^_+|_+$", "");
        if (cleaned.isEmpty() || Character.isDigit(cleaned.charAt(0))) {
            cleaned = "m_" + cleaned;
        }
        String suffix = shortHash(raw, 6);
        String segment;
        if (cleaned.equals(lower) && cleaned.length() <= 32) {
            segment = cleaned;
        } else {
            String stem = cleaned.length() > 24 ? cleaned.substring(0, 24).replaceAll("_+$", "") : cleaned;
            if (stem.isEmpty()) {
                stem = "m";
            }
            segment = stem + "_" + suffix;
        }
        return "dev.aether.app." + segment;
    }

    static Map<String, String> standaloneReplacements(String appName, String appId) {
        Map<String, String> map = new LinkedHashMap<>();
        map.put("AetherML", appName);
        map.put("dev.aether.mobile", appId);
        map.put("dev.aether.mobile.DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION",
                appId + ".DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION");
        map.put("dev.aether.mobile.androidx-startup", appId + ".androidx-startup");
        map.put("dev.aether.mobile.fileprovider", appId + ".fileprovider");
        map.put("aether", "aether-" + shortHash(appId, 8));
        return map;
    }

    static byte[] patch(byte[] axml, Map<String, String> replacements) throws IOException {
        if (axml == null || axml.length < 36) {
            throw new IOException("Invalid AXML buffer.");
        }
        int xmlType = u16(axml, 0);
        int xmlHdrSize = u16(axml, 2);
        if (xmlType != RES_XML_TYPE || xmlHdrSize < 8) {
            throw new IOException("Unexpected AXML root chunk header.");
        }
        int spStart = xmlHdrSize;
        if (spStart + 28 > axml.length || u16(axml, spStart) != RES_STRING_POOL_TYPE) {
            throw new IOException("AXML string pool chunk missing.");
        }
        int spHdrSize = u16(axml, spStart + 2);
        long spChunkSizeL = u32Long(axml, spStart + 4);
        if (spHdrSize < 28 || spChunkSizeL < spHdrSize || spStart + spChunkSizeL > axml.length) {
            throw new IOException("Corrupt AXML string pool bounds.");
        }
        int spChunkSize = (int) spChunkSizeL;
        int spEnd = spStart + spChunkSize;

        long stringCountL = u32Long(axml, spStart + 8);
        long styleCountL = u32Long(axml, spStart + 12);
        int flags = u32(axml, spStart + 16);
        long stringsStartRelL = u32Long(axml, spStart + 20);
        long stylesStartRelL = u32Long(axml, spStart + 24);
        boolean utf8 = (flags & UTF8_FLAG) != 0;

        if (stringCountL > 1_000_000L || styleCountL > 1_000_000L) {
            throw new IOException("AXML string pool count exceeds safe limits.");
        }
        int stringCount = (int) stringCountL;
        int styleCount = (int) styleCountL;
        long offsetsEndL = (long) spStart + spHdrSize + (stringCountL + styleCountL) * 4L;
        if (offsetsEndL > spEnd) {
            throw new IOException("Corrupt AXML string/style offset table bounds.");
        }
        long stringsAbsL = spStart + stringsStartRelL;
        if (stringCount > 0 && (stringsAbsL < offsetsEndL || stringsAbsL > spEnd)) {
            throw new IOException("Corrupt AXML string data offset.");
        }
        long stylesAbsL = styleCount > 0 && stylesStartRelL > 0 ? spStart + stylesStartRelL : spEnd;
        if (stylesAbsL < stringsAbsL || stylesAbsL > spEnd) {
            throw new IOException("Corrupt AXML style data offset.");
        }
        int offsetsBase = spStart + spHdrSize;
        int stringsAbs = (int) stringsAbsL;
        int stylesAbs = (int) stylesAbsL;

        List<String> strings = new ArrayList<>(stringCount);
        for (int i = 0; i < stringCount; i++) {
            long entryRelL = u32Long(axml, offsetsBase + i * 4);
            long entryAbsL = stringsAbsL + entryRelL;
            if (entryAbsL < stringsAbsL || entryAbsL >= stylesAbs) {
                throw new IOException("Corrupt AXML string entry offset at index " + i + ".");
            }
            int entryAbs = (int) entryAbsL;
            String value = utf8 ? decodeUtf8(axml, entryAbs, stylesAbs) : decodeUtf16(axml, entryAbs, stylesAbs);
            String replacement = replacements.get(value);
            strings.add(replacement != null ? replacement : value);
        }

        ByteArrayOutputStream encodedStrings = new ByteArrayOutputStream();
        int[] newOffsets = new int[stringCount];
        for (int i = 0; i < stringCount; i++) {
            newOffsets[i] = encodedStrings.size();
            byte[] item = utf8 ? encodeUtf8(strings.get(i)) : encodeUtf16(strings.get(i));
            encodedStrings.write(item);
        }
        byte[] stringBytes = encodedStrings.toByteArray();

        int styleSectionLen = styleCount > 0 ? (spStart + spChunkSize) - stylesAbs : 0;
        int headerAndOffsets = spHdrSize + (stringCount + styleCount) * 4;
        int newStringsStart = headerAndOffsets;
        int paddedStringsEnd = newStringsStart + stringBytes.length;
        int newStylesStart = 0;
        int unpaddedTotal;
        if (styleSectionLen > 0) {
            while (paddedStringsEnd % 4 != 0) {
                paddedStringsEnd++;
            }
            newStylesStart = paddedStringsEnd;
            unpaddedTotal = newStylesStart + styleSectionLen;
        } else {
            unpaddedTotal = paddedStringsEnd;
        }
        int newSpChunkSize = (unpaddedTotal + 3) & ~3;

        int restLen = axml.length - (spStart + spChunkSize);
        int totalLen = spStart + newSpChunkSize + restLen;
        byte[] out = new byte[totalLen];

        // Copy XML root header and optional leading header padding
        System.arraycopy(axml, 0, out, 0, spStart);
        // Copy string pool header bytes
        System.arraycopy(axml, spStart, out, spStart, spHdrSize);
        putU32(out, spStart + 4, newSpChunkSize);
        putU32(out, spStart + 16, flags & ~SORTED_FLAG);
        putU32(out, spStart + 20, newStringsStart);
        putU32(out, spStart + 24, newStylesStart);

        for (int i = 0; i < stringCount; i++) {
            putU32(out, spStart + spHdrSize + i * 4, newOffsets[i]);
        }
        if (styleCount > 0) {
            System.arraycopy(axml, offsetsBase + stringCount * 4, out, spStart + spHdrSize + stringCount * 4,
                    styleCount * 4);
        }
        System.arraycopy(stringBytes, 0, out, spStart + newStringsStart, stringBytes.length);
        if (styleSectionLen > 0) {
            System.arraycopy(axml, stylesAbs, out, spStart + newStylesStart, styleSectionLen);
        }
        System.arraycopy(axml, spStart + spChunkSize, out, spStart + newSpChunkSize, restLen);
        putU32(out, 4, totalLen);
        return out;
    }

    private static String decodeUtf16(byte[] buf, int pos, int limit) throws IOException {
        if (pos + 2 > limit) {
            throw new IOException("Truncated UTF-16 string in AXML string pool.");
        }
        int hi = u16(buf, pos);
        int offset = pos + 2;
        int charLen;
        if ((hi & 0x8000) != 0) {
            if (offset + 2 > limit) {
                throw new IOException("Truncated UTF-16 length in AXML string pool.");
            }
            int lo = u16(buf, offset);
            offset += 2;
            charLen = ((hi & 0x7FFF) << 16) | lo;
        } else {
            charLen = hi;
        }
        if ((long) offset + (long) charLen * 2L > limit) {
            throw new IOException("UTF-16 string exceeds AXML string pool bounds.");
        }
        return new String(buf, offset, charLen * 2, StandardCharsets.UTF_16LE);
    }

    private static byte[] encodeUtf16(String value) {
        byte[] text = value.getBytes(StandardCharsets.UTF_16LE);
        int charLen = text.length / 2;
        ByteArrayOutputStream out = new ByteArrayOutputStream(text.length + 6);
        if (charLen > 0x7FFF) {
            writeU16(out, 0x8000 | ((charLen >>> 16) & 0x7FFF));
            writeU16(out, charLen & 0xFFFF);
        } else {
            writeU16(out, charLen);
        }
        out.write(text, 0, text.length);
        out.write(0);
        out.write(0);
        return out.toByteArray();
    }

    private static String decodeUtf8(byte[] buf, int pos, int limit) throws IOException {
        int p = pos;
        if (p >= limit) {
            throw new IOException("Truncated UTF-8 char length in AXML string pool.");
        }
        int b0 = buf[p++] & 0xFF;
        if ((b0 & 0x80) != 0) {
            if (p >= limit) {
                throw new IOException("Truncated UTF-8 char length in AXML string pool.");
            }
            p++;
        }
        if (p >= limit) {
            throw new IOException("Truncated UTF-8 byte length in AXML string pool.");
        }
        int len0 = buf[p++] & 0xFF;
        int byteLen;
        if ((len0 & 0x80) != 0) {
            if (p >= limit) {
                throw new IOException("Truncated UTF-8 byte length in AXML string pool.");
            }
            byteLen = ((len0 & 0x7F) << 8) | (buf[p++] & 0xFF);
        } else {
            byteLen = len0;
        }
        if (p + byteLen > limit) {
            throw new IOException("UTF-8 string exceeds AXML string pool bounds.");
        }
        return decodeModifiedUtf8(buf, p, byteLen);
    }

    private static String decodeModifiedUtf8(byte[] buf, int start, int byteLen) throws IOException {
        StringBuilder sb = new StringBuilder(byteLen);
        int end = start + byteLen;
        int p = start;
        while (p < end) {
            int b0 = buf[p++] & 0xFF;
            if ((b0 & 0x80) == 0) {
                sb.append((char) b0);
            } else if ((b0 & 0xE0) == 0xC0) {
                if (p >= end) throw new IOException("Truncated 2-byte UTF-8 sequence in AXML.");
                int b1 = buf[p++] & 0xFF;
                sb.append((char) (((b0 & 0x1F) << 6) | (b1 & 0x3F)));
            } else if ((b0 & 0xF0) == 0xE0) {
                if (p + 1 >= end) throw new IOException("Truncated 3-byte UTF-8 sequence in AXML.");
                int b1 = buf[p++] & 0xFF;
                int b2 = buf[p++] & 0xFF;
                sb.append((char) (((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)));
            } else if ((b0 & 0xF8) == 0xF0) {
                // Accept standard 4-byte UTF-8 defensively if encountered in source AXML.
                if (p + 2 >= end) throw new IOException("Truncated 4-byte UTF-8 sequence in AXML.");
                int b1 = buf[p++] & 0xFF;
                int b2 = buf[p++] & 0xFF;
                int b3 = buf[p++] & 0xFF;
                int cp = ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) | ((b2 & 0x3F) << 6) | (b3 & 0x3F);
                sb.appendCodePoint(cp);
            } else {
                throw new IOException("Invalid UTF-8 lead byte in AXML string pool.");
            }
        }
        return sb.toString();
    }

    private static byte[] encodeModifiedUtf8(String value) {
        ByteArrayOutputStream out = new ByteArrayOutputStream(value.length() * 2);
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            if (c >= 0x0001 && c <= 0x007F) {
                out.write(c);
            } else if (c <= 0x07FF) {
                out.write(0xC0 | ((c >> 6) & 0x1F));
                out.write(0x80 | (c & 0x3F));
            } else {
                out.write(0xE0 | ((c >> 12) & 0x0F));
                out.write(0x80 | ((c >> 6) & 0x3F));
                out.write(0x80 | (c & 0x3F));
            }
        }
        return out.toByteArray();
    }

    private static byte[] encodeUtf8(String value) throws IOException {
        int charLen = value.length();
        byte[] text = encodeModifiedUtf8(value);
        int byteLen = text.length;
        ByteArrayOutputStream out = new ByteArrayOutputStream(text.length + 5);
        writeVarLen8(out, charLen);
        writeVarLen8(out, byteLen);
        out.write(text, 0, text.length);
        out.write(0);
        return out.toByteArray();
    }

    private static void writeVarLen8(ByteArrayOutputStream out, int len) throws IOException {
        if (len < 0 || len > 0x7FFF) {
            throw new IOException("AXML UTF-8 string length out of range (max 32767): " + len);
        }
        if (len > 0x7F) {
            out.write(0x80 | ((len >>> 8) & 0x7F));
        }
        out.write(len & 0xFF);
    }

    static String shortHash(String text, int chars) {
        try {
            byte[] digest = MessageDigest.getInstance("SHA-256")
                    .digest((text == null ? "" : text).getBytes(StandardCharsets.UTF_8));
            StringBuilder hex = new StringBuilder(chars);
            for (int i = 0; hex.length() < chars && i < digest.length; i++) {
                hex.append(Character.forDigit((digest[i] >> 4) & 0xF, 16));
                if (hex.length() < chars) {
                    hex.append(Character.forDigit(digest[i] & 0xF, 16));
                }
            }
            return hex.toString();
        } catch (NoSuchAlgorithmException error) {
            throw new IllegalStateException(error);
        }
    }

    private static int u16(byte[] buf, int off) {
        return (buf[off] & 0xFF) | ((buf[off + 1] & 0xFF) << 8);
    }

    private static int u32(byte[] buf, int off) {
        return (buf[off] & 0xFF)
                | ((buf[off + 1] & 0xFF) << 8)
                | ((buf[off + 2] & 0xFF) << 16)
                | ((buf[off + 3] & 0xFF) << 24);
    }

    private static long u32Long(byte[] buf, int off) {
        return Integer.toUnsignedLong(u32(buf, off));
    }

    private static void putU32(byte[] buf, int off, int value) {
        buf[off] = (byte) (value & 0xFF);
        buf[off + 1] = (byte) ((value >>> 8) & 0xFF);
        buf[off + 2] = (byte) ((value >>> 16) & 0xFF);
        buf[off + 3] = (byte) ((value >>> 24) & 0xFF);
    }

    private static void writeU16(ByteArrayOutputStream out, int value) {
        out.write(value & 0xFF);
        out.write((value >>> 8) & 0xFF);
    }
}
