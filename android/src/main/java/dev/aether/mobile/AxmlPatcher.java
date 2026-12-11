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
        int spChunkSize = u32(axml, spStart + 4);
        if (spStart + spChunkSize > axml.length || spHdrSize < 28) {
            throw new IOException("Corrupt AXML string pool bounds.");
        }

        int stringCount = u32(axml, spStart + 8);
        int styleCount = u32(axml, spStart + 12);
        int flags = u32(axml, spStart + 16);
        int stringsStartRel = u32(axml, spStart + 20);
        int stylesStartRel = u32(axml, spStart + 24);
        boolean utf8 = (flags & UTF8_FLAG) != 0;

        int offsetsBase = spStart + spHdrSize;
        int stringsAbs = spStart + stringsStartRel;
        int stylesAbs = styleCount > 0 && stylesStartRel > 0 ? spStart + stylesStartRel : spStart + spChunkSize;

        List<String> strings = new ArrayList<>(stringCount);
        for (int i = 0; i < stringCount; i++) {
            int entryRel = u32(axml, offsetsBase + i * 4);
            String value = utf8 ? decodeUtf8(axml, stringsAbs + entryRel) : decodeUtf16(axml, stringsAbs + entryRel);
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

    private static String decodeUtf16(byte[] buf, int pos) {
        int hi = u16(buf, pos);
        int offset = pos + 2;
        int charLen;
        if ((hi & 0x8000) != 0) {
            int lo = u16(buf, offset);
            offset += 2;
            charLen = ((hi & 0x7FFF) << 16) | lo;
        } else {
            charLen = hi;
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

    private static String decodeUtf8(byte[] buf, int pos) {
        int p = pos;
        int b0 = buf[p++] & 0xFF;
        if ((b0 & 0x80) != 0) {
            p++;
        }
        int len0 = buf[p++] & 0xFF;
        int byteLen = (len0 & 0x80) != 0 ? (((len0 & 0x7F) << 8) | (buf[p++] & 0xFF)) : len0;
        return new String(buf, p, byteLen, StandardCharsets.UTF_8);
    }

    private static byte[] encodeUtf8(String value) {
        int charLen = value.length();
        byte[] text = value.getBytes(StandardCharsets.UTF_8);
        int byteLen = text.length;
        ByteArrayOutputStream out = new ByteArrayOutputStream(text.length + 5);
        writeVarLen8(out, charLen);
        writeVarLen8(out, byteLen);
        out.write(text, 0, text.length);
        out.write(0);
        return out.toByteArray();
    }

    private static void writeVarLen8(ByteArrayOutputStream out, int len) {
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
