package dev.aether.mobile;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

/** JVM verification tests for AxmlPatcher and ApkV2Signer. */
public final class ApkExportTest {
    public static void main(String[] args) throws Exception {
        File work = args.length > 0 ? new File(args[0]) : new File(System.getProperty("java.io.tmpdir"));
        testSanitizePackageId();
        testStandaloneThemeHelpers();
        testAxmlPatchUtf16AndUtf8();
        testAlignedZipAndV2Sign(work);
    }

    private static void testStandaloneThemeHelpers() {
        assert "#0F766E".equals(StandaloneTheme.normalizeHex(" 0f766e "));
        assert "#C2451A".equals(StandaloneTheme.normalizeHex("#c2451a"));
        assert StandaloneTheme.normalizeHex("#12345") == null;
        assert StandaloneTheme.normalizeHex("#GGGGGG") == null;
        assert StandaloneTheme.normalizeHex("") == null;
        assert StandaloneTheme.normalizeHex(null) == null;

        int teal = StandaloneTheme.parseColor("#0F766E", StandaloneTheme.DEFAULT_ACCENT);
        assert teal == 0xFF0F766E;
        assert StandaloneTheme.parseColor("invalid", 0xFF123456) == 0xFF123456;

        int soft = StandaloneTheme.softTint(teal);
        assert (soft >>> 24) == 0xFF;
        assert StandaloneTheme.relativeLuminance(soft) > 0.7;

        assert StandaloneTheme.readableTextOn(0xFF051120) == 0xFFFFFFFF;
        assert StandaloneTheme.readableTextOn(0xFFFEF08A) == StandaloneTheme.DARK_INK;

        // Bright pastel yellow/cyan should be darkened on light backgrounds to >= 4.5:1 contrast.
        int readableYellow = StandaloneTheme.readableAccentTextOnLight(0xFFFEF08A);
        assert StandaloneTheme.contrastRatio(readableYellow, StandaloneTheme.WHITE) >= 4.5;
        assert StandaloneTheme.contrastRatio(readableYellow, StandaloneTheme.softTint(0xFFFEF08A)) >= 4.5;
        int readableDark = StandaloneTheme.readableAccentTextOnLight(0xFF0D5EA8);
        assert readableDark == 0xFF0D5EA8;

        // Every standalone preset must satisfy WCAG AA (>= 4.5:1) against both WHITE and its own softTint.
        for (String hex : StandaloneTheme.PRESET_HEX) {
            int color = StandaloneTheme.parseColor(hex, StandaloneTheme.DEFAULT_ACCENT);
            int readable = StandaloneTheme.readableAccentTextOnLight(color);
            int softBg = StandaloneTheme.softTint(color);
            assert StandaloneTheme.contrastRatio(readable, StandaloneTheme.WHITE) >= 4.5
                    : "Preset " + hex + " failed WHITE contrast";
            assert StandaloneTheme.contrastRatio(readable, softBg) >= 4.5
                    : "Preset " + hex + " failed softTint contrast";
        }
        // Forest (#15803D) previously dropped below 4.5:1 on its own softTint and must be darkened.
        int forest = StandaloneTheme.parseColor("#15803D", StandaloneTheme.DEFAULT_ACCENT);
        assert StandaloneTheme.readableAccentTextOnLight(forest) != forest;

        // AppTheme.VERMILION_TEXT (#B83C12) must satisfy >= 4.5:1 on white, surface, and VERMILION_SOFT.
        assert StandaloneTheme.contrastRatio(0xFFB83C12, StandaloneTheme.WHITE) >= 4.5;
        assert StandaloneTheme.contrastRatio(0xFFB83C12, 0xFFF2F5FA) >= 4.5;
        assert StandaloneTheme.contrastRatio(0xFFB83C12, 0xFFFCEEE8) >= 4.5;
    }

    private static void testSanitizePackageId() {
        assert "dev.aether.app.house_price".equals(AxmlPatcher.sanitizePackageId("house_price"));
        String hyphen = AxmlPatcher.sanitizePackageId("house-price-v2");
        assert hyphen.startsWith("dev.aether.app.house_price_v2_");
        String digit = AxmlPatcher.sanitizePackageId("99bottles");
        assert digit.startsWith("dev.aether.app.m_99bottles_");
        String longId = AxmlPatcher.sanitizePackageId("a_very_long_project_identifier_that_keeps_going_past_limit");
        assert longId.startsWith("dev.aether.app.");
        assert longId.length() <= 55;
    }

    private static void testAxmlPatchUtf16AndUtf8() throws Exception {
        byte[] sample16 = buildSyntheticAxml(new String[] {"AetherML", "dev.aether.mobile", "aether"}, false);
        Map<String, String> rep = new LinkedHashMap<>();
        rep.put("AetherML", "House Value App");
        rep.put("dev.aether.mobile", "dev.aether.app.house");
        rep.put("aether", "aether-1234abcd");
        byte[] patched16 = AxmlPatcher.patch(sample16, rep);
        assert u32(patched16, 4) == patched16.length;

        byte[] sample8 = buildSyntheticAxml(new String[] {"AetherML", "dev.aether.mobile", "aether"}, true);
        byte[] patched8 = AxmlPatcher.patch(sample8, rep);
        assert u32(patched8, 4) == patched8.length;

        String asUtf16 = new String(patched16, StandardCharsets.UTF_16LE);
        assert asUtf16.contains("House Value App");
        assert asUtf16.contains("dev.aether.app.house");
        assert asUtf16.contains("aether-1234abcd");
        assert !asUtf16.contains("AetherML");

        String asUtf8 = new String(patched8, StandardCharsets.UTF_8);
        assert asUtf8.contains("House Value App");
        assert asUtf8.contains("dev.aether.app.house");

        // Emoji round-trip through Modified UTF-8 (CESU-8) and app name sanitization.
        assert "Clean Name".equals(AxmlPatcher.sanitizeAppName("  Clean\u0000\n Name\u007F  ", "Fallback"));
        assert "Fallback".equals(AxmlPatcher.sanitizeAppName("\u0000\r\n   ", "Fallback"));
        String emojiName = "House \uD83C\uDFE0 App";
        Map<String, String> emojiRep = new LinkedHashMap<>();
        emojiRep.put("AetherML", emojiName);
        byte[] patchedEmoji8 = AxmlPatcher.patch(sample8, emojiRep);
        Map<String, String> backRep = new LinkedHashMap<>();
        backRep.put(emojiName, "Recovered");
        byte[] recovered8 = AxmlPatcher.patch(patchedEmoji8, backRep);
        assert new String(recovered8, StandardCharsets.UTF_8).contains("Recovered");

        // Corrupt out-of-bounds string count throws IOException cleanly.
        byte[] corrupt = sample8.clone();
        corrupt[8 + 8] = (byte) 0xFF;
        corrupt[8 + 9] = (byte) 0xFF;
        corrupt[8 + 10] = (byte) 0xFF;
        corrupt[8 + 11] = (byte) 0x7F;
        boolean threw = false;
        try {
            AxmlPatcher.patch(corrupt, rep);
        } catch (java.io.IOException expected) {
            threw = true;
        }
        assert threw;
    }

    private static void testAlignedZipAndV2Sign(File work) throws Exception {
        File unsignedApk = new File(work, "java_test_unsigned.apk");
        File signedApk = new File(work, "java_test_signed.apk");
        File resourcesFile = new File(work, "resources.arsc");
        File soFile = new File(work, "libonnxruntime.so");
        try (FileOutputStream out = new FileOutputStream(resourcesFile)) {
            out.write(new byte[] {2, 0, 12, 0, 1, 2, 3, 4, 5, 6, 7});
        }
        try (FileOutputStream out = new FileOutputStream(soFile)) {
            out.write(new byte[] {0x7f, 'E', 'L', 'F', 2, 1, 1, 0, 9, 10, 11, 12});
        }

        byte[] manifest = buildSyntheticAxml(new String[] {"Test App", "dev.aether.app.test"}, false);
        ApkV2Signer.ZipLayout layout;
        try (ApkV2Signer.AlignedZipWriter writer = new ApkV2Signer.AlignedZipWriter(unsignedApk)) {
            writer.addDeflatedBytes("AndroidManifest.xml", manifest);
            writer.addDeflatedBytes("assets/standalone/config.json",
                    "{\"mode\":\"standalone\"}\n".getBytes(StandardCharsets.UTF_8));
            writer.addStoredBytes("assets/standalone/icon.png",
                    new byte[] {(byte) 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A}, 4);
            writer.addStoredFile("resources.arsc", resourcesFile, 4);
            writer.addStoredFile("lib/arm64-v8a/libonnxruntime.so", soFile, 16384);
            layout = writer.finish();
        }

        File keyFile = new File(work, "test_key.pkcs8");
        File certFile = new File(work, "test_cert.der");
        ApkV2Signer.SigningIdentity identity = ApkV2Signer.loadOrCreateIdentity(keyFile, certFile);
        ApkV2Signer.SigningIdentity reloaded = ApkV2Signer.loadOrCreateIdentity(keyFile, certFile);
        assert java.util.Arrays.equals(identity.certDer, reloaded.certDer);

        // Overwrite keyFile with a different EC key to simulate a partial/mismatched write:
        // loadOrCreateIdentity must detect the mismatch and regenerate a consistent pair.
        File otherKey = new File(work, "other_key.pkcs8");
        File otherCert = new File(work, "other_cert.der");
        ApkV2Signer.SigningIdentity other = ApkV2Signer.loadOrCreateIdentity(otherKey, otherCert);
        try (FileOutputStream out = new FileOutputStream(keyFile)) {
            out.write(other.privateKey.getEncoded());
        }
        ApkV2Signer.SigningIdentity healed = ApkV2Signer.loadOrCreateIdentity(keyFile, certFile);
        assert !java.util.Arrays.equals(identity.certDer, healed.certDer);
        ApkV2Signer.signV2(unsignedApk, layout, signedApk, healed);

        // Verify stored data offsets and APK Sig Block 42 magic
        byte[] signedBytes = new byte[(int) signedApk.length()];
        try (FileInputStream in = new FileInputStream(signedApk)) {
            int got = 0;
            while (got < signedBytes.length) {
                int r = in.read(signedBytes, got, signedBytes.length - got);
                if (r == -1) break;
                got += r;
            }
        }
        String asLatin = new String(signedBytes, StandardCharsets.ISO_8859_1);
        assert asLatin.contains("APK Sig Block 42");

        long resOff = findDataOffset(signedBytes, "resources.arsc");
        long iconOff = findDataOffset(signedBytes, "assets/standalone/icon.png");
        long soOff = findDataOffset(signedBytes, "lib/arm64-v8a/libonnxruntime.so");
        assert resOff > 0 && resOff % 4 == 0;
        assert iconOff > 0 && iconOff % 4 == 0;
        assert soOff > 0 && soOff % 16384 == 0;

        try (ZipFile zf = new ZipFile(signedApk)) {
            ZipEntry e = zf.getEntry("lib/arm64-v8a/libonnxruntime.so");
            assert e != null && e.getMethod() == ZipEntry.STORED && e.getSize() == 12;
            ZipEntry m = zf.getEntry("AndroidManifest.xml");
            assert m != null && m.getMethod() == ZipEntry.DEFLATED;
        }
    }

    private static long findDataOffset(byte[] zipBytes, String name) {
        byte[] target = name.getBytes(StandardCharsets.UTF_8);
        for (int i = 0; i + 30 + target.length <= zipBytes.length; i++) {
            if (zipBytes[i] == 0x50 && zipBytes[i + 1] == 0x4B && zipBytes[i + 2] == 0x03 && zipBytes[i + 3] == 0x04) {
                int nameLen = (zipBytes[i + 26] & 0xFF) | ((zipBytes[i + 27] & 0xFF) << 8);
                int extraLen = (zipBytes[i + 28] & 0xFF) | ((zipBytes[i + 29] & 0xFF) << 8);
                if (nameLen == target.length) {
                    boolean match = true;
                    for (int k = 0; k < nameLen; k++) {
                        if (zipBytes[i + 30 + k] != target[k]) {
                            match = false;
                            break;
                        }
                    }
                    if (match) {
                        return i + 30L + nameLen + extraLen;
                    }
                }
            }
        }
        return -1;
    }

    private static byte[] buildSyntheticAxml(String[] strings, boolean utf8) throws Exception {
        ByteArrayOutputStream strData = new ByteArrayOutputStream();
        int[] offsets = new int[strings.length];
        for (int i = 0; i < strings.length; i++) {
            offsets[i] = strData.size();
            if (utf8) {
                byte[] b = strings[i].getBytes(StandardCharsets.UTF_8);
                strData.write(strings[i].length());
                strData.write(b.length);
                strData.write(b);
                strData.write(0);
            } else {
                byte[] b = strings[i].getBytes(StandardCharsets.UTF_16LE);
                int chars = strings[i].length();
                strData.write(chars & 0xFF);
                strData.write((chars >>> 8) & 0xFF);
                strData.write(b);
                strData.write(0);
                strData.write(0);
            }
        }
        while (strData.size() % 4 != 0) strData.write(0);
        int spHdrSize = 28;
        int stringsStart = spHdrSize + strings.length * 4;
        int spSize = stringsStart + strData.size();
        byte[] trailing = new byte[] {0, 1, 8, 0, 8, 0, 0, 0}; // dummy trailing XML chunk
        int totalSize = 8 + spSize + trailing.length;

        ByteArrayOutputStream out = new ByteArrayOutputStream(totalSize);
        // Root header
        write16(out, 0x0003);
        write16(out, 8);
        write32(out, totalSize);
        // String pool header
        write16(out, 0x0001);
        write16(out, spHdrSize);
        write32(out, spSize);
        write32(out, strings.length);
        write32(out, 0);
        write32(out, utf8 ? (1 << 8) : 0);
        write32(out, stringsStart);
        write32(out, 0);
        for (int off : offsets) write32(out, off);
        out.write(strData.toByteArray());
        out.write(trailing);
        return out.toByteArray();
    }

    private static int u32(byte[] b, int off) {
        return (b[off] & 0xFF)
                | ((b[off + 1] & 0xFF) << 8)
                | ((b[off + 2] & 0xFF) << 16)
                | ((b[off + 3] & 0xFF) << 24);
    }

    private static void write16(ByteArrayOutputStream out, int v) {
        out.write(v & 0xFF);
        out.write((v >>> 8) & 0xFF);
    }

    private static void write32(ByteArrayOutputStream out, int v) {
        out.write(v & 0xFF);
        out.write((v >>> 8) & 0xFF);
        out.write((v >>> 16) & 0xFF);
        out.write((v >>> 24) & 0xFF);
    }
}
