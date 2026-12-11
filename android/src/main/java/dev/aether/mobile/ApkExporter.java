package dev.aether.mobile;

import android.content.Context;
import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.security.GeneralSecurityException;
import java.security.MessageDigest;
import java.util.Enumeration;
import java.util.Locale;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;
import org.json.JSONException;
import org.json.JSONObject;

/** Repackages the running AetherML APK into a signed standalone single-model APK on device. */
final class ApkExporter {
    private static final int ALIGN_NATIVE_LIB = 16384;
    private static final int ALIGN_STORED = 4;

    private ApkExporter() {}

    static final class ExportSummary {
        final String appName;
        final String appId;
        final long sizeBytes;
        final String strippedRuntime;

        ExportSummary(String appName, String appId, long sizeBytes, String strippedRuntime) {
            this.appName = appName;
            this.appId = appId;
            this.sizeBytes = sizeBytes;
            this.strippedRuntime = strippedRuntime;
        }
    }

    static ExportSummary export(Context context, ProjectStore store, Project project,
            String customAppName, boolean showDevTools, File outputApk)
            throws IOException, JSONException, GeneralSecurityException {
        if (project == null) {
            throw new IOException("Open a project before exporting a standalone APK.");
        }
        String appName = (customAppName == null || customAppName.trim().isEmpty())
                ? project.name
                : customAppName.trim();
        String appId = AxmlPatcher.sanitizePackageId(project.id);
        Map<String, String> replacements = AxmlPatcher.standaloneReplacements(appName, appId);

        File workDir = new File(context.getCacheDir(), "apk-export-work");
        if (!workDir.isDirectory() && !workDir.mkdirs()) {
            throw new IOException("Could not create temporary APK export workspace.");
        }
        File tempBundle = File.createTempFile("bundle-", ".aether", workDir);
        File tempUnsigned = File.createTempFile("unsigned-", ".apk", workDir);
        try {
            try (OutputStream bundleOut = new BufferedOutputStream(new FileOutputStream(tempBundle), 65536)) {
                store.writeProjectArchive(project, bundleOut);
            }
            String bundleSha = sha256File(tempBundle);
            JSONObject cfg = new JSONObject();
            cfg.put("mode", "standalone");
            cfg.put("app_name", appName);
            cfg.put("show_dev_tools", showDevTools);
            cfg.put("bundle_asset", StandaloneConfig.DEFAULT_BUNDLE_ASSET);
            cfg.put("bundle_sha256", bundleSha);
            byte[] cfgBytes = (cfg.toString(2) + "\n").getBytes(StandardCharsets.UTF_8);

            String runtimeId = project.adapter.id;
            String strippedRuntime = "onnx".equals(runtimeId) ? "LiteRT engine (~4.5 MB)"
                    : ("litert".equals(runtimeId) ? "ONNX Runtime (~18.5 MB)" : "");

            File sourceApk = new File(context.getApplicationInfo().sourceDir);
            ApkV2Signer.ZipLayout layout;
            try (ZipFile template = new ZipFile(sourceApk);
                    ApkV2Signer.AlignedZipWriter writer = new ApkV2Signer.AlignedZipWriter(tempUnsigned)) {
                for (Enumeration<? extends ZipEntry> it = template.entries(); it.hasMoreElements();) {
                    ZipEntry entry = it.nextElement();
                    String name = entry.getName();
                    if (entry.isDirectory() || shouldSkipEntry(name, runtimeId)) {
                        continue;
                    }
                    if ("AndroidManifest.xml".equals(name)) {
                        byte[] original = ApkV2Signer.readStream(template.getInputStream(entry));
                        byte[] patched = AxmlPatcher.patch(original, replacements);
                        writer.addDeflatedBytes("AndroidManifest.xml", patched);
                    } else if (entry.getMethod() == ZipEntry.STORED) {
                        int align = name.startsWith("lib/") && name.endsWith(".so") ? ALIGN_NATIVE_LIB : ALIGN_STORED;
                        writer.addStoredFromZip(template, entry, align);
                    } else {
                        writer.addDeflatedFromZip(template, entry);
                    }
                }
                writer.addStoredFile("assets/" + StandaloneConfig.DEFAULT_BUNDLE_ASSET, tempBundle, ALIGN_STORED);
                writer.addDeflatedBytes("assets/" + StandaloneConfig.CONFIG_ASSET, cfgBytes);
                layout = writer.finish();
            }

            File keyDir = new File(context.getFilesDir(), "signing");
            ApkV2Signer.SigningIdentity identity = ApkV2Signer.loadOrCreateIdentity(
                    new File(keyDir, "standalone-signing-key.pkcs8"),
                    new File(keyDir, "standalone-signing-cert.der"));
            File outParent = outputApk.getParentFile();
            if (outParent != null && !outParent.isDirectory() && !outParent.mkdirs()) {
                throw new IOException("Could not prepare output APK folder.");
            }
            ApkV2Signer.signV2(tempUnsigned, layout, outputApk, identity);
            return new ExportSummary(appName, appId, outputApk.length(), strippedRuntime);
        } finally {
            tempBundle.delete();
            tempUnsigned.delete();
        }
    }

    static String suggestedFilename(String name) {
        String slug = (name == null ? "model" : name).toLowerCase(Locale.ROOT)
                .replaceAll("[^a-z0-9]+", "-")
                .replaceAll("^-+|-+$", "");
        if (slug.isEmpty()) {
            slug = "aether-model";
        }
        return slug + "-standalone.apk";
    }

    private static boolean shouldSkipEntry(String name, String keepRuntime) {
        if (name.startsWith("META-INF/")) {
            String upper = name.toUpperCase(Locale.ROOT);
            if ("META-INF/MANIFEST.MF".equals(upper)
                    || upper.endsWith(".SF")
                    || upper.endsWith(".RSA")
                    || upper.endsWith(".DSA")
                    || upper.endsWith(".EC")) {
                return true;
            }
        }
        if (name.startsWith("assets/standalone/")) {
            return true;
        }
        if (name.startsWith("lib/") && name.endsWith(".so")) {
            if ("onnx".equals(keepRuntime) && name.endsWith("/libtensorflowlite_jni.so")) {
                return true;
            }
            if ("litert".equals(keepRuntime)
                    && (name.endsWith("/libonnxruntime.so") || name.endsWith("/libonnxruntime4j_jni.so"))) {
                return true;
            }
        }
        return false;
    }

    private static String sha256File(File file) throws IOException {
        MessageDigest digest = Pairing.sha256();
        byte[] buf = new byte[65536];
        try (FileInputStream in = new FileInputStream(file)) {
            int n;
            while ((n = in.read(buf)) != -1) {
                digest.update(buf, 0, n);
            }
        }
        return Pairing.hex(digest.digest());
    }
}
