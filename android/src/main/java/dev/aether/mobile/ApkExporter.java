package dev.aether.mobile;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.PorterDuff;
import android.graphics.PorterDuffXfermode;
import android.graphics.Rect;
import android.graphics.RectF;
import java.io.BufferedOutputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.security.GeneralSecurityException;
import java.security.MessageDigest;
import java.util.Enumeration;
import java.util.HashMap;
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

    private static final String[] DENSITY_NAMES = {"mdpi", "hdpi", "xhdpi", "xxhdpi", "xxxhdpi"};
    private static final int[] DENSITY_PX = {48, 72, 96, 144, 192};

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

    private static final class IconBundle {
        final Map<String, byte[]> entries;
        final byte[] inAppIconPng;

        IconBundle(Map<String, byte[]> entries, byte[] inAppIconPng) {
            this.entries = entries;
            this.inAppIconPng = inAppIconPng;
        }
    }

    static ExportSummary export(Context context, ProjectStore store, Project project,
            String customAppName, boolean showDevTools, File outputApk)
            throws IOException, JSONException, GeneralSecurityException {
        return export(context, store, project, customAppName, showDevTools, null, null, outputApk);
    }

    static ExportSummary export(
            Context context,
            ProjectStore store,
            Project project,
            String customAppName,
            boolean showDevTools,
            String accentColorHex,
            File customIconFile,
            File outputApk)
            throws IOException, JSONException, GeneralSecurityException {
        if (project == null) {
            throw new IOException("Open a project before exporting a standalone APK.");
        }
        String appName = (customAppName == null || customAppName.trim().isEmpty())
                ? project.name
                : customAppName.trim();
        String appId = AxmlPatcher.sanitizePackageId(project.id);
        Map<String, String> replacements = AxmlPatcher.standaloneReplacements(appName, appId);
        String normAccent = StandaloneTheme.normalizeHex(accentColorHex);
        IconBundle icons = (customIconFile != null && customIconFile.isFile())
                ? buildLauncherIconBundle(customIconFile, normAccent)
                : null;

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
            if (normAccent != null) {
                cfg.put("accent_color", normAccent);
            }
            if (icons != null) {
                cfg.put("icon_asset", StandaloneConfig.DEFAULT_ICON_ASSET);
            }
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
                    } else if (icons != null && icons.entries.containsKey(name)) {
                        byte[] replacement = icons.entries.get(name);
                        if (entry.getMethod() == ZipEntry.STORED) {
                            writer.addStoredBytes(name, replacement, ALIGN_STORED);
                        } else {
                            writer.addDeflatedBytes(name, replacement);
                        }
                    } else if (entry.getMethod() == ZipEntry.STORED) {
                        int align = name.startsWith("lib/") && name.endsWith(".so") ? ALIGN_NATIVE_LIB : ALIGN_STORED;
                        writer.addStoredFromZip(template, entry, align);
                    } else {
                        writer.addDeflatedFromZip(template, entry);
                    }
                }
                if (icons != null) {
                    writer.addStoredBytes("assets/" + StandaloneConfig.DEFAULT_ICON_ASSET,
                            icons.inAppIconPng, ALIGN_STORED);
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

    static Bitmap decodeSquareBitmap(File imageFile, int maxDim) throws IOException {
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        BitmapFactory.decodeFile(imageFile.getPath(), bounds);
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
            throw new IOException("Could not read the selected app icon image.");
        }
        BitmapFactory.Options opts = new BitmapFactory.Options();
        opts.inSampleSize = 1;
        int largest = Math.max(bounds.outWidth, bounds.outHeight);
        while (largest / opts.inSampleSize > maxDim) {
            opts.inSampleSize *= 2;
        }
        Bitmap decoded = BitmapFactory.decodeFile(imageFile.getPath(), opts);
        if (decoded == null) {
            throw new IOException("Could not decode the selected app icon image.");
        }
        int side = Math.min(decoded.getWidth(), decoded.getHeight());
        int x = (decoded.getWidth() - side) / 2;
        int y = (decoded.getHeight() - side) / 2;
        Bitmap square = Bitmap.createBitmap(side, side, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(square);
        Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
        canvas.drawBitmap(decoded, new Rect(x, y, x + side, y + side), new Rect(0, 0, side, side), paint);
        if (decoded != square) {
            decoded.recycle();
        }
        return square;
    }

    private static IconBundle buildLauncherIconBundle(File iconFile, String normAccent) throws IOException {
        Bitmap square = decodeSquareBitmap(iconFile, 1024);
        try {
            int side = square.getWidth();
            boolean hasTransparency = false;
            double lumSum = 0.0;
            int opaqueCount = 0;
            int step = Math.max(1, side / 32);
            for (int py = 0; py < side; py += step) {
                for (int px = 0; px < side; px += step) {
                    int pixel = square.getPixel(px, py);
                    int alpha = Color.alpha(pixel);
                    if (alpha < 250) {
                        hasTransparency = true;
                    }
                    if (alpha >= 200) {
                        lumSum += StandaloneTheme.relativeLuminance(pixel);
                        opaqueCount++;
                    }
                }
            }
            double avgOpaqueLum = opaqueCount > 0 ? (lumSum / opaqueCount) : 0.5;
            int bgColor;
            if (normAccent != null) {
                bgColor = StandaloneTheme.parseColor(normAccent, AppTheme.NAVY);
            } else if (hasTransparency) {
                bgColor = avgOpaqueLum < 0.45 ? Color.WHITE : AppTheme.NAVY;
            } else {
                bgColor = 0xFF000000 | (square.getPixel(0, 0) & 0x00FFFFFF);
            }

            Map<String, byte[]> entries = new HashMap<>();

            // Adaptive foreground (432x432) and background (432x432)
            Bitmap fg = Bitmap.createBitmap(432, 432, Bitmap.Config.ARGB_8888);
            Canvas fgCanvas = new Canvas(fg);
            Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
            if (hasTransparency) {
                int inset = (432 - 288) / 2;
                fgCanvas.drawBitmap(square, new Rect(0, 0, side, side),
                        new Rect(inset, inset, inset + 288, inset + 288), paint);
            } else {
                fgCanvas.drawBitmap(square, new Rect(0, 0, side, side),
                        new Rect(0, 0, 432, 432), paint);
            }
            byte[] fgBytes = encodePng(fg);
            fg.recycle();
            entries.put("res/drawable-nodpi-v4/ic_launcher_foreground.png", fgBytes);
            entries.put("res/drawable-nodpi/ic_launcher_foreground.png", fgBytes);

            Bitmap bg = Bitmap.createBitmap(432, 432, Bitmap.Config.ARGB_8888);
            bg.eraseColor(bgColor);
            byte[] bgBytes = encodePng(bg);
            bg.recycle();
            entries.put("res/drawable-nodpi-v4/ic_launcher_background.png", bgBytes);
            entries.put("res/drawable-nodpi/ic_launcher_background.png", bgBytes);

            for (int i = 0; i < DENSITY_NAMES.length; i++) {
                String density = DENSITY_NAMES[i];
                int px = DENSITY_PX[i];
                byte[] sqBytes = renderSquareIcon(square, px, hasTransparency, bgColor, 0.20f);
                byte[] rndBytes = renderRoundIcon(square, px, hasTransparency, bgColor);
                entries.put("res/mipmap-" + density + "-v4/ic_launcher.png", sqBytes);
                entries.put("res/mipmap-" + density + "/ic_launcher.png", sqBytes);
                entries.put("res/mipmap-" + density + "-v4/ic_launcher_round.png", rndBytes);
                entries.put("res/mipmap-" + density + "/ic_launcher_round.png", rndBytes);
            }

            byte[] inAppIconPng = renderInAppIcon(square, 192, hasTransparency, bgColor);
            return new IconBundle(entries, inAppIconPng);
        } finally {
            square.recycle();
        }
    }

    private static byte[] renderSquareIcon(
            Bitmap square, int size, boolean hasTransparency, int bgColor, float cornerRatio) {
        Bitmap out = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(out);
        Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
        int side = square.getWidth();
        if (hasTransparency) {
            Paint bgPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
            bgPaint.setColor(bgColor);
            float radius = size * cornerRatio;
            canvas.drawRoundRect(new RectF(0, 0, size, size), radius, radius, bgPaint);
            int fgSize = Math.round(size * 0.76f);
            int offset = (size - fgSize) / 2;
            canvas.drawBitmap(square, new Rect(0, 0, side, side),
                    new Rect(offset, offset, offset + fgSize, offset + fgSize), paint);
        } else {
            canvas.drawBitmap(square, new Rect(0, 0, side, side), new Rect(0, 0, size, size), paint);
        }
        byte[] bytes = encodePng(out);
        out.recycle();
        return bytes;
    }

    private static byte[] renderRoundIcon(Bitmap square, int size, boolean hasTransparency, int bgColor) {
        Bitmap out = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(out);
        int side = square.getWidth();
        float half = size * 0.5f;
        if (hasTransparency) {
            Paint bgPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
            bgPaint.setColor(bgColor);
            canvas.drawCircle(half, half, half, bgPaint);
            Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
            int fgSize = Math.round(size * 0.76f);
            int offset = (size - fgSize) / 2;
            canvas.drawBitmap(square, new Rect(0, 0, side, side),
                    new Rect(offset, offset, offset + fgSize, offset + fgSize), paint);
        } else {
            Paint maskPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
            maskPaint.setColor(Color.BLACK);
            canvas.drawCircle(half, half, half, maskPaint);
            Paint srcPaint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
            srcPaint.setXfermode(new PorterDuffXfermode(PorterDuff.Mode.SRC_IN));
            canvas.drawBitmap(square, new Rect(0, 0, side, side), new Rect(0, 0, size, size), srcPaint);
        }
        byte[] bytes = encodePng(out);
        out.recycle();
        return bytes;
    }

    private static byte[] renderInAppIcon(Bitmap square, int size, boolean hasTransparency, int bgColor) {
        if (hasTransparency) {
            return renderSquareIcon(square, size, true, bgColor, 0.22f);
        }
        Bitmap out = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(out);
        Paint maskPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        maskPaint.setColor(Color.BLACK);
        float radius = size * 0.22f;
        canvas.drawRoundRect(new RectF(0, 0, size, size), radius, radius, maskPaint);
        Paint srcPaint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
        srcPaint.setXfermode(new PorterDuffXfermode(PorterDuff.Mode.SRC_IN));
        canvas.drawBitmap(square, new Rect(0, 0, square.getWidth(), square.getHeight()),
                new Rect(0, 0, size, size), srcPaint);
        byte[] bytes = encodePng(out);
        out.recycle();
        return bytes;
    }

    private static byte[] encodePng(Bitmap bitmap) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        bitmap.compress(Bitmap.CompressFormat.PNG, 100, out);
        return out.toByteArray();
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
