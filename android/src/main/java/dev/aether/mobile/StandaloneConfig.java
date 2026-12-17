package dev.aether.mobile;

import android.content.Context;
import java.io.ByteArrayOutputStream;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import org.json.JSONException;
import org.json.JSONObject;

/** Reads optional standalone bundle configuration from APK assets. */
final class StandaloneConfig {
    static final String ASSET_DIR = "standalone";
    static final String CONFIG_ASSET = ASSET_DIR + "/config.json";
    static final String DEFAULT_BUNDLE_ASSET = ASSET_DIR + "/project.aether";
    static final String DEFAULT_ICON_ASSET = ASSET_DIR + "/icon.png";

    final boolean standalone;
    final String appName;
    final boolean showDevTools;
    final String bundleAsset;
    final String bundleSha256;
    final String accentColorHex;
    final int accentColor;
    final String iconAsset;

    StandaloneConfig(boolean standalone, String appName, boolean showDevTools, String bundleAsset, String bundleSha256) {
        this(standalone, appName, showDevTools, bundleAsset, bundleSha256, "", StandaloneTheme.DEFAULT_ACCENT, "");
    }

    StandaloneConfig(
            boolean standalone,
            String appName,
            boolean showDevTools,
            String bundleAsset,
            String bundleSha256,
            String accentColorHex,
            int accentColor,
            String iconAsset) {
        this.standalone = standalone;
        this.appName = appName;
        this.showDevTools = showDevTools;
        this.bundleAsset = bundleAsset;
        this.bundleSha256 = bundleSha256;
        this.accentColorHex = accentColorHex;
        this.accentColor = accentColor;
        this.iconAsset = iconAsset;
    }

    static StandaloneConfig normal() {
        return new StandaloneConfig(false, "AetherML", true, "", "", "", StandaloneTheme.DEFAULT_ACCENT, "");
    }

    static StandaloneConfig load(Context context) {
        try (InputStream stream = context.getAssets().open(CONFIG_ASSET)) {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            byte[] buf = new byte[4096];
            int count;
            while ((count = stream.read(buf)) != -1) {
                if (out.size() + count > 64 * 1024) {
                    return normal();
                }
                out.write(buf, 0, count);
            }
            JSONObject json = new JSONObject(new String(out.toByteArray(), StandardCharsets.UTF_8));
            if (!"standalone".equals(json.optString("mode"))) {
                return normal();
            }
            String appName = json.optString("app_name", "").trim();
            if (appName.isEmpty()) {
                appName = "AetherML App";
            }
            boolean devTools = json.optBoolean("show_dev_tools", false);
            String bundleAsset = json.optString("bundle_asset", DEFAULT_BUNDLE_ASSET).trim();
            if (bundleAsset.isEmpty()) {
                bundleAsset = DEFAULT_BUNDLE_ASSET;
            }
            String sha = json.optString("bundle_sha256", "").trim();
            String normHex = StandaloneTheme.normalizeHex(json.optString("accent_color", ""));
            int accentColor = normHex == null
                    ? StandaloneTheme.DEFAULT_ACCENT
                    : StandaloneTheme.parseColor(normHex, StandaloneTheme.DEFAULT_ACCENT);
            String accentHex = normHex == null ? "" : normHex;
            String iconAsset = json.optString("icon_asset", "").trim();
            return new StandaloneConfig(true, appName, devTools, bundleAsset, sha, accentHex, accentColor, iconAsset);
        } catch (FileNotFoundException missing) {
            return normal();
        } catch (IOException | JSONException ignored) {
            return normal();
        }
    }
}
