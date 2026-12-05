package dev.aether.mobile;

import android.annotation.TargetApi;
import android.app.ActivityManager;
import android.content.Context;
import android.os.Build;
import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import org.json.JSONException;
import org.json.JSONObject;

/** Collects device SoC/chip, CPU cores, and RAM telemetry for UI and JSON exports. */
final class DeviceSpecs {
    private DeviceSpecs() {}

    @TargetApi(Build.VERSION_CODES.S)
    private static final class Api31 {
        static String socManufacturer() {
            return Build.SOC_MANUFACTURER;
        }

        static String socModel() {
            return Build.SOC_MODEL;
        }
    }

    static JSONObject collect(Context context) throws JSONException {
        String socManuf = Build.VERSION.SDK_INT >= Build.VERSION_CODES.S
                ? DeviceSpecFormat.cleanToken(Api31.socManufacturer()) : "";
        String socModel = Build.VERSION.SDK_INT >= Build.VERSION_CODES.S
                ? DeviceSpecFormat.cleanToken(Api31.socModel()) : "";
        String cpuInfoHw = readCpuInfoHardware();
        String hardware = DeviceSpecFormat.cleanToken(Build.HARDWARE);
        String board = DeviceSpecFormat.cleanToken(Build.BOARD);
        String chip = DeviceSpecFormat.resolveChip(socManuf, socModel, cpuInfoHw, hardware, board);
        int cpuCores = Runtime.getRuntime().availableProcessors();

        long totalRamMb = -1L;
        long availRamMb = -1L;
        boolean lowMemory = false;
        ActivityManager am = (ActivityManager) context.getSystemService(Context.ACTIVITY_SERVICE);
        if (am != null) {
            ActivityManager.MemoryInfo info = new ActivityManager.MemoryInfo();
            am.getMemoryInfo(info);
            totalRamMb = DeviceSpecFormat.bytesToMb(info.totalMem);
            availRamMb = DeviceSpecFormat.bytesToMb(info.availMem);
            lowMemory = info.lowMemory;
        }

        JSONObject device = new JSONObject();
        device.put("chip", chip);
        if (!socManuf.isEmpty()) device.put("soc_manufacturer", DeviceSpecFormat.normalizeVendor(socManuf));
        if (!socModel.isEmpty()) device.put("soc_model", socModel);
        if (!hardware.isEmpty()) device.put("hardware", hardware);
        device.put("cpu_cores", cpuCores);
        if (totalRamMb > 0) device.put("ram_total_mb", totalRamMb);
        if (availRamMb >= 0) device.put("ram_available_mb", availRamMb);
        device.put("low_memory", lowMemory);
        device.put("abi", Build.SUPPORTED_ABIS.length > 0 ? Build.SUPPORTED_ABIS[0] : "");
        device.put("android_version", Build.VERSION.RELEASE);
        device.put("android_api", Build.VERSION.SDK_INT);
        device.put("manufacturer", Build.MANUFACTURER);
        device.put("model", Build.MODEL);
        device.put("app_version", BuildConfig.VERSION_NAME);
        return device;
    }

    static String homeSummary(Context context) {
        try {
            JSONObject device = collect(context);
            return DeviceSpecFormat.summaryLine(
                    device.optString("chip"),
                    device.optInt("cpu_cores", -1),
                    device.optLong("ram_total_mb", -1L),
                    -1L,
                    device.optString("abi"),
                    ""
            );
        } catch (JSONException | RuntimeException ignored) {
            return Build.SUPPORTED_ABIS.length > 0 ? Build.SUPPORTED_ABIS[0] : "";
        }
    }

    static String formatFromJson(JSONObject device) {
        if (device == null) {
            return "";
        }
        String summary = DeviceSpecFormat.summaryLine(
                device.optString("chip"),
                device.optInt("cpu_cores", -1),
                device.optLong("ram_total_mb", -1L),
                device.optLong("ram_available_mb", -1L),
                device.optString("abi"),
                device.optString("android_version")
        );
        if (!summary.isEmpty()) {
            return summary;
        }
        String legacy = (device.optString("manufacturer") + " " + device.optString("model")).trim();
        String abi = device.optString("abi");
        return abi.isEmpty() ? legacy : (legacy.isEmpty() ? abi : legacy + " \u00b7 " + abi);
    }

    private static String readCpuInfoHardware() {
        try (BufferedReader reader = new BufferedReader(new FileReader("/proc/cpuinfo"))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.startsWith("Hardware") || line.startsWith("hardware")) {
                    int colon = line.indexOf(':');
                    if (colon >= 0 && colon + 1 < line.length()) {
                        String value = DeviceSpecFormat.cleanToken(line.substring(colon + 1));
                        if (!value.isEmpty()) {
                            return value;
                        }
                    }
                }
            }
        } catch (IOException ignored) {
            // /proc/cpuinfo may be restricted on some kernels; Build.SOC_MODEL covers API 31+.
        }
        return "";
    }
}
