package dev.aether.mobile;

import android.annotation.TargetApi;
import android.app.ActivityManager;
import android.content.Context;
import android.os.Build;
import android.os.Debug;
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

    private static volatile String cachedHomeSummary;
    private static volatile String cachedCpuHardware;

    static String homeSummary(Context context) {
        String cached = cachedHomeSummary;
        if (cached != null) {
            return cached;
        }
        String computed;
        try {
            JSONObject device = collect(context);
            computed = DeviceSpecFormat.summaryLine(
                    device.optString("chip"),
                    device.optInt("cpu_cores", -1),
                    device.optLong("ram_total_mb", -1L),
                    -1L,
                    device.optString("abi"),
                    ""
            );
        } catch (JSONException | RuntimeException ignored) {
            computed = Build.SUPPORTED_ABIS.length > 0 ? Build.SUPPORTED_ABIS[0] : "";
        }
        cachedHomeSummary = computed;
        return computed;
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
        String cached = cachedCpuHardware;
        if (cached != null) {
            return cached;
        }
        String found = "";
        try (BufferedReader reader = new BufferedReader(new FileReader("/proc/cpuinfo"))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.startsWith("Hardware") || line.startsWith("hardware")) {
                    int colon = line.indexOf(':');
                    if (colon >= 0 && colon + 1 < line.length()) {
                        String value = DeviceSpecFormat.cleanToken(line.substring(colon + 1));
                        if (!value.isEmpty()) {
                            found = value;
                            break;
                        }
                    }
                }
            }
        } catch (IOException ignored) {
            // /proc/cpuinfo may be restricted on some kernels; Build.SOC_MODEL covers API 31+.
        }
        cachedCpuHardware = found;
        return found;
    }

    static final class MemorySample {
        final long rssMb;
        final long peakRssMb;
        final long nativeHeapMb;

        MemorySample(long rssMb, long peakRssMb, long nativeHeapMb) {
            this.rssMb = rssMb;
            this.peakRssMb = peakRssMb;
            this.nativeHeapMb = nativeHeapMb;
        }
    }

    static MemorySample sampleMemory() {
        String status = readProcStatus();
        long rssKb = DeviceSpecFormat.parseStatusKb(status, "VmRSS");
        long peakKb = DeviceSpecFormat.parseStatusKb(status, "VmHWM");
        long rssMb = rssKb >= 0 ? Math.round(rssKb / 1024.0) : -1L;
        long peakMb = peakKb >= 0 ? Math.round(peakKb / 1024.0) : -1L;
        long heapMb = Math.round(Debug.getNativeHeapAllocatedSize() / (1024.0 * 1024.0));
        return new MemorySample(rssMb, peakMb, heapMb);
    }

    static JSONObject memoryJson(MemorySample before, MemorySample after) throws JSONException {
        JSONObject obj = new JSONObject();
        long delta = (before != null && after != null && before.rssMb >= 0 && after.rssMb >= 0)
                ? (after.rssMb - before.rssMb) : Long.MIN_VALUE;
        if (before != null && before.rssMb >= 0) obj.put("rss_before_mb", before.rssMb);
        if (after != null && after.rssMb >= 0) obj.put("rss_after_mb", after.rssMb);
        if (after != null && after.peakRssMb >= 0) obj.put("rss_peak_mb", after.peakRssMb);
        if (delta != Long.MIN_VALUE) obj.put("rss_delta_mb", delta);
        if (after != null && after.nativeHeapMb >= 0) obj.put("native_heap_mb", after.nativeHeapMb);
        return obj;
    }

    static String formatMemoryFromJson(JSONObject memory) {
        if (memory == null) return "";
        long after = memory.optLong("rss_after_mb", -1L);
        long peak = memory.optLong("rss_peak_mb", -1L);
        long delta = memory.has("rss_delta_mb") ? memory.optLong("rss_delta_mb", Long.MIN_VALUE) : Long.MIN_VALUE;
        return DeviceSpecFormat.formatMemoryLine(after, peak, delta);
    }

    private static String readProcStatus() {
        StringBuilder sb = new StringBuilder();
        try (BufferedReader reader = new BufferedReader(new FileReader("/proc/self/status"))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.startsWith("VmRSS:") || line.startsWith("VmHWM:")) {
                    sb.append(line).append('\n');
                }
            }
        } catch (IOException ignored) {
            return "";
        }
        return sb.toString();
    }
}
