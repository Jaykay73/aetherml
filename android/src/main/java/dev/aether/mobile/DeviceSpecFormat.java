package dev.aether.mobile;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/** Pure-Java SoC chip and RAM normalization and display formatting. */
final class DeviceSpecFormat {
    private DeviceSpecFormat() {}

    static String cleanToken(String raw) {
        if (raw == null) {
            return "";
        }
        String trimmed = raw.trim();
        if (trimmed.isEmpty() || "unknown".equalsIgnoreCase(trimmed) || "null".equalsIgnoreCase(trimmed)) {
            return "";
        }
        return trimmed;
    }

    static String normalizeVendor(String raw) {
        String token = cleanToken(raw);
        if (token.isEmpty()) {
            return "";
        }
        if ("qti".equalsIgnoreCase(token) || "qualcomm technologies, inc".equalsIgnoreCase(token)) {
            return "Qualcomm";
        }
        if ("mediatek".equalsIgnoreCase(token) || "mtk".equalsIgnoreCase(token)) {
            return "MediaTek";
        }
        if ("samsung".equalsIgnoreCase(token) || "slsi".equalsIgnoreCase(token)) {
            return "Samsung";
        }
        return token;
    }

    static String resolveChip(
            String socManufacturer,
            String socModel,
            String cpuInfoHardware,
            String buildHardware,
            String board
    ) {
        String vendor = normalizeVendor(socManufacturer);
        String model = cleanToken(socModel);
        if (!model.isEmpty()) {
            if (!vendor.isEmpty()
                    && !model.toLowerCase(Locale.ROOT).startsWith(vendor.toLowerCase(Locale.ROOT))) {
                return vendor + " " + model;
            }
            return model;
        }
        String cpuHw = cleanToken(cpuInfoHardware);
        if (!cpuHw.isEmpty()) {
            return !vendor.isEmpty() && !cpuHw.toLowerCase(Locale.ROOT).startsWith(vendor.toLowerCase(Locale.ROOT))
                    ? vendor + " " + cpuHw
                    : cpuHw;
        }
        String hw = cleanToken(buildHardware);
        if (!hw.isEmpty()) {
            return hw;
        }
        String brd = cleanToken(board);
        return brd.isEmpty() ? "Unknown SoC" : brd;
    }

    static long bytesToMb(long bytes) {
        if (bytes <= 0L) {
            return -1L;
        }
        return Math.round(bytes / (1024.0 * 1024.0));
    }

    static String formatRam(long mb) {
        if (mb <= 0L) {
            return "";
        }
        if (mb < 1024L) {
            return mb + " MB";
        }
        return String.format(Locale.ROOT, "%.1f GB", mb / 1024.0);
    }

    static String summaryLine(
            String chip,
            int cpuCores,
            long totalRamMb,
            long availRamMb,
            String abi,
            String androidVersion
    ) {
        List<String> parts = new ArrayList<>();
        String cleanChip = cleanToken(chip);
        if (!cleanChip.isEmpty()) {
            parts.add(cleanChip);
        }
        if (cpuCores > 0) {
            parts.add(cpuCores == 1 ? "1 core" : cpuCores + " cores");
        }
        String totalStr = formatRam(totalRamMb);
        if (!totalStr.isEmpty()) {
            String availStr = formatRam(availRamMb);
            parts.add(availStr.isEmpty()
                    ? totalStr + " RAM"
                    : totalStr + " RAM (" + availStr + " free)");
        }
        String os = cleanToken(androidVersion);
        if (!os.isEmpty()) {
            parts.add("Android " + os);
        }
        String cleanAbi = cleanToken(abi);
        if (!cleanAbi.isEmpty()) {
            parts.add(cleanAbi);
        }
        return String.join(" \u00b7 ", parts);
    }

    static long parseStatusKb(String statusContent, String fieldName) {
        if (statusContent == null || fieldName == null || fieldName.isEmpty()) {
            return -1L;
        }
        String prefix = fieldName + ":";
        String[] lines = statusContent.split("\n");
        for (String rawLine : lines) {
            String line = rawLine.trim();
            if (!line.startsWith(prefix)) {
                continue;
            }
            String rest = line.substring(prefix.length()).trim();
            StringBuilder digits = new StringBuilder();
            for (int i = 0; i < rest.length(); i++) {
                char c = rest.charAt(i);
                if (Character.isDigit(c)) {
                    digits.append(c);
                } else if (digits.length() > 0) {
                    break;
                }
            }
            if (digits.length() == 0) {
                return -1L;
            }
            try {
                return Long.parseLong(digits.toString());
            } catch (NumberFormatException ignored) {
                return -1L;
            }
        }
        return -1L;
    }

    static String formatMemoryLine(long rssAfterMb, long peakRssMb, long deltaMb) {
        List<String> parts = new ArrayList<>();
        if (rssAfterMb >= 0L) {
            parts.add("RSS " + rssAfterMb + " MB");
        }
        if (peakRssMb >= 0L) {
            parts.add("Peak " + peakRssMb + " MB");
        }
        if (rssAfterMb >= 0L && deltaMb != Long.MIN_VALUE) {
            parts.add((deltaMb >= 0L ? "+" : "") + deltaMb + " MB");
        }
        return String.join(" \u00b7 ", parts);
    }
}
