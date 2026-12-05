package dev.aether.mobile;

public final class DeviceSpecFormatTest {
    public static void main(String[] args) {
        assertEq("Qualcomm", DeviceSpecFormat.normalizeVendor("QTI"));
        assertEq("MediaTek", DeviceSpecFormat.normalizeVendor("Mediatek"));
        assertEq("MediaTek", DeviceSpecFormat.normalizeVendor("MTK"));
        assertEq("", DeviceSpecFormat.normalizeVendor("unknown"));

        assertEq("Qualcomm SM8650", DeviceSpecFormat.resolveChip("QTI", "SM8650", "", "qcom", "kalama"));
        assertEq("Google Tensor G3", DeviceSpecFormat.resolveChip("Google", "Google Tensor G3", "", "", ""));
        assertEq("MediaTek MT6789", DeviceSpecFormat.resolveChip("Mediatek", "MT6789", "", "mt6789", ""));
        assertEq("MT6789V/CD", DeviceSpecFormat.resolveChip("", "", "MT6789V/CD", "mt6789", ""));
        assertEq("exynos990", DeviceSpecFormat.resolveChip("", "", "", "exynos990", "universal990"));
        assertEq("Unknown SoC", DeviceSpecFormat.resolveChip("unknown", "", "", "unknown", ""));

        assertEq(4096L, DeviceSpecFormat.bytesToMb(4L * 1024L * 1024L * 1024L));
        assertEq(-1L, DeviceSpecFormat.bytesToMb(0L));
        assertEq("512 MB", DeviceSpecFormat.formatRam(512));
        assertEq("4.0 GB", DeviceSpecFormat.formatRam(4096));
        assertEq("12.0 GB", DeviceSpecFormat.formatRam(12288));

        String withFree = DeviceSpecFormat.summaryLine("Qualcomm SM8650", 8, 12288, 6349, "arm64-v8a", "15");
        assertEq("Qualcomm SM8650 \u00b7 8 cores \u00b7 12.0 GB RAM (6.2 GB free) \u00b7 Android 15 \u00b7 arm64-v8a", withFree);

        String home = DeviceSpecFormat.summaryLine("MediaTek MT6789", 8, 8192, -1, "arm64-v8a", "");
        assertEq("MediaTek MT6789 \u00b7 8 cores \u00b7 8.0 GB RAM \u00b7 arm64-v8a", home);

        String procStatus = "Name:\tdev.aether\nVmHWM:\t   98304 kB\nVmRSS:\t   86016 kB\nThreads:\t12\n";
        assertEq(98304L, DeviceSpecFormat.parseStatusKb(procStatus, "VmHWM"));
        assertEq(86016L, DeviceSpecFormat.parseStatusKb(procStatus, "VmRSS"));
        assertEq(-1L, DeviceSpecFormat.parseStatusKb(procStatus, "VmMissing"));
        assertEq("RSS 84 MB \u00b7 Peak 96 MB \u00b7 +12 MB", DeviceSpecFormat.formatMemoryLine(84L, 96L, 12L));
        assertEq("RSS 84 MB \u00b7 Peak 96 MB \u00b7 -2 MB", DeviceSpecFormat.formatMemoryLine(84L, 96L, -2L));

        System.out.println("DeviceSpecFormatTest passed.");
    }

    private static void assertEq(Object expected, Object actual) {
        if (!java.util.Objects.equals(expected, actual)) {
            throw new AssertionError("Expected <" + expected + "> but got <" + actual + ">");
        }
    }
}
