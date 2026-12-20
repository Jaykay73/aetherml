package dev.aether.mobile;

import java.util.Locale;

/** Pure-Java color normalization, WCAG contrast, and tint helpers for standalone themes. */
final class StandaloneTheme {
    static final int DEFAULT_ACCENT = 0xFF0D5EA8;
    static final int DEFAULT_ACCENT_SOFT = 0xFFE8F1FA;
    static final int DARK_INK = 0xFF0B1626;
    static final int WHITE = 0xFFFFFFFF;

    static final String[] PRESET_HEX = {
            "#0D5EA8", "#0F766E", "#C2451A", "#7C3AED",
            "#BE123C", "#1D4ED8", "#15803D", "#1E293B",
    };

    static final String[] PRESET_NAMES = {
            "Cobalt", "Teal", "Vermilion", "Violet",
            "Rose", "Royal", "Forest", "Slate",
    };

    private StandaloneTheme() {}

    static String normalizeHex(String raw) {
        if (raw == null) {
            return null;
        }
        String trimmed = raw.trim();
        if (trimmed.isEmpty()) {
            return null;
        }
        if (trimmed.startsWith("#")) {
            trimmed = trimmed.substring(1);
        }
        if (trimmed.length() != 6) {
            return null;
        }
        for (int i = 0; i < 6; i++) {
            char c = trimmed.charAt(i);
            boolean hexDigit = (c >= '0' && c <= '9')
                    || (c >= 'a' && c <= 'f')
                    || (c >= 'A' && c <= 'F');
            if (!hexDigit) {
                return null;
            }
        }
        return "#" + trimmed.toUpperCase(Locale.ROOT);
    }

    static int parseColor(String hex, int fallback) {
        String norm = normalizeHex(hex);
        if (norm == null) {
            return fallback;
        }
        int rgb = Integer.parseInt(norm.substring(1), 16);
        return 0xFF000000 | rgb;
    }

    static String formatHex(int argb) {
        return String.format(Locale.ROOT, "#%06X", argb & 0xFFFFFF);
    }

    static int softTint(int accentArgb) {
        int r = (accentArgb >>> 16) & 0xFF;
        int g = (accentArgb >>> 8) & 0xFF;
        int b = accentArgb & 0xFF;
        int sr = Math.round(r * 0.12f + 255 * 0.88f);
        int sg = Math.round(g * 0.12f + 255 * 0.88f);
        int sb = Math.round(b * 0.12f + 255 * 0.88f);
        return 0xFF000000 | (sr << 16) | (sg << 8) | sb;
    }

    static int readableTextOn(int bgArgb) {
        double cWhite = contrastRatio(WHITE, bgArgb);
        double cDark = contrastRatio(DARK_INK, bgArgb);
        return cWhite >= cDark ? WHITE : DARK_INK;
    }

    static int readableAccentTextOnLight(int accentArgb) {
        int opaque = 0xFF000000 | (accentArgb & 0xFFFFFF);
        int softBg = softTint(opaque);
        if (contrastRatio(opaque, WHITE) >= 4.5 && contrastRatio(opaque, softBg) >= 4.5) {
            return opaque;
        }
        int r = (opaque >>> 16) & 0xFF;
        int g = (opaque >>> 8) & 0xFF;
        int b = opaque & 0xFF;
        double lo = 0.0;
        double hi = 1.0;
        int best = DARK_INK;
        for (int i = 0; i < 24; i++) {
            double mid = (lo + hi) * 0.5;
            int candidate = 0xFF000000
                    | (clampByte((int) Math.round(r * mid)) << 16)
                    | (clampByte((int) Math.round(g * mid)) << 8)
                    | clampByte((int) Math.round(b * mid));
            if (contrastRatio(candidate, WHITE) >= 4.5 && contrastRatio(candidate, softBg) >= 4.5) {
                best = candidate;
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return best;
    }

    static double contrastRatio(int argbA, int argbB) {
        double la = relativeLuminance(argbA);
        double lb = relativeLuminance(argbB);
        double hi = Math.max(la, lb);
        double lo = Math.min(la, lb);
        return (hi + 0.05) / (lo + 0.05);
    }

    static double relativeLuminance(int argb) {
        double r = linearize(((argb >>> 16) & 0xFF) / 255.0);
        double g = linearize(((argb >>> 8) & 0xFF) / 255.0);
        double b = linearize((argb & 0xFF) / 255.0);
        return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    }

    private static double linearize(double channel) {
        return channel <= 0.04045 ? channel / 12.92 : Math.pow((channel + 0.055) / 1.055, 2.4);
    }

    private static int clampByte(int value) {
        return Math.max(0, Math.min(255, value));
    }
}
