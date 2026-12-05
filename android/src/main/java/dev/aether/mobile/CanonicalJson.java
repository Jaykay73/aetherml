package dev.aether.mobile;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/** Canonical JSON serializer and SHA-256 content fingerprint matching Python json.dumps. */
final class CanonicalJson {
    private CanonicalJson() {}

    @SuppressWarnings("unchecked")
    static String contentFingerprint(Map<String, Object> manifest) {
        Map<String, Object> canonical = new LinkedHashMap<>(manifest);
        canonical.remove("compatibility");
        Object filesObj = canonical.get("files");
        if (filesObj instanceof List) {
            List<Object> sortedFiles = new ArrayList<>((List<Object>) filesObj);
            sortedFiles.sort(Comparator.comparing(entry -> String.valueOf(((Map<String, Object>) entry).get("path"))));
            canonical.put("files", sortedFiles);
        }
        String payload = stringify(canonical);
        try {
            byte[] digest = MessageDigest.getInstance("SHA-256")
                    .digest(payload.getBytes(StandardCharsets.US_ASCII));
            StringBuilder hex = new StringBuilder(digest.length * 2);
            for (byte b : digest) {
                hex.append(Character.forDigit((b >> 4) & 15, 16));
                hex.append(Character.forDigit(b & 15, 16));
            }
            return hex.toString();
        } catch (NoSuchAlgorithmException error) {
            throw new IllegalStateException(error);
        }
    }

    static String stringify(Object value) {
        StringBuilder out = new StringBuilder();
        write(value, out);
        return out.toString();
    }

    @SuppressWarnings("unchecked")
    private static void write(Object value, StringBuilder out) {
        if (value == null) {
            out.append("null");
        } else if (value instanceof Boolean) {
            out.append(((Boolean) value) ? "true" : "false");
        } else if (value instanceof Long || value instanceof Integer) {
            out.append(value);
        } else if (value instanceof Double || value instanceof Float) {
            writePythonFloat(((Number) value).doubleValue(), out);
        } else if (value instanceof String) {
            writeString((String) value, out);
        } else if (value instanceof List) {
            List<Object> list = (List<Object>) value;
            out.append('[');
            for (int i = 0; i < list.size(); i++) {
                if (i > 0) out.append(',');
                write(list.get(i), out);
            }
            out.append(']');
        } else if (value instanceof Map) {
            TreeMap<String, Object> sorted = new TreeMap<>((Map<String, Object>) value);
            out.append('{');
            boolean first = true;
            for (Map.Entry<String, Object> entry : sorted.entrySet()) {
                if (!first) out.append(',');
                first = false;
                writeString(entry.getKey(), out);
                out.append(':');
                write(entry.getValue(), out);
            }
            out.append('}');
        } else {
            throw new IllegalArgumentException("Unsupported JSON value type: " + value.getClass().getName());
        }
    }

    private static void writeString(String text, StringBuilder out) {
        out.append('"');
        for (int i = 0; i < text.length(); i++) {
            char ch = text.charAt(i);
            switch (ch) {
                case '"': out.append("\\\""); break;
                case '\\': out.append("\\\\"); break;
                case '\b': out.append("\\b"); break;
                case '\f': out.append("\\f"); break;
                case '\n': out.append("\\n"); break;
                case '\r': out.append("\\r"); break;
                case '\t': out.append("\\t"); break;
                default:
                    if (ch < 0x20 || ch >= 0x7f) {
                        out.append(String.format("\\u%04x", (int) ch));
                    } else {
                        out.append(ch);
                    }
            }
        }
        out.append('"');
    }

    /** Formats a finite double identically to Python's json.dumps(d, allow_nan=False). */
    static void writePythonFloat(double d, StringBuilder out) {
        if (!Double.isFinite(d)) {
            throw new IllegalArgumentException("Bundle numbers must be finite.");
        }
        if (d == 0.0) {
            out.append(Double.doubleToRawLongBits(d) < 0 ? "-0.0" : "0.0");
            return;
        }
        if (d < 0) {
            out.append('-');
            d = -d;
        }
        String raw = Double.toString(d);
        String digits;
        int exp;
        int eIndex = raw.indexOf('E');
        if (eIndex >= 0) {
            String mantissa = raw.substring(0, eIndex);
            exp = Integer.parseInt(raw.substring(eIndex + 1));
            int dot = mantissa.indexOf('.');
            digits = dot >= 0 ? mantissa.substring(0, dot) + mantissa.substring(dot + 1) : mantissa;
            if (digits.endsWith("0") && digits.length() > 1) {
                int end = digits.length();
                while (end > 1 && digits.charAt(end - 1) == '0') end--;
                digits = digits.substring(0, end);
            }
        } else {
            int dot = raw.indexOf('.');
            String intPart = dot >= 0 ? raw.substring(0, dot) : raw;
            String fracPart = dot >= 0 ? raw.substring(dot + 1) : "";
            if (!intPart.equals("0")) {
                exp = intPart.length() - 1;
                digits = intPart + fracPart;
            } else {
                int firstNonZero = 0;
                while (firstNonZero < fracPart.length() && fracPart.charAt(firstNonZero) == '0') {
                    firstNonZero++;
                }
                exp = -(firstNonZero + 1);
                digits = fracPart.substring(firstNonZero);
            }
            int end = digits.length();
            while (end > 1 && digits.charAt(end - 1) == '0') end--;
            digits = digits.substring(0, end);
        }

        if (exp >= -4 && exp < 16) {
            if (exp < 0) {
                out.append("0.");
                for (int i = 1; i < -exp; i++) out.append('0');
                out.append(digits);
            } else {
                int intDigits = exp + 1;
                if (intDigits >= digits.length()) {
                    out.append(digits);
                    for (int i = digits.length(); i < intDigits; i++) out.append('0');
                    out.append(".0");
                } else {
                    out.append(digits, 0, intDigits).append('.').append(digits, intDigits, digits.length());
                }
            }
        } else {
            out.append(digits.charAt(0));
            if (digits.length() > 1) {
                out.append('.').append(digits, 1, digits.length());
            }
            out.append('e').append(exp >= 0 ? '+' : '-');
            int absExp = Math.abs(exp);
            if (absExp < 10) out.append('0');
            out.append(absExp);
        }
    }
}
