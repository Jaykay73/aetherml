package dev.aether.mobile;

import java.math.BigDecimal;

/** The Android numeric keyboard can filter exponent characters during setText. */
final class NumericText {
    private NumericText() {}

    static String display(Object value) {
        if (value instanceof Double || value instanceof Float) {
            return new BigDecimal(value.toString()).stripTrailingZeros().toPlainString();
        }
        return value.toString();
    }

    static double parse(String value, boolean integer, char decimal) {
        String text = value.trim().replace(decimal, '.');
        String pattern = integer ? "[+-]?\\d+" : "[+-]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][+-]?\\d+)?";
        return text.matches(pattern) ? Double.parseDouble(text) : Double.NaN;
    }
}
