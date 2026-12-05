package dev.aether.mobile;

public final class NumericTextTest {
    public static void main(String[] args) {
        for (double value : new double[]{1e-4, -1e-10, 1.25, 1e20, Double.MIN_VALUE}) {
            String displayed = NumericText.display(value);
            assert !displayed.contains("E");
            assert NumericText.parse(displayed, false, '.') == value;
        }
        assert NumericText.parse("+1E-4", false, '.') == 0.0001;
        assert NumericText.parse("-1,25e+2", false, ',') == -125;
        assert NumericText.parse(" +12 ", true, '.') == 12;
        for (String text : new String[]{"1e2", "1.0", "", "1.5"}) {
            assert Double.isNaN(NumericText.parse(text, true, '.'));
        }
        for (String text : new String[]{"1e", "NaN", "Infinity", "1,2.3"}) {
            assert Double.isNaN(NumericText.parse(text, false, ','));
        }
    }
}
