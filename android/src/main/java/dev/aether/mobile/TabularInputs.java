package dev.aether.mobile;

import java.io.IOException;
import java.text.DecimalFormatSymbols;
import java.util.HashMap;
import java.util.Map;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

final class TabularInputs {
    private TabularInputs() {}

    static Map<String, Object> validate(JSONArray fields, JSONObject raw) throws JSONException, IOException {
        Map<String, Object> values = new HashMap<>();
        for (int i = 0; i < fields.length(); i++) {
            JSONObject field = fields.getJSONObject(i);
            String name = field.getString("name");
            values.put(name, value(field, raw.opt(name)));
        }
        return values;
    }

    static Map<String, Object> validateNumeric(JSONArray fields, JSONObject raw) throws JSONException, IOException {
        Map<String, Object> values = validate(fields, raw);
        for (int i = 0; i < fields.length(); i++) {
            JSONObject field = fields.getJSONObject(i);
            Object value = values.get(field.getString("name"));
            if (value instanceof Number && Math.abs(((Number) value).doubleValue()) > 1e12) {
                throw new IOException(errorLabel(field) + " must be between -1e12 and 1e12.");
            }
        }
        return values;
    }

    static String errorLabel(JSONObject field) {
        return field.optString("label", field.optString("name"));
    }

    static Object value(JSONObject field, Object raw) throws JSONException, IOException {
        String label = errorLabel(field);
        String kind = field.getString("type");
        if ("toggle".equals(kind)) {
            if (raw instanceof Boolean) {
                return raw;
            }
            throw new IOException("Choose a value for " + label + ".");
        }
        if ("choice".equals(kind)) {
            if (raw instanceof String && contains(field.getJSONArray("choices"), (String) raw)) {
                return raw;
            }
            throw new IOException("Choose an option for " + label + ".");
        }
        if ("text".equals(kind)) {
            if (!(raw instanceof String)) {
                throw new IOException("Enter text for " + label + ".");
            }
            String textVal = (String) raw;
            if (field.optBoolean("required", true) && textVal.trim().isEmpty()) {
                throw new IOException("Enter text for " + label + ".");
            }
            return textVal;
        }
        boolean integer = "integer".equals(kind);
        double number = Double.NaN;
        if (raw instanceof Number) {
            number = ((Number) raw).doubleValue();
        } else if (raw instanceof String) {
            number = NumericText.parse((String) raw, integer, DecimalFormatSymbols.getInstance().getDecimalSeparator());
        }
        if (!Double.isFinite(number) || (integer && (number != Math.rint(number)
                || number < Integer.MIN_VALUE || number > Integer.MAX_VALUE))) {
            throw new IOException("Enter " + (integer ? "a whole number" : "a number") + " for " + label + ".");
        }
        if (field.has("minimum") && number < field.getDouble("minimum")) {
            throw new IOException(label + " must be at least " + field.getString("minimum") + ".");
        }
        if (field.has("maximum") && number > field.getDouble("maximum")) {
            throw new IOException(label + " must be at most " + field.getString("maximum") + ".");
        }
        if (integer) {
            return (int) number;
        }
        return number;
    }

    static boolean containsSafe(JSONArray choices, String value) {
        if (choices == null || value == null) {
            return false;
        }
        for (int i = 0; i < choices.length(); i++) {
            if (value.equals(choices.optString(i))) {
                return true;
            }
        }
        return false;
    }

    static boolean contains(JSONArray choices, String value) throws JSONException {
        for (int i = 0; i < choices.length(); i++) {
            if (value.equals(choices.getString(i))) {
                return true;
            }
        }
        return false;
    }
}
