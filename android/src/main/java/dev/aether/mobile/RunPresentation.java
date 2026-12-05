package dev.aether.mobile;

import java.util.Locale;
import org.json.JSONArray;
import org.json.JSONObject;

final class RunPresentation {
    private RunPresentation() {}

    static String outputs(JSONArray controls, JSONObject values) {
        StringBuilder display = new StringBuilder();
        for (int i = 0; i < controls.length(); i++) {
            JSONObject control = controls.optJSONObject(i);
            if (control == null) continue;
            String key = control.optString("name");
            if (display.length() > 0) {
                display.append("\n\n");
            }
            display.append(control.optString("label", key));
            JSONArray scores = values.optJSONArray(key);
            JSONArray classes = values.optJSONArray("classes");
            if ("scores".equals(control.optString("view")) && scores != null) {
                for (int score = 0; score < scores.length(); score++) {
                    String label = classes != null ? classes.optString(score, "Class " + score) : "Class " + score;
                    display.append(String.format(Locale.ROOT, "\n%s   %.3f", label, scores.optDouble(score)));
                }
            } else if ("boxes".equals(control.optString("view")) && scores != null) {
                if (scores.length() == 0) {
                    display.append("   None");
                } else {
                    for (int b = 0; b < scores.length(); b++) {
                        JSONObject item = scores.optJSONObject(b);
                        if (item == null) continue;
                        JSONArray box = item.optJSONArray("box");
                        String coords = box != null && box.length() == 4
                                ? String.format(Locale.ROOT, "[%.2f, %.2f, %.2f, %.2f]",
                                        box.optDouble(0), box.optDouble(1), box.optDouble(2), box.optDouble(3))
                                : "[]";
                        display.append(String.format(Locale.ROOT, "\n%s   %.3f  %s",
                                item.optString("label"), item.optDouble("score"), coords));
                    }
                }
            } else {
                display.append("   ").append(values.optString(key));
                if (control.has("unit")) {
                    display.append(' ').append(control.optString("unit"));
                }
            }
            if (control.has("description")) {
                display.append('\n').append(control.optString("description"));
            }
        }
        return display.toString();
    }
}
