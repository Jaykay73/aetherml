package dev.aether.mobile;

import android.content.Context;
import android.os.Build;
import android.text.InputType;
import android.text.Editable;
import android.text.TextWatcher;
import android.text.method.DigitsKeyListener;
import android.widget.AdapterView;
import android.view.View;
import android.widget.ArrayAdapter;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.Spinner;
import android.widget.Switch;
import android.widget.TextView;
import java.util.LinkedHashMap;
import java.util.Map;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

final class TabularForm {
    private final Map<String, View> controls = new LinkedHashMap<>();

    TabularForm(Context context, LinearLayout card, JSONArray fields, int labelColor, int gap, Runnable changed) throws JSONException {
        for (int i = 0; i < fields.length(); i++) {
            JSONObject field = fields.getJSONObject(i);
            String label = field.getString("label");
            String unit = field.optString("unit");
            TextView title = new TextView(context);
            title.setText(unit.isEmpty() ? label : label + " (" + unit + ")");
            title.setTextSize(15);
            title.setTextColor(labelColor);
            title.setPadding(0, gap, 0, 0);
            card.addView(title);
            if (field.has("description")) {
                TextView help = new TextView(context);
                help.setText(field.getString("description"));
                help.setTextColor(labelColor);
                card.addView(help);
            }
            String kind = field.getString("type");
            View control;
            if ("choice".equals(kind)) {
                JSONArray options = field.getJSONArray("choices");
                boolean hasDefault = field.has("default");
                String[] choices = new String[options.length() + (hasDefault ? 0 : 1)];
                int offset = hasDefault ? 0 : 1;
                if (!hasDefault) {
                    choices[0] = "Choose an option";
                }
                int selected = 0;
                for (int j = 0; j < options.length(); j++) {
                    choices[j + offset] = options.getString(j);
                    if (choices[j + offset].equals(field.optString("default"))) {
                        selected = j + offset;
                    }
                }
                Spinner spinner = new Spinner(context, Spinner.MODE_DROPDOWN);
                ArrayAdapter<String> adapter = new ArrayAdapter<>(context, android.R.layout.simple_spinner_item, choices);
                adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
                spinner.setAdapter(adapter);
                spinner.setSelection(selected);
                spinner.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
                    public void onItemSelected(AdapterView<?> parent, View view, int position, long id) { changed.run(); }
                    public void onNothingSelected(AdapterView<?> parent) { changed.run(); }
                });
                control = spinner;
            } else if ("toggle".equals(kind)) {
                Switch toggle = new Switch(context);
                toggle.setChecked(field.optBoolean("default"));
                toggle.setOnCheckedChangeListener((view, checked) -> changed.run());
                control = toggle;
            } else if ("text".equals(kind)) {
                EditText entry = new EditText(context);
                entry.setInputType(InputType.TYPE_CLASS_TEXT);
                entry.setSingleLine(true);
                entry.setText(field.optString("default", ""));
                entry.addTextChangedListener(new TextWatcher() {
                    public void beforeTextChanged(CharSequence s, int start, int count, int after) {}
                    public void onTextChanged(CharSequence s, int start, int before, int count) { changed.run(); }
                    public void afterTextChanged(Editable value) {}
                });
                if (Build.VERSION.SDK_INT >= 26) {
                    entry.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
                }
                control = entry;
            } else {
                EditText entry = new EditText(context);
                int type = InputType.TYPE_CLASS_NUMBER | InputType.TYPE_NUMBER_FLAG_SIGNED;
                boolean decimal = "number".equals(kind);
                char separator = java.text.DecimalFormatSymbols.getInstance().getDecimalSeparator();
                entry.setKeyListener(DigitsKeyListener.getInstance(decimal ? "0123456789+-.eE" + separator : "0123456789+-"));
                entry.setRawInputType(decimal ? type | InputType.TYPE_NUMBER_FLAG_DECIMAL : type);
                entry.setSingleLine(true);
                entry.setText(field.has("default") ? NumericText.display(field.get("default")) : "");
                entry.addTextChangedListener(new TextWatcher() {
                    public void beforeTextChanged(CharSequence s, int start, int count, int after) {}
                    public void onTextChanged(CharSequence s, int start, int before, int count) { changed.run(); }
                    public void afterTextChanged(Editable value) {}
                });
                if (Build.VERSION.SDK_INT >= 26) {
                    entry.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
                }
                control = entry;
            }
            control.setId(View.generateViewId());
            control.setSaveEnabled(false);
            title.setLabelFor(control.getId());
            control.setContentDescription(label);
            control.setMinimumHeight(gap * 4);
            controls.put(field.getString("name"), control);
            card.addView(control, new LinearLayout.LayoutParams(-1, -2));
        }
    }

    JSONObject snapshot() {
        Map<String, Object> values = new LinkedHashMap<>();
        for (Map.Entry<String, View> entry : controls.entrySet()) {
            View control = entry.getValue();
            Object value;
            if (control instanceof EditText) {
                value = ((EditText) control).getText().toString();
            } else if (control instanceof Switch) {
                value = ((Switch) control).isChecked();
            } else {
                value = String.valueOf(((Spinner) control).getSelectedItem());
            }
            values.put(entry.getKey(), value);
        }
        return new JSONObject(values);
    }

    void populate(JSONObject values) {
        for (Map.Entry<String, View> field : controls.entrySet()) {
            Object value = values.opt(field.getKey());
            View control = field.getValue();
            if (value == null) continue;
            if (control instanceof EditText) {
                ((EditText) control).setText(NumericText.display(value));
            } else if (control instanceof Switch) {
                ((Switch) control).setChecked(Boolean.TRUE.equals(value));
            } else {
                Spinner spinner = (Spinner) control;
                for (int i = 0; i < spinner.getCount(); i++) {
                    if (value.equals(spinner.getItemAtPosition(i))) {
                        spinner.setSelection(i);
                        break;
                    }
                }
            }
        }
    }

    void setEnabled(boolean enabled) {
        for (View control : controls.values()) control.setEnabled(enabled);
    }

    void focusFirst() {
        if (!controls.isEmpty()) controls.values().iterator().next().requestFocus();
    }
}
