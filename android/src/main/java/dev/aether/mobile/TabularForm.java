package dev.aether.mobile;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.ColorFilter;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.PixelFormat;
import android.graphics.Rect;
import android.graphics.drawable.Drawable;
import android.graphics.drawable.LayerDrawable;
import android.os.Build;
import android.text.Editable;
import android.text.InputType;
import android.text.TextWatcher;
import android.text.method.DigitsKeyListener;
import android.view.Gravity;
import android.view.View;
import android.view.inputmethod.EditorInfo;
import android.widget.AdapterView;
import android.widget.ArrayAdapter;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.Spinner;
import android.widget.Switch;
import android.widget.TextView;
import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

final class TabularForm {
    private final Map<String, View> controls = new LinkedHashMap<>();

    TabularForm(Context context, LinearLayout card, JSONArray fields, int labelColor, int gap, Runnable changed) throws JSONException {
        this(context, card, fields, labelColor, gap, changed, null);
    }

    TabularForm(Context context, LinearLayout card, JSONArray fields, int labelColor, int gap, Runnable changed, Runnable onSubmit) throws JSONException {
        List<EditText> entries = new ArrayList<>();
        for (int i = 0; i < fields.length(); i++) {
            JSONObject field = fields.getJSONObject(i);
            String label = field.getString("label");
            String unit = field.optString("unit");
            String kind = field.getString("type");
            String titleText = unit.isEmpty() ? label : label + " (" + unit + ")";
            String description = field.has("description") ? field.optString("description") : "";
            String rangeHint = formatRangeHint(field, kind);

            View control;
            if ("toggle".equals(kind)) {
                LinearLayout row = new LinearLayout(context);
                row.setOrientation(LinearLayout.HORIZONTAL);
                row.setGravity(Gravity.CENTER_VERTICAL);
                row.setBackground(AppTheme.bordered(context, AppTheme.PAPER, AppTheme.BORDER, 1, 10));
                int hPad = AppTheme.dp(context, 12);
                int vPad = AppTheme.dp(context, 10);
                row.setPadding(hPad, vPad, hPad, vPad);
                LinearLayout.LayoutParams rowLp = new LinearLayout.LayoutParams(-1, -2);
                rowLp.setMargins(0, gap, 0, 0);

                LinearLayout labelCol = new LinearLayout(context);
                labelCol.setOrientation(LinearLayout.VERTICAL);
                TextView title = AppTheme.text(context, titleText, 14, AppTheme.INK, true);
                labelCol.addView(title);
                if (!description.isEmpty()) {
                    TextView help = AppTheme.text(context, description, 12, AppTheme.MUTED, false);
                    help.setPadding(0, AppTheme.dp(context, 2), 0, 0);
                    labelCol.addView(help);
                }
                row.addView(labelCol, new LinearLayout.LayoutParams(0, -2, 1f));

                Switch toggle = new Switch(context);
                toggle.setChecked(field.optBoolean("default"));
                toggle.setOnCheckedChangeListener((view, checked) -> changed.run());
                toggle.setId(View.generateViewId());
                toggle.setSaveEnabled(false);
                toggle.setContentDescription(label);
                toggle.setMinimumHeight(AppTheme.dp(context, 48));
                title.setLabelFor(toggle.getId());
                row.addView(toggle);
                card.addView(row, rowLp);
                controls.put(field.getString("name"), toggle);
                continue;
            }

            TextView title = AppTheme.text(context, titleText, 14, AppTheme.INK, true);
            title.setPadding(0, gap, 0, AppTheme.dp(context, 4));
            card.addView(title);

            if (!description.isEmpty() || !rangeHint.isEmpty()) {
                String helper = description.isEmpty()
                        ? rangeHint
                        : (rangeHint.isEmpty() ? description : description + " (" + rangeHint + ")");
                TextView help = AppTheme.text(context, helper, 12, labelColor, false);
                help.setPadding(0, 0, 0, AppTheme.dp(context, 4));
                card.addView(help);
            }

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
                spinner.setBackground(spinnerBackground(context));
                int hPad = AppTheme.dp(context, 10);
                int vPad = AppTheme.dp(context, 8);
                spinner.setPadding(hPad, vPad, AppTheme.dp(context, 36), vPad);
                control = spinner;
            } else if ("text".equals(kind)) {
                EditText entry = styledEditText(context);
                entry.setInputType(InputType.TYPE_CLASS_TEXT);
                entry.setSingleLine(true);
                entry.setText(field.optString("default", ""));
                entry.addTextChangedListener(watcher(entry, changed));
                entries.add(entry);
                control = entry;
            } else {
                EditText entry = styledEditText(context);
                int type = InputType.TYPE_CLASS_NUMBER | InputType.TYPE_NUMBER_FLAG_SIGNED;
                boolean decimal = "number".equals(kind);
                char separator = java.text.DecimalFormatSymbols.getInstance().getDecimalSeparator();
                entry.setKeyListener(DigitsKeyListener.getInstance(decimal ? "0123456789+-.eE" + separator : "0123456789+-"));
                entry.setRawInputType(decimal ? type | InputType.TYPE_NUMBER_FLAG_DECIMAL : type);
                entry.setSingleLine(true);
                if (!rangeHint.isEmpty()) {
                    entry.setHint(rangeHint);
                    entry.setHintTextColor(AppTheme.MUTED);
                }
                entry.setText(field.has("default") ? NumericText.display(field.get("default")) : "");
                entry.addTextChangedListener(watcher(entry, changed));
                entries.add(entry);
                control = entry;
            }
            control.setId(View.generateViewId());
            control.setSaveEnabled(false);
            title.setLabelFor(control.getId());
            if (!(control instanceof EditText)) {
                control.setContentDescription(label);
            }
            control.setMinimumHeight(AppTheme.dp(context, 48));
            controls.put(field.getString("name"), control);
            card.addView(control, new LinearLayout.LayoutParams(-1, -2));
        }
        for (int i = 0; i < entries.size(); i++) {
            EditText entry = entries.get(i);
            boolean last = i == entries.size() - 1;
            entry.setImeOptions(last ? EditorInfo.IME_ACTION_DONE : EditorInfo.IME_ACTION_NEXT);
            if (last && onSubmit != null) {
                entry.setOnEditorActionListener((v, actionId, event) -> {
                    if (actionId == EditorInfo.IME_ACTION_DONE) {
                        onSubmit.run();
                        return true;
                    }
                    return false;
                });
            }
        }
    }

    private static Drawable spinnerBackground(Context context) {
        Drawable box = AppTheme.bordered(context, AppTheme.PAPER, AppTheme.BORDER, 1, 10);
        Drawable chevron = new DropdownChevronDrawable(context, AppTheme.MUTED);
        return new LayerDrawable(new Drawable[] {box, chevron});
    }

    private static final class DropdownChevronDrawable extends Drawable {
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path path = new Path();
        private final int rightMarginPx;
        private final int halfWidthPx;
        private final int halfHeightPx;

        DropdownChevronDrawable(Context context, int color) {
            paint.setColor(color);
            paint.setStyle(Paint.Style.STROKE);
            paint.setStrokeWidth(Math.max(2f, AppTheme.dp(context, 2)));
            paint.setStrokeCap(Paint.Cap.ROUND);
            paint.setStrokeJoin(Paint.Join.ROUND);
            rightMarginPx = AppTheme.dp(context, 14);
            halfWidthPx = AppTheme.dp(context, 5);
            halfHeightPx = AppTheme.dp(context, 3);
        }

        @Override
        public void draw(Canvas canvas) {
            Rect b = getBounds();
            if (b.isEmpty()) return;
            float cx = b.right - rightMarginPx - halfWidthPx;
            float cy = b.exactCenterY();
            path.reset();
            path.moveTo(cx - halfWidthPx, cy - halfHeightPx);
            path.lineTo(cx, cy + halfHeightPx);
            path.lineTo(cx + halfWidthPx, cy - halfHeightPx);
            canvas.drawPath(path, paint);
        }

        @Override
        public void setAlpha(int alpha) {
            paint.setAlpha(alpha);
        }

        @Override
        public void setColorFilter(ColorFilter colorFilter) {
            paint.setColorFilter(colorFilter);
        }

        @Override
        @SuppressWarnings("deprecation")
        public int getOpacity() {
            return PixelFormat.TRANSLUCENT;
        }
    }

    private static EditText styledEditText(Context context) {
        EditText entry = new EditText(context);
        entry.setTextSize(15);
        entry.setTextColor(AppTheme.INK);
        entry.setBackground(AppTheme.bordered(context, AppTheme.PAPER, AppTheme.BORDER, 1, 10));
        int hPad = AppTheme.dp(context, 12);
        int vPad = AppTheme.dp(context, 10);
        entry.setPadding(hPad, vPad, hPad, vPad);
        if (Build.VERSION.SDK_INT >= 26) {
            entry.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
        }
        return entry;
    }

    private static TextWatcher watcher(EditText entry, Runnable changed) {
        return new TextWatcher() {
            public void beforeTextChanged(CharSequence s, int start, int count, int after) {}
            public void onTextChanged(CharSequence s, int start, int before, int count) {
                if (entry.getError() != null) {
                    entry.setError(null);
                }
                changed.run();
            }
            public void afterTextChanged(Editable value) {}
        };
    }

    String validate(JSONArray fields) {
        String firstError = null;
        View firstInvalid = null;
        for (int i = 0; i < fields.length(); i++) {
            JSONObject field = fields.optJSONObject(i);
            if (field == null) continue;
            String name = field.optString("name");
            View control = controls.get(name);
            if (control == null) continue;
            Object raw;
            if (control instanceof EditText) {
                raw = ((EditText) control).getText().toString();
            } else if (control instanceof Switch) {
                raw = ((Switch) control).isChecked();
            } else {
                raw = String.valueOf(((Spinner) control).getSelectedItem());
            }
            try {
                Object val = TabularInputs.value(field, raw);
                if (val instanceof Number && Math.abs(((Number) val).doubleValue()) > 1e12) {
                    throw new IOException(TabularInputs.errorLabel(field) + " must be between -1e12 and 1e12.");
                }
                if (control instanceof EditText) {
                    ((EditText) control).setError(null);
                }
            } catch (Exception error) {
                String msg = error.getMessage() != null ? error.getMessage() : "Check this input.";
                if (control instanceof EditText) {
                    ((EditText) control).setError(msg);
                }
                if (firstError == null) {
                    firstError = msg;
                    firstInvalid = control;
                }
            }
        }
        if (firstInvalid != null) {
            firstInvalid.requestFocus();
        }
        return firstError;
    }

    private static String formatRangeHint(JSONObject field, String kind) {
        if (!"integer".equals(kind) && !"number".equals(kind)) {
            return "";
        }
        boolean hasMin = field.has("minimum");
        boolean hasMax = field.has("maximum");
        if (hasMin && hasMax) {
            return "Range " + NumericText.display(field.opt("minimum"))
                    + " to " + NumericText.display(field.opt("maximum"));
        }
        if (hasMin) {
            return "Min " + NumericText.display(field.opt("minimum"));
        }
        if (hasMax) {
            return "Max " + NumericText.display(field.opt("maximum"));
        }
        return "";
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
