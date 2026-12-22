package dev.aether.mobile;

import android.content.Context;
import android.text.TextUtils;
import android.view.Gravity;
import android.view.View;
import android.widget.LinearLayout;
import android.widget.TextView;
import java.util.Locale;
import org.json.JSONArray;
import org.json.JSONObject;

/** Renders run outputs, additive timing breakdown, memory tiles, and collapsible timeline boxes. */
final class ResultViewBuilder {
    private ResultViewBuilder() {}

    static void renderResultAndPerformance(
            Context context,
            LinearLayout container,
            RunStore.Record record) {
        renderResultAndPerformance(context, container, record, false);
    }

    static void renderResultAndPerformance(
            Context context,
            LinearLayout container,
            RunStore.Record record,
            boolean consumerMode) {
        container.removeAllViews();
        if (record.json.has("evaluation")) {
            addEvaluationBoxes(context, container, record);
            return;
        }
        addHeroBox(context, container, record, consumerMode);
        if (!consumerMode) {
            addPerformanceBox(context, container, record);
        }
    }

    static void renderConsumerTechnicalDrawer(
            Context context,
            LinearLayout container,
            RunStore.Record record) {
        container.removeAllViews();
        LinearLayout box = new LinearLayout(context);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setBackground(AppTheme.bordered(context, AppTheme.SURFACE, AppTheme.BORDER, 1, 14));
        box.setPadding(AppTheme.dp(context, 14), AppTheme.dp(context, 10),
                AppTheme.dp(context, 14), AppTheme.dp(context, 10));
        LinearLayout.LayoutParams boxLp = new LinearLayout.LayoutParams(-1, -2);
        boxLp.setMargins(0, AppTheme.dp(context, 12), 0, 0);

        LinearLayout header = new LinearLayout(context);
        header.setOrientation(LinearLayout.HORIZONTAL);
        header.setGravity(Gravity.CENTER_VERTICAL);
        header.setMinimumHeight(AppTheme.dp(context, 48));

        TextView title = AppTheme.text(context, "Technical details", 13, AppTheme.MUTED, true);
        header.addView(title, new LinearLayout.LayoutParams(0, -2, 1f));

        TextView chevron = AppTheme.mono(context, "\u25b8", 13, AppTheme.MUTED, true);
        header.addView(chevron);
        box.addView(header);

        LinearLayout body = new LinearLayout(context);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setVisibility(View.GONE);
        body.addView(AppTheme.divider(context, 6, 8));

        String rt = record.runtimeLine();
        String shortId = record.id().length() >= 8 ? record.id().substring(0, 8) : record.id();
        String metaLine = rt;
        if (!shortId.isEmpty()) {
            metaLine = metaLine.isEmpty() ? ("Run " + shortId) : (metaLine + " \u00b7 Run " + shortId);
        }
        if (!metaLine.isEmpty()) {
            TextView metaView = AppTheme.mono(context, metaLine, 11, AppTheme.MUTED, false);
            metaView.setPadding(0, 0, 0, AppTheme.dp(context, 6));
            body.addView(metaView);
        }

        addPerformanceBox(context, body, record);

        RunTimingBreakdown bd = record.breakdown();
        if (!bd.timeline.isEmpty()) {
            TextView eventsHeader = AppTheme.mono(context,
                    "EVENTS (" + bd.timeline.size() + ")", 11, AppTheme.MUTED, true);
            eventsHeader.setPadding(0, AppTheme.dp(context, 10), 0, AppTheme.dp(context, 4));
            body.addView(eventsHeader);
            appendTimelineRows(context, body, bd);
        }

        box.addView(body);
        header.setOnClickListener(v -> {
            boolean open = body.getVisibility() != View.VISIBLE;
            body.setVisibility(open ? View.VISIBLE : View.GONE);
            chevron.setText(open ? "\u25be" : "\u25b8");
        });
        container.addView(box, boxLp);
    }

    static void renderTimelineBox(
            Context context,
            LinearLayout container,
            RunStore.Record record,
            boolean expandedByDefault) {
        container.removeAllViews();
        if (record.json.has("evaluation")) {
            renderEvaluationDetailsBox(context, container, record, expandedByDefault);
            return;
        }
        RunTimingBreakdown bd = record.breakdown();
        if (bd.timeline.isEmpty()) {
            return;
        }
        LinearLayout box = new LinearLayout(context);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setBackground(AppTheme.bordered(context, AppTheme.SURFACE, AppTheme.BORDER, 1, 14));
        box.setPadding(AppTheme.dp(context, 14), AppTheme.dp(context, 12),
                AppTheme.dp(context, 14), AppTheme.dp(context, 12));
        LinearLayout.LayoutParams boxLp = new LinearLayout.LayoutParams(-1, -2);
        boxLp.setMargins(0, AppTheme.dp(context, 12), 0, 0);

        LinearLayout header = new LinearLayout(context);
        header.setOrientation(LinearLayout.HORIZONTAL);
        header.setGravity(Gravity.CENTER_VERTICAL);
        header.setMinimumHeight(AppTheme.dp(context, 48));

        TextView title = AppTheme.text(context,
                "Event timeline (" + bd.timeline.size() + ")", 14, AppTheme.INK, true);
        LinearLayout.LayoutParams titleLp = new LinearLayout.LayoutParams(0, -2, 1f);
        header.addView(title, titleLp);

        TextView chevron = AppTheme.mono(context, expandedByDefault ? "\u25be" : "\u25b8",
                14, AppTheme.MUTED, true);
        header.addView(chevron);
        box.addView(header);

        LinearLayout body = new LinearLayout(context);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setVisibility(expandedByDefault ? View.VISIBLE : View.GONE);
        body.addView(AppTheme.divider(context, 8, 6));
        appendTimelineRows(context, body, bd);

        box.addView(body);
        header.setOnClickListener(v -> {
            boolean open = body.getVisibility() != View.VISIBLE;
            body.setVisibility(open ? View.VISIBLE : View.GONE);
            chevron.setText(open ? "\u25be" : "\u25b8");
        });
        container.addView(box, boxLp);
    }

    private static void appendTimelineRows(
            Context context,
            LinearLayout body,
            RunTimingBreakdown bd) {
        for (RunTimingBreakdown.TimelineRow row : bd.timeline) {
            LinearLayout line = new LinearLayout(context);
            line.setOrientation(LinearLayout.HORIZONTAL);
            line.setPadding(0, AppTheme.dp(context, 3), 0, AppTheme.dp(context, 3));

            TextView offset = AppTheme.mono(context,
                    RunTimingBreakdown.formatOffsetMs(row.offsetMs), 11, AppTheme.INK, true);
            offset.setMinWidth(AppTheme.dp(context, 62));
            line.addView(offset);

            TextView delta = AppTheme.mono(context,
                    RunTimingBreakdown.formatDeltaMs(row.deltaMs), 11, AppTheme.MUTED, false);
            delta.setMinWidth(AppTheme.dp(context, 52));
            line.addView(delta);

            TextView msg = AppTheme.text(context, row.message, 12, AppTheme.MUTED, false);
            msg.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1f));
            line.addView(msg);

            body.addView(line);
        }
    }

    private static void addHeroBox(Context context, LinearLayout container, RunStore.Record record, boolean consumerMode) {
        JSONObject output = record.json.optJSONObject("outputs");
        boolean ok = output != null && "success".equals(record.json.optString("status"));
        String modelState = record.json.optString("model_state", "unknown");

        LinearLayout hero = new LinearLayout(context);
        hero.setOrientation(LinearLayout.VERTICAL);
        int borderColor = !ok
                ? AppTheme.DANGER
                : (consumerMode ? AppTheme.activeAccent : ("cold".equals(modelState) ? AppTheme.NAVY : AppTheme.activeAccent));
        int bgColor = ok ? AppTheme.CARD : AppTheme.DANGER_SOFT;
        hero.setBackground(AppTheme.bordered(context, bgColor, borderColor, 1, 14));
        hero.setPadding(AppTheme.dp(context, 14), AppTheme.dp(context, 14),
                AppTheme.dp(context, 14), AppTheme.dp(context, 14));
        LinearLayout.LayoutParams heroLp = new LinearLayout.LayoutParams(-1, -2);
        heroLp.setMargins(0, AppTheme.dp(context, 12), 0, 0);

        // Badge strip row: runtime badge on left, COLD / WARM / FAILED badge on right
        LinearLayout badgeRow = new LinearLayout(context);
        badgeRow.setOrientation(LinearLayout.HORIZONTAL);
        badgeRow.setGravity(Gravity.CENTER_VERTICAL);

        String example = record.json.optString("example_name");
        String headerTitle;
        if (consumerMode) {
            headerTitle = ok
                    ? (example.isEmpty() ? "RESULT" : ("EXAMPLE \u00b7 " + example.toUpperCase(Locale.ROOT)))
                    : "COULD NOT RUN";
        } else {
            headerTitle = ok
                    ? (example.isEmpty() ? "PREDICTION RESULT" : ("EXAMPLE \u00b7 " + example.toUpperCase(Locale.ROOT)))
                    : "RUN STOPPED";
        }
        TextView label = AppTheme.mono(context, headerTitle, 11, AppTheme.MUTED, true);
        label.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1f));
        label.setSingleLine(true);
        label.setEllipsize(TextUtils.TruncateAt.END);
        badgeRow.addView(label);

        if (!ok) {
            badgeRow.addView(AppTheme.pill(context, "FAILED", AppTheme.DANGER, 0xFFFFFFFF));
        } else if (!consumerMode) {
            if ("cold".equals(modelState)) {
                badgeRow.addView(AppTheme.pill(context, "COLD RUN", AppTheme.VERMILION_SOFT, AppTheme.VERMILION_TEXT));
            } else if ("warm".equals(modelState)) {
                badgeRow.addView(AppTheme.pill(context, "WARM RUN", AppTheme.activeAccentSoft, AppTheme.activeAccentText));
            }
        }
        hero.addView(badgeRow);

        if (!ok) {
            TextView err = AppTheme.text(context, record.json.optString("error", "Run failed."),
                    15, AppTheme.DANGER, true);
            err.setPadding(0, AppTheme.dp(context, 8), 0, 0);
            err.setTextIsSelectable(true);
            hero.addView(err);
        } else {
            renderStructuredOutputs(context, hero, record.json.optJSONArray("result_views"), output, record.json.optJSONObject("result_labels"));
        }

        if (!consumerMode) {
            // Metadata pills at bottom of hero box
            LinearLayout metaRow = new LinearLayout(context);
            metaRow.setOrientation(LinearLayout.HORIZONTAL);
            metaRow.setGravity(Gravity.CENTER_VERTICAL);
            LinearLayout.LayoutParams metaLp = new LinearLayout.LayoutParams(-1, -2);
            metaLp.setMargins(0, AppTheme.dp(context, 12), 0, 0);

            String rt = record.runtimeLine();
            if (!rt.isEmpty()) {
                TextView rtPill = AppTheme.pill(context, rt, AppTheme.SURFACE, AppTheme.MUTED);
                metaRow.addView(rtPill);
            }
            String shortId = record.id().length() >= 8 ? record.id().substring(0, 8) : record.id();
            if (!shortId.isEmpty()) {
                TextView idView = AppTheme.mono(context, "Run " + shortId, 11, AppTheme.MUTED, false);
                LinearLayout.LayoutParams idLp = new LinearLayout.LayoutParams(-2, -2);
                idLp.setMargins(rt.isEmpty() ? 0 : AppTheme.dp(context, 8), 0, 0, 0);
                metaRow.addView(idView, idLp);
            }
            if (metaRow.getChildCount() > 0) {
                hero.addView(metaRow, metaLp);
            }
        }

        container.addView(hero, heroLp);
    }

    private static void renderStructuredOutputs(
            Context context,
            LinearLayout hero,
            JSONArray views,
            JSONObject output,
            JSONObject legacyLabels) {
        if (views == null || views.length() == 0) {
            String title = legacyLabels == null ? "Prediction" : legacyLabels.optString("prediction", "Prediction");
            addScalarOutput(context, hero, title, output.optString("prediction"), "", null);
            JSONArray scores = output.optJSONArray("scores");
            JSONArray classes = output.optJSONArray("classes");
            if (scores != null && classes != null) {
                addScoreBars(context, hero,
                        legacyLabels == null ? "Scores" : legacyLabels.optString("scores", "Scores"),
                        scores, classes);
            }
            return;
        }
        JSONArray classes = output.optJSONArray("classes");
        for (int i = 0; i < views.length(); i++) {
            JSONObject control = views.optJSONObject(i);
            if (control == null) continue;
            String key = control.optString("name");
            String label = control.optString("label", key);
            String viewType = control.optString("view");
            String unit = control.optString("unit", "");
            String desc = control.has("description") ? control.optString("description") : null;

            JSONArray arr = output.optJSONArray(key);
            JSONObject obj = output.optJSONObject(key);
            if ("scores".equals(viewType) && arr != null) {
                addScoreBars(context, hero, label, arr, classes);
            } else if ("boxes".equals(viewType) && arr != null) {
                addBoxDetections(context, hero, label, arr);
            } else if ("mask".equals(viewType) && obj != null) {
                addMaskSummary(context, hero, label, obj);
            } else if ("keypoints".equals(viewType) && obj != null) {
                addKeypointsSummary(context, hero, label, obj);
            } else if ("tokens".equals(viewType) && arr != null) {
                addTokenEntities(context, hero, label, arr);
            } else {
                addScalarOutput(context, hero, label, output.optString(key), unit, desc);
            }
        }
    }

    private static void addScalarOutput(
            Context context,
            LinearLayout hero,
            String label,
            String value,
            String unit,
            String description) {
        TextView lbl = AppTheme.text(context, label, 13, AppTheme.MUTED, true);
        lbl.setPadding(0, AppTheme.dp(context, 10), 0, AppTheme.dp(context, 2));
        hero.addView(lbl);

        LinearLayout valRow = new LinearLayout(context);
        valRow.setOrientation(LinearLayout.HORIZONTAL);
        valRow.setBaselineAligned(true);

        TextView mainVal = AppTheme.text(context, value, 24, AppTheme.INK, true);
        mainVal.setTextIsSelectable(true);
        valRow.addView(mainVal);

        if (unit != null && !unit.isEmpty()) {
            TextView unitView = AppTheme.mono(context, unit, 14, AppTheme.MUTED, true);
            unitView.setPadding(AppTheme.dp(context, 6), 0, 0, 0);
            valRow.addView(unitView);
        }
        hero.addView(valRow);

        if (description != null && !description.isEmpty()) {
            TextView descView = AppTheme.text(context, description, 12, AppTheme.MUTED, false);
            descView.setPadding(0, AppTheme.dp(context, 2), 0, 0);
            hero.addView(descView);
        }
    }

    private static void addScoreBars(
            Context context,
            LinearLayout hero,
            String heading,
            JSONArray scores,
            JSONArray classes) {
        TextView lbl = AppTheme.text(context, heading, 13, AppTheme.MUTED, true);
        lbl.setPadding(0, AppTheme.dp(context, 12), 0, AppTheme.dp(context, 4));
        hero.addView(lbl);

        int topIndex = 0;
        double topVal = -Double.MAX_VALUE;
        for (int i = 0; i < scores.length(); i++) {
            double v = scores.optDouble(i, 0.0);
            if (v > topVal) {
                topVal = v;
                topIndex = i;
            }
        }

        for (int i = 0; i < scores.length(); i++) {
            double score = scores.optDouble(i, 0.0);
            double clamped = Math.max(0.0, Math.min(1.0, score));
            String className = classes != null ? classes.optString(i, "Class " + i) : "Class " + i;
            boolean best = i == topIndex;

            LinearLayout row = new LinearLayout(context);
            row.setOrientation(LinearLayout.VERTICAL);
            row.setPadding(0, AppTheme.dp(context, 3), 0, AppTheme.dp(context, 5));

            LinearLayout labelRow = new LinearLayout(context);
            labelRow.setOrientation(LinearLayout.HORIZONTAL);
            TextView nameView = AppTheme.text(context, className, 13, best ? AppTheme.INK : AppTheme.MUTED, best);
            nameView.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1f));
            labelRow.addView(nameView);
            TextView scoreView = AppTheme.mono(context, String.format(Locale.ROOT, "%.3f", score),
                    12, best ? AppTheme.activeAccentText : AppTheme.MUTED, best);
            labelRow.addView(scoreView);
            row.addView(labelRow);

            LinearLayout track = new LinearLayout(context);
            track.setOrientation(LinearLayout.HORIZONTAL);
            track.setBackground(AppTheme.rounded(context, AppTheme.SURFACE, 4));
            LinearLayout.LayoutParams trackLp = new LinearLayout.LayoutParams(-1, AppTheme.dp(context, 6));
            trackLp.setMargins(0, AppTheme.dp(context, 4), 0, 0);

            int pct = (int) Math.round(clamped * 100.0);
            if (pct > 0) {
                View fill = new View(context);
                fill.setBackground(AppTheme.rounded(context, best ? AppTheme.activeAccent : 0xFF9EB0C7, 4));
                track.addView(fill, new LinearLayout.LayoutParams(0, -1, pct));
            }
            if (pct < 100) {
                View empty = new View(context);
                track.addView(empty, new LinearLayout.LayoutParams(0, -1, 100 - pct));
            }
            row.addView(track, trackLp);
            hero.addView(row);
        }
    }

    private static void addBoxDetections(
            Context context,
            LinearLayout hero,
            String heading,
            JSONArray boxes) {
        TextView lbl = AppTheme.text(context, heading + " (" + boxes.length() + ")", 13, AppTheme.MUTED, true);
        lbl.setPadding(0, AppTheme.dp(context, 10), 0, AppTheme.dp(context, 4));
        hero.addView(lbl);

        if (boxes.length() == 0) {
            hero.addView(AppTheme.text(context, "No detections above threshold", 13, AppTheme.MUTED, false));
            return;
        }
        for (int i = 0; i < boxes.length(); i++) {
            JSONObject item = boxes.optJSONObject(i);
            if (item == null) continue;
            JSONArray coords = item.optJSONArray("box");
            String boxText = coords != null && coords.length() == 4
                    ? String.format(Locale.ROOT, "[%.2f, %.2f, %.2f, %.2f]",
                    coords.optDouble(0), coords.optDouble(1), coords.optDouble(2), coords.optDouble(3))
                    : "[]";
            LinearLayout row = new LinearLayout(context);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setPadding(0, AppTheme.dp(context, 3), 0, AppTheme.dp(context, 3));
            TextView tag = AppTheme.text(context,
                    String.format(Locale.ROOT, "%s \u00b7 %.3f", item.optString("label"), item.optDouble("score")),
                    13, AppTheme.INK, true);
            tag.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1f));
            row.addView(tag);
            row.addView(AppTheme.mono(context, boxText, 11, AppTheme.MUTED, false));
            hero.addView(row);
        }
    }

    private static void addMaskSummary(Context context, LinearLayout hero, String heading, JSONObject maskObj) {
        int mw = maskObj.optInt("width", 0);
        int mh = maskObj.optInt("height", 0);
        TextView lbl = AppTheme.text(context, heading + " (" + mw + "\u00d7" + mh + ")", 13, AppTheme.MUTED, true);
        lbl.setPadding(0, AppTheme.dp(context, 10), 0, AppTheme.dp(context, 4));
        hero.addView(lbl);

        JSONArray labels = maskObj.optJSONArray("labels");
        JSONObject coverage = maskObj.optJSONObject("coverage");
        if (labels == null || coverage == null) {
            return;
        }
        JSONArray scores = new JSONArray();
        for (int i = 0; i < labels.length(); i++) {
            double cov = coverage.optDouble(labels.optString(i), 0.0);
            try {
                scores.put(Double.isFinite(cov) ? cov : 0.0);
            } catch (org.json.JSONException ignored) {
                scores.put(0);
            }
        }
        addScoreBars(context, hero, "Class coverage", scores, labels);
    }

    private static void addKeypointsSummary(Context context, LinearLayout hero, String heading, JSONObject kpObj) {
        JSONArray pts = kpObj.optJSONArray("points");
        int visible = 0;
        if (pts != null) {
            for (int i = 0; i < pts.length(); i++) {
                JSONObject p = pts.optJSONObject(i);
                if (p != null && p.optBoolean("visible")) visible++;
            }
        }
        TextView lbl = AppTheme.text(context, heading + " (" + visible + "/" + (pts == null ? 0 : pts.length()) + " visible)", 13, AppTheme.MUTED, true);
        lbl.setPadding(0, AppTheme.dp(context, 10), 0, AppTheme.dp(context, 4));
        hero.addView(lbl);
        if (pts == null || visible == 0) {
            hero.addView(AppTheme.text(context, "No keypoints above threshold", 13, AppTheme.MUTED, false));
            return;
        }
        for (int i = 0; i < pts.length(); i++) {
            JSONObject pt = pts.optJSONObject(i);
            if (pt == null || !pt.optBoolean("visible")) continue;
            LinearLayout row = new LinearLayout(context);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setPadding(0, AppTheme.dp(context, 2), 0, AppTheme.dp(context, 2));
            TextView name = AppTheme.text(context,
                    String.format(Locale.ROOT, "%s \u00b7 %.2f", pt.optString("label"), pt.optDouble("score")),
                    13, AppTheme.INK, true);
            name.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1f));
            row.addView(name);
            row.addView(AppTheme.mono(context,
                    String.format(Locale.ROOT, "(%.2f, %.2f)", pt.optDouble("x"), pt.optDouble("y")),
                    11, AppTheme.MUTED, false));
            hero.addView(row);
        }
    }

    private static void addTokenEntities(Context context, LinearLayout hero, String heading, JSONArray tokens) {
        TextView lbl = AppTheme.text(context, heading + " (" + tokens.length() + ")", 13, AppTheme.MUTED, true);
        lbl.setPadding(0, AppTheme.dp(context, 10), 0, AppTheme.dp(context, 4));
        hero.addView(lbl);
        if (tokens.length() == 0) {
            hero.addView(AppTheme.text(context, "No tagged tokens found", 13, AppTheme.MUTED, false));
            return;
        }
        for (int i = 0; i < tokens.length(); i++) {
            JSONObject item = tokens.optJSONObject(i);
            if (item == null) continue;
            LinearLayout row = new LinearLayout(context);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setPadding(0, AppTheme.dp(context, 2), 0, AppTheme.dp(context, 2));
            TextView tok = AppTheme.text(context, item.optString("token"), 13, AppTheme.INK, true);
            tok.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1f));
            row.addView(tok);
            row.addView(AppTheme.mono(context,
                    String.format(Locale.ROOT, "%s \u00b7 %.2f", item.optString("label"), item.optDouble("score")),
                    11, AppTheme.activeAccentText, true));
            hero.addView(row);
        }
    }

    private static void addPerformanceBox(Context context, LinearLayout container, RunStore.Record record) {
        RunTimingBreakdown bd = record.breakdown();
        LinearLayout perf = new LinearLayout(context);
        perf.setOrientation(LinearLayout.VERTICAL);
        perf.setBackground(AppTheme.bordered(context, AppTheme.SURFACE, AppTheme.BORDER, 1, 14));
        perf.setPadding(AppTheme.dp(context, 14), AppTheme.dp(context, 12),
                AppTheme.dp(context, 14), AppTheme.dp(context, 14));
        LinearLayout.LayoutParams perfLp = new LinearLayout.LayoutParams(-1, -2);
        perfLp.setMargins(0, AppTheme.dp(context, 10), 0, 0);

        TextView sectionTitle = AppTheme.mono(context, "PERFORMANCE & MEMORY", 11, AppTheme.MUTED, true);
        perf.addView(sectionTitle);

        // Header timing row — preserves "Total pipeline time" string for UI readability and tests.
        LinearLayout totalRow = new LinearLayout(context);
        totalRow.setOrientation(LinearLayout.HORIZONTAL);
        totalRow.setGravity(Gravity.CENTER_VERTICAL);
        totalRow.setPadding(0, AppTheme.dp(context, 6), 0, AppTheme.dp(context, 6));

        String stateWord = record.json.has("timing_schema_version")
                ? (bd.valid ? ("complete".equals(record.json.optString("timing_state"))
                        ? "Total pipeline time" : "Partial pipeline time")
                        : "Pipeline did not start")
                : "Recorded time";
        TextView totalLbl = AppTheme.text(context, stateWord, 15, AppTheme.INK, true);
        totalLbl.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1f));
        totalRow.addView(totalLbl);

        if (bd.valid) {
            TextView totalVal = AppTheme.mono(context, RunTimingBreakdown.formatMs(bd.totalPipelineMs),
                    17, AppTheme.INK, true);
            totalVal.setTextIsSelectable(true);
            totalRow.addView(totalVal);
        }
        perf.addView(totalRow);

        // Benchmark 4-tile KPI strip if present
        JSONObject bench = record.json.optJSONObject("benchmark");
        if (bench != null) {
            boolean firstWarm = bench.optBoolean("first_run_was_warm", false);
            LinearLayout kpiGrid = new LinearLayout(context);
            kpiGrid.setOrientation(LinearLayout.HORIZONTAL);
            LinearLayout.LayoutParams kpiLp = new LinearLayout.LayoutParams(-1, -2);
            kpiLp.setMargins(0, AppTheme.dp(context, 4), 0, AppTheme.dp(context, 10));

            addMiniTile(context, kpiGrid, firstWarm ? "1ST RUN" : "COLD",
                    RunTimingBreakdown.formatMs(bench.optDouble("cold_ms")),
                    firstWarm ? AppTheme.activeAccentText : AppTheme.VERMILION_TEXT, false, true);
            addMiniTile(context, kpiGrid, "MEDIAN",
                    RunTimingBreakdown.formatMs(bench.optDouble("median_ms")), AppTheme.INK, true, true);
            addMiniTile(context, kpiGrid, "P95",
                    RunTimingBreakdown.formatMs(bench.optDouble("p95_ms")), AppTheme.INK, true, true);
            addMiniTile(context, kpiGrid, "RATE",
                    String.format(Locale.ROOT, "%.0f/s", bench.optDouble("throughput_rps")), AppTheme.activeAccentText, true, true);
            perf.addView(kpiGrid, kpiLp);
        }

        // Stacked breakdown bar + additive rows
        if (bd.valid && !bd.steps.isEmpty()) {
            if (bd.totalPipelineMs > 0.0) {
                int loadW = (int) Math.round(bd.loadFraction * 100.0);
                int inferW = (int) Math.round(bd.inferenceFraction * 100.0);
                int overW = Math.max(0, 100 - loadW - inferW);

                LinearLayout bar = new LinearLayout(context);
                bar.setOrientation(LinearLayout.HORIZONTAL);
                bar.setBackground(AppTheme.rounded(context, AppTheme.BORDER, 4));
                LinearLayout.LayoutParams barLp = new LinearLayout.LayoutParams(-1, AppTheme.dp(context, 7));
                barLp.setMargins(0, AppTheme.dp(context, 2), 0, AppTheme.dp(context, 8));

                if (loadW > 0) {
                    View v = new View(context);
                    v.setBackgroundColor(AppTheme.VERMILION);
                    bar.addView(v, new LinearLayout.LayoutParams(0, -1, loadW));
                }
                if (inferW > 0) {
                    View v = new View(context);
                    v.setBackgroundColor(AppTheme.activeAccent);
                    bar.addView(v, new LinearLayout.LayoutParams(0, -1, inferW));
                }
                if (overW > 0) {
                    View v = new View(context);
                    v.setBackgroundColor(0xFFC5D0E0);
                    bar.addView(v, new LinearLayout.LayoutParams(0, -1, overW));
                }
                perf.addView(bar, barLp);
            }

            if (bd.modelLoadMs > 0.05) {
                addMetricRow(context, perf, "Model load (one-time cold)",
                        RunTimingBreakdown.formatMs(bd.modelLoadMs), AppTheme.VERMILION_TEXT, false);
            } else if ("warm".equals(bd.modelState)) {
                addMetricRow(context, perf, "Model load (cached warm)", "0.0 ms", AppTheme.MUTED, false);
            }

            for (RunTimingBreakdown.StepRow step : bd.steps) {
                String lbl = step.failed ? step.label + " (failed)" : step.label;
                addMetricRow(context, perf, lbl, RunTimingBreakdown.formatMs(step.pureMs),
                        step.failed ? AppTheme.DANGER : AppTheme.activeAccentText, false);
            }

            if (bd.overheadMs >= 0.05) {
                addMetricRow(context, perf, "Step & dispatch overhead",
                        RunTimingBreakdown.formatMs(bd.overheadMs), AppTheme.MUTED, false);
            }

            perf.addView(AppTheme.divider(context, 6, 6));
            addMetricRow(context, perf, "Input validation (pre-run)",
                    RunTimingBreakdown.formatMs(bd.validationMs), AppTheme.MUTED, false);
            addMetricRow(context, perf, "End-to-end (from tap)",
                    RunTimingBreakdown.formatMs(bd.endToEndMs), AppTheme.INK, true);
        }

        // Memory 3-tile row
        addMemoryGrid(context, perf, record.json.optJSONObject("memory"));

        container.addView(perf, perfLp);
    }

    private static void addMemoryGrid(Context context, LinearLayout parent, JSONObject mem) {
        if (mem == null || (!mem.has("rss_after_mb") && !mem.has("rss_peak_mb"))) {
            return;
        }
        LinearLayout memGrid = new LinearLayout(context);
        memGrid.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams memLp = new LinearLayout.LayoutParams(-1, -2);
        memLp.setMargins(0, AppTheme.dp(context, 10), 0, 0);

        String rss = mem.has("rss_after_mb") ? mem.optLong("rss_after_mb") + " MB" : "\u2014";
        String peak = mem.has("rss_peak_mb") ? mem.optLong("rss_peak_mb") + " MB" : "\u2014";
        long d = mem.has("rss_delta_mb") ? mem.optLong("rss_delta_mb", Long.MIN_VALUE) : Long.MIN_VALUE;
        String delta = d == Long.MIN_VALUE ? "\u2014" : ((d >= 0 ? "+" : "") + d + " MB");

        addMiniTile(context, memGrid, "RSS", rss, AppTheme.INK, false, false);
        addMiniTile(context, memGrid, "PEAK", peak, AppTheme.INK, true, false);
        addMiniTile(context, memGrid, "DELTA", delta, d > 0 ? AppTheme.VERMILION_TEXT : AppTheme.MUTED, true, false);
        parent.addView(memGrid, memLp);
    }

    private static void addEvaluationBoxes(Context context, LinearLayout container, RunStore.Record record) {
        JSONObject eval = record.json.optJSONObject("evaluation");
        boolean ok = "success".equals(record.json.optString("status"))
                && eval != null && eval.optInt("rows_evaluated", 0) > 0;
        int rowsEvaluated = eval == null ? 0 : eval.optInt("rows_evaluated", 0);
        int rowsTotal = eval == null ? 0 : eval.optInt("rows_total", 0);
        int rowsFailed = eval == null ? 0 : eval.optInt("rows_failed", 0);

        LinearLayout hero = new LinearLayout(context);
        hero.setOrientation(LinearLayout.VERTICAL);
        int borderColor = !ok ? AppTheme.DANGER : (rowsFailed > 0 ? AppTheme.VERMILION : AppTheme.activeAccent);
        int bgColor = ok ? AppTheme.CARD : AppTheme.DANGER_SOFT;
        hero.setBackground(AppTheme.bordered(context, bgColor, borderColor, 1, 14));
        hero.setPadding(AppTheme.dp(context, 14), AppTheme.dp(context, 14),
                AppTheme.dp(context, 14), AppTheme.dp(context, 14));
        LinearLayout.LayoutParams heroLp = new LinearLayout.LayoutParams(-1, -2);
        heroLp.setMargins(0, AppTheme.dp(context, 12), 0, 0);

        LinearLayout badgeRow = new LinearLayout(context);
        badgeRow.setOrientation(LinearLayout.HORIZONTAL);
        badgeRow.setGravity(Gravity.CENTER_VERTICAL);

        String headerTitle = ok
                ? ("EVALUATION \u00b7 " + rowsEvaluated + " ROW" + (rowsEvaluated == 1 ? "" : "S"))
                : "EVALUATION STOPPED";
        TextView label = AppTheme.mono(context, headerTitle, 11, AppTheme.MUTED, true);
        label.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1f));
        label.setSingleLine(true);
        label.setEllipsize(TextUtils.TruncateAt.END);
        badgeRow.addView(label);

        if (!ok) {
            badgeRow.addView(AppTheme.pill(context, "FAILED", AppTheme.DANGER, 0xFFFFFFFF));
        } else if (rowsFailed > 0) {
            badgeRow.addView(AppTheme.pill(context, rowsFailed + " ERRORS", AppTheme.VERMILION_SOFT, AppTheme.VERMILION_TEXT));
        } else {
            badgeRow.addView(AppTheme.pill(context, "PASS", AppTheme.activeAccentSoft, AppTheme.activeAccentText));
        }
        hero.addView(badgeRow);

        if (!ok) {
            String errMsg = record.json.optString("error", "Evaluation failed.");
            TextView err = AppTheme.text(context, errMsg, 15, AppTheme.DANGER, true);
            err.setPadding(0, AppTheme.dp(context, 8), 0, 0);
            err.setTextIsSelectable(true);
            hero.addView(err);
        } else {
            String source = eval.optString("source");
            if (!source.isEmpty()) {
                TextView srcView = AppTheme.text(context, "Dataset: " + source + " (" + rowsEvaluated + "/" + rowsTotal + " rows)",
                        13, AppTheme.MUTED, false);
                srcView.setPadding(0, AppTheme.dp(context, 6), 0, AppTheme.dp(context, 4));
                hero.addView(srcView);
            }

            JSONObject metrics = eval.optJSONObject("metrics");
            JSONArray views = record.json.optJSONArray("result_views");
            if (metrics != null) {
                String primary = eval.optString("primary_output");
                java.util.List<String> keys = new java.util.ArrayList<>();
                if (!primary.isEmpty() && metrics.has(primary)) {
                    keys.add(primary);
                }
                for (java.util.Iterator<String> it = metrics.keys(); it.hasNext();) {
                    String k = it.next();
                    if (!keys.contains(k)) {
                        keys.add(k);
                    }
                }
                for (int idx = 0; idx < keys.size(); idx++) {
                    String key = keys.get(idx);
                    JSONObject metric = metrics.optJSONObject(key);
                    if (metric == null) continue;
                    if (idx > 0) {
                        hero.addView(AppTheme.divider(context, 10, 6));
                    }
                    String displayLabel = outputDisplayLabel(views, key);
                    hero.addView(AppTheme.text(context, displayLabel, 15, AppTheme.INK, true));

                    String task = metric.optString("task");
                    LinearLayout kpiGrid = new LinearLayout(context);
                    kpiGrid.setOrientation(LinearLayout.HORIZONTAL);
                    LinearLayout.LayoutParams kpiLp = new LinearLayout.LayoutParams(-1, -2);
                    kpiLp.setMargins(0, AppTheme.dp(context, 6), 0, AppTheme.dp(context, 4));

                    if ("regression".equals(task)) {
                        addMiniTile(context, kpiGrid, "MAE", formatEvalCompact(metric.optDouble("mae")), AppTheme.INK, false, true);
                        addMiniTile(context, kpiGrid, "RMSE", formatEvalCompact(metric.optDouble("rmse")), AppTheme.INK, true, true);
                        String r2Str = metric.isNull("r2") ? "\u2014" : String.format(Locale.ROOT, "%.3f", metric.optDouble("r2"));
                        addMiniTile(context, kpiGrid, "R\u00b2", r2Str, AppTheme.activeAccentText, true, true);
                        addMiniTile(context, kpiGrid, "MAX ERR", formatEvalCompact(metric.optDouble("max_error")), AppTheme.VERMILION_TEXT, true, true);
                        hero.addView(kpiGrid, kpiLp);
                    } else if ("classification".equals(task)) {
                        int count = metric.optInt("count");
                        int correct = metric.optInt("correct");
                        addMiniTile(context, kpiGrid, "ACCURACY",
                                String.format(Locale.ROOT, "%.1f%%", metric.optDouble("accuracy") * 100.0),
                                AppTheme.activeAccentText, false, true);
                        addMiniTile(context, kpiGrid, "MACRO F1",
                                String.format(Locale.ROOT, "%.3f", metric.optDouble("macro_f1")),
                                AppTheme.INK, true, true);
                        addMiniTile(context, kpiGrid, "CORRECT", correct + "/" + count, AppTheme.INK, true, true);
                        addMiniTile(context, kpiGrid, "MISSES", String.valueOf(count - correct),
                                (count - correct) > 0 ? AppTheme.VERMILION_TEXT : AppTheme.MUTED, true, true);
                        hero.addView(kpiGrid, kpiLp);

                        JSONArray classes = metric.optJSONArray("classes");
                        JSONObject perClass = metric.optJSONObject("per_class");
                        if (classes != null && perClass != null && classes.length() > 0 && classes.length() <= 12) {
                            TextView pcHeader = AppTheme.mono(context, "PER-CLASS F1", 10, AppTheme.MUTED, true);
                            pcHeader.setPadding(0, AppTheme.dp(context, 6), 0, AppTheme.dp(context, 2));
                            hero.addView(pcHeader);
                            for (int c = 0; c < classes.length(); c++) {
                                String cname = classes.optString(c);
                                JSONObject cs = perClass.optJSONObject(cname);
                                if (cs == null) continue;
                                String val = String.format(Locale.ROOT, "P %.2f \u00b7 R %.2f \u00b7 F1 %.2f (%d)",
                                        cs.optDouble("precision"), cs.optDouble("recall"),
                                        cs.optDouble("f1"), cs.optInt("support"));
                                addMetricRow(context, hero, cname, val, AppTheme.INK, false);
                            }
                        }
                    }
                }
            }

            if (rowsFailed > 0) {
                JSONArray errors = eval.optJSONArray("errors");
                String firstErr = errors != null && errors.length() > 0 && errors.optJSONObject(0) != null
                        ? errors.optJSONObject(0).optString("message") : "";
                String note = rowsFailed + " row" + (rowsFailed == 1 ? "" : "s") + " failed"
                        + (firstErr.isEmpty() ? "." : ": " + firstErr);
                TextView errNote = AppTheme.text(context, note, 12, AppTheme.VERMILION_TEXT, true);
                errNote.setPadding(0, AppTheme.dp(context, 6), 0, 0);
                hero.addView(errNote);
            }
        }

        LinearLayout metaRow = new LinearLayout(context);
        metaRow.setOrientation(LinearLayout.HORIZONTAL);
        metaRow.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams metaLp = new LinearLayout.LayoutParams(-1, -2);
        metaLp.setMargins(0, AppTheme.dp(context, 12), 0, 0);
        String rt = record.runtimeLine();
        if (!rt.isEmpty()) {
            metaRow.addView(AppTheme.pill(context, rt, AppTheme.SURFACE, AppTheme.MUTED));
        }
        String shortId = record.id().length() >= 8 ? record.id().substring(0, 8) : record.id();
        if (!shortId.isEmpty()) {
            TextView idView = AppTheme.mono(context, "Run " + shortId, 11, AppTheme.MUTED, false);
            LinearLayout.LayoutParams idLp = new LinearLayout.LayoutParams(-2, -2);
            idLp.setMargins(rt.isEmpty() ? 0 : AppTheme.dp(context, 8), 0, 0, 0);
            metaRow.addView(idView, idLp);
        }
        if (metaRow.getChildCount() > 0) {
            hero.addView(metaRow, metaLp);
        }
        container.addView(hero, heroLp);

        // Box 2: Evaluation Latency & Memory
        LinearLayout perf = new LinearLayout(context);
        perf.setOrientation(LinearLayout.VERTICAL);
        perf.setBackground(AppTheme.bordered(context, AppTheme.SURFACE, AppTheme.BORDER, 1, 14));
        perf.setPadding(AppTheme.dp(context, 14), AppTheme.dp(context, 12),
                AppTheme.dp(context, 14), AppTheme.dp(context, 14));
        LinearLayout.LayoutParams perfLp = new LinearLayout.LayoutParams(-1, -2);
        perfLp.setMargins(0, AppTheme.dp(context, 10), 0, 0);

        perf.addView(AppTheme.mono(context, "PERFORMANCE & MEMORY", 11, AppTheme.MUTED, true));
        JSONObject latency = eval == null ? null : eval.optJSONObject("latency");
        if (ok && latency != null) {
            LinearLayout latGrid = new LinearLayout(context);
            latGrid.setOrientation(LinearLayout.HORIZONTAL);
            LinearLayout.LayoutParams latLp = new LinearLayout.LayoutParams(-1, -2);
            latLp.setMargins(0, AppTheme.dp(context, 8), 0, 0);

            addMiniTile(context, latGrid, "MEDIAN",
                    formatCompactMs(latency.optDouble("median_ms")), AppTheme.INK, false, true);
            addMiniTile(context, latGrid, "P95",
                    formatCompactMs(latency.optDouble("p95_ms")), AppTheme.INK, true, true);
            addMiniTile(context, latGrid, "TOTAL",
                    formatCompactMs(latency.optDouble("total_ms")), AppTheme.INK, true, true);
            addMiniTile(context, latGrid, "RATE",
                    String.format(Locale.ROOT, "%.0f/s", latency.optDouble("throughput_rps")),
                    AppTheme.activeAccentText, true, true);
            perf.addView(latGrid, latLp);
        }
        addMemoryGrid(context, perf, record.json.optJSONObject("memory"));
        container.addView(perf, perfLp);
    }

    private static void renderEvaluationDetailsBox(
            Context context,
            LinearLayout container,
            RunStore.Record record,
            boolean expandedByDefault) {
        JSONObject eval = record.json.optJSONObject("evaluation");
        if (eval == null) return;
        java.util.List<String> lines = new java.util.ArrayList<>();
        JSONObject metrics = eval.optJSONObject("metrics");
        JSONArray views = record.json.optJSONArray("result_views");
        if (metrics != null) {
            String primary = eval.optString("primary_output");
            java.util.List<String> keys = new java.util.ArrayList<>();
            if (!primary.isEmpty() && metrics.has(primary)) keys.add(primary);
            for (java.util.Iterator<String> it = metrics.keys(); it.hasNext();) {
                String k = it.next();
                if (!keys.contains(k)) keys.add(k);
            }
            for (String key : keys) {
                JSONObject metric = metrics.optJSONObject(key);
                if (metric == null) continue;
                JSONArray worst = metric.optJSONArray("worst");
                if (worst == null || worst.length() == 0) continue;
                String prefix = keys.size() > 1 ? outputDisplayLabel(views, key) + " \u00b7 " : "";
                String task = metric.optString("task");
                for (int i = 0; i < worst.length(); i++) {
                    JSONObject item = worst.optJSONObject(i);
                    if (item == null) continue;
                    int rowNum = item.optInt("row");
                    if ("regression".equals(task)) {
                        double err = item.optDouble("error");
                        String sign = err >= 0 ? "+" : "";
                        lines.add(prefix + "Row #" + rowNum + "   exp " + formatEvalNum(item.optDouble("expected"))
                                + " \u00b7 pred " + formatEvalNum(item.optDouble("predicted"))
                                + " (" + sign + formatEvalNum(err) + ")");
                    } else {
                        String conf = item.has("confidence")
                                ? String.format(Locale.ROOT, " (%.0f%%)", item.optDouble("confidence") * 100.0)
                                : "";
                        lines.add(prefix + "Row #" + rowNum + "   exp " + item.optString("expected")
                                + " \u2192 pred " + item.optString("predicted") + conf);
                    }
                }
            }
        }
        JSONArray errors = eval.optJSONArray("errors");
        if (errors != null) {
            for (int i = 0; i < errors.length(); i++) {
                JSONObject errObj = errors.optJSONObject(i);
                if (errObj != null) {
                    lines.add("Error row #" + errObj.optInt("row") + ": " + errObj.optString("message"));
                }
            }
        }
        if (lines.isEmpty()) return;

        LinearLayout box = new LinearLayout(context);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setBackground(AppTheme.bordered(context, AppTheme.SURFACE, AppTheme.BORDER, 1, 14));
        box.setPadding(AppTheme.dp(context, 14), AppTheme.dp(context, 12),
                AppTheme.dp(context, 14), AppTheme.dp(context, 12));
        LinearLayout.LayoutParams boxLp = new LinearLayout.LayoutParams(-1, -2);
        boxLp.setMargins(0, AppTheme.dp(context, 12), 0, 0);

        LinearLayout header = new LinearLayout(context);
        header.setOrientation(LinearLayout.HORIZONTAL);
        header.setGravity(Gravity.CENTER_VERTICAL);
        header.setMinimumHeight(AppTheme.dp(context, 48));

        TextView title = AppTheme.text(context, "Worst predictions (" + lines.size() + ")", 14, AppTheme.INK, true);
        title.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1f));
        header.addView(title);

        TextView chevron = AppTheme.mono(context, expandedByDefault ? "\u25be" : "\u25b8",
                14, AppTheme.MUTED, true);
        header.addView(chevron);
        box.addView(header);

        LinearLayout body = new LinearLayout(context);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setVisibility(expandedByDefault ? View.VISIBLE : View.GONE);
        body.addView(AppTheme.divider(context, 8, 6));
        for (String line : lines) {
            TextView tv = AppTheme.mono(context, line, 11, AppTheme.MUTED, false);
            tv.setPadding(0, AppTheme.dp(context, 3), 0, AppTheme.dp(context, 3));
            body.addView(tv);
        }
        box.addView(body);
        header.setOnClickListener(v -> {
            boolean open = body.getVisibility() != View.VISIBLE;
            body.setVisibility(open ? View.VISIBLE : View.GONE);
            chevron.setText(open ? "\u25be" : "\u25b8");
        });
        container.addView(box, boxLp);
    }

    private static String outputDisplayLabel(JSONArray views, String outputName) {
        if (views != null) {
            for (int i = 0; i < views.length(); i++) {
                JSONObject v = views.optJSONObject(i);
                if (v != null && outputName.equals(v.optString("name"))) {
                    String lbl = v.optString("label");
                    if (!lbl.isEmpty()) return lbl;
                }
            }
        }
        return outputName;
    }

    private static String formatEvalCompact(double value) {
        if (!Double.isFinite(value)) return "\u2014";
        double abs = Math.abs(value);
        if (abs >= 1_000_000_000.0) return String.format(Locale.ROOT, "%.2fB", value / 1_000_000_000.0);
        if (abs >= 1_000_000.0) return String.format(Locale.ROOT, "%.2fM", value / 1_000_000.0);
        if (abs >= 10_000.0) return String.format(Locale.ROOT, "%.1fk", value / 1_000.0);
        return formatEvalNum(value);
    }

    private static String formatCompactMs(double ms) {
        if (!Double.isFinite(ms)) return "\u2014";
        if (ms >= 10_000.0) return String.format(Locale.ROOT, "%.1f s", ms / 1000.0);
        if (ms >= 1_000.0) return String.format(Locale.ROOT, "%.2f s", ms / 1000.0);
        if (ms >= 100.0) return String.format(Locale.ROOT, "%.0f ms", ms);
        return RunTimingBreakdown.formatMs(ms);
    }

    private static String formatEvalNum(double value) {
        if (!Double.isFinite(value)) return "\u2014";
        double abs = Math.abs(value);
        if (abs >= 1000.0) return String.format(Locale.ROOT, "%.1f", value);
        if (abs >= 10.0) return String.format(Locale.ROOT, "%.2f", value);
        if (abs >= 0.01 || abs == 0.0) return String.format(Locale.ROOT, "%.3f", value);
        return String.format(Locale.ROOT, "%.2e", value);
    }

    private static void addMetricRow(
            Context context,
            LinearLayout parent,
            String label,
            String value,
            int valueColor,
            boolean bold) {
        LinearLayout row = new LinearLayout(context);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setPadding(0, AppTheme.dp(context, 2), 0, AppTheme.dp(context, 2));

        TextView left = AppTheme.text(context, label, 13, bold ? AppTheme.INK : AppTheme.MUTED, bold);
        left.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1f));
        row.addView(left);

        TextView right = AppTheme.mono(context, value, 13, valueColor, true);
        row.addView(right);
        parent.addView(row);
    }

    private static void addMiniTile(
            Context context,
            LinearLayout row,
            String label,
            String value,
            int valueColor,
            boolean leftMargin,
            boolean compact) {
        LinearLayout tile = new LinearLayout(context);
        tile.setOrientation(LinearLayout.VERTICAL);
        tile.setBackground(AppTheme.bordered(context, AppTheme.CARD, AppTheme.BORDER, 1, 10));
        int hPad = AppTheme.dp(context, compact ? 6 : 8);
        tile.setPadding(hPad, AppTheme.dp(context, 7), hPad, AppTheme.dp(context, 7));

        TextView lbl = AppTheme.mono(context, label, compact ? 9 : 10, AppTheme.MUTED, true);
        lbl.setSingleLine(true);
        tile.addView(lbl);

        TextView val = AppTheme.mono(context, value, compact ? 11 : 13, valueColor, true);
        val.setSingleLine(true);
        val.setPadding(0, AppTheme.dp(context, 2), 0, 0);
        tile.addView(val);

        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, -2, 1f);
        if (leftMargin) {
            lp.setMargins(AppTheme.dp(context, compact ? 4 : 6), 0, 0, 0);
        }
        row.addView(tile, lp);
    }
}
