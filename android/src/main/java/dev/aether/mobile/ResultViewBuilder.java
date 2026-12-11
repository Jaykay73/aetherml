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
        container.removeAllViews();
        addHeroBox(context, container, record);
        addPerformanceBox(context, container, record);
    }

    static void renderTimelineBox(
            Context context,
            LinearLayout container,
            RunStore.Record record,
            boolean expandedByDefault) {
        container.removeAllViews();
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
        header.setMinimumHeight(AppTheme.dp(context, 32));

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

        box.addView(body);
        header.setOnClickListener(v -> {
            boolean open = body.getVisibility() != View.VISIBLE;
            body.setVisibility(open ? View.VISIBLE : View.GONE);
            chevron.setText(open ? "\u25be" : "\u25b8");
        });
        container.addView(box, boxLp);
    }

    private static void addHeroBox(Context context, LinearLayout container, RunStore.Record record) {
        JSONObject output = record.json.optJSONObject("outputs");
        boolean ok = output != null && "success".equals(record.json.optString("status"));
        String modelState = record.json.optString("model_state", "unknown");

        LinearLayout hero = new LinearLayout(context);
        hero.setOrientation(LinearLayout.VERTICAL);
        int borderColor = !ok ? AppTheme.DANGER : ("cold".equals(modelState) ? AppTheme.NAVY : AppTheme.COBALT);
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
        String headerTitle = ok
                ? (example.isEmpty() ? "PREDICTION RESULT" : ("EXAMPLE \u00b7 " + example.toUpperCase(Locale.ROOT)))
                : "RUN STOPPED";
        TextView label = AppTheme.mono(context, headerTitle, 11, AppTheme.MUTED, true);
        label.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1f));
        label.setSingleLine(true);
        label.setEllipsize(TextUtils.TruncateAt.END);
        badgeRow.addView(label);

        if (!ok) {
            badgeRow.addView(AppTheme.pill(context, "FAILED", AppTheme.DANGER, 0xFFFFFFFF));
        } else if ("cold".equals(modelState)) {
            badgeRow.addView(AppTheme.pill(context, "COLD RUN", AppTheme.VERMILION_SOFT, AppTheme.VERMILION));
        } else if ("warm".equals(modelState)) {
            badgeRow.addView(AppTheme.pill(context, "WARM RUN", AppTheme.COBALT_SOFT, AppTheme.COBALT));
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
            if ("scores".equals(viewType) && arr != null) {
                addScoreBars(context, hero, label, arr, classes);
            } else if ("boxes".equals(viewType) && arr != null) {
                addBoxDetections(context, hero, label, arr);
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
                    12, best ? AppTheme.COBALT : AppTheme.MUTED, best);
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
                fill.setBackground(AppTheme.rounded(context, best ? AppTheme.COBALT : 0xFF9EB0C7, 4));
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
                    firstWarm ? AppTheme.COBALT : AppTheme.VERMILION, false, true);
            addMiniTile(context, kpiGrid, "MEDIAN",
                    RunTimingBreakdown.formatMs(bench.optDouble("median_ms")), AppTheme.INK, true, true);
            addMiniTile(context, kpiGrid, "P95",
                    RunTimingBreakdown.formatMs(bench.optDouble("p95_ms")), AppTheme.INK, true, true);
            addMiniTile(context, kpiGrid, "RATE",
                    String.format(Locale.ROOT, "%.0f/s", bench.optDouble("throughput_rps")), AppTheme.COBALT, true, true);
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
                    v.setBackgroundColor(AppTheme.COBALT);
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
                        RunTimingBreakdown.formatMs(bd.modelLoadMs), AppTheme.VERMILION, false);
            } else if ("warm".equals(bd.modelState)) {
                addMetricRow(context, perf, "Model load (cached warm)", "0.0 ms", AppTheme.MUTED, false);
            }

            for (RunTimingBreakdown.StepRow step : bd.steps) {
                String lbl = step.failed ? step.label + " (failed)" : step.label;
                addMetricRow(context, perf, lbl, RunTimingBreakdown.formatMs(step.pureMs),
                        step.failed ? AppTheme.DANGER : AppTheme.COBALT, false);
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
        JSONObject mem = record.json.optJSONObject("memory");
        if (mem != null && (mem.has("rss_after_mb") || mem.has("rss_peak_mb"))) {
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
            addMiniTile(context, memGrid, "DELTA", delta, d > 0 ? AppTheme.VERMILION : AppTheme.MUTED, true, false);
            perf.addView(memGrid, memLp);
        }

        container.addView(perf, perfLp);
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
