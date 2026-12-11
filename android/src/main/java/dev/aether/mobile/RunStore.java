package dev.aether.mobile;

import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.database.sqlite.SQLiteDatabase;
import android.database.sqlite.SQLiteOpenHelper;
import android.os.SystemClock;
import java.io.IOException;
import java.text.DateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.UUID;
import java.util.function.Consumer;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

final class RunStore extends SQLiteOpenHelper {
    private static final String TABLE = "runs";
    private static final int HISTORY_LIMIT = 500;

    RunStore(Context context) {
        super(context.getApplicationContext(), "aether-runs.db", null, 2);
    }

    @Override
    public void onCreate(SQLiteDatabase db) {
        db.execSQL("CREATE TABLE runs (id TEXT PRIMARY KEY, started INTEGER NOT NULL, record TEXT NOT NULL, caption TEXT)");
        db.execSQL("CREATE INDEX runs_by_time ON runs (started DESC)");
    }

    @Override
    public void onUpgrade(SQLiteDatabase db, int oldVersion, int newVersion) {
        if (oldVersion != 1 || newVersion != 2) throw new IllegalStateException("Unknown run-history database version.");
        db.execSQL("ALTER TABLE runs ADD COLUMN caption TEXT");
        // Backfill once, in small batches on the database worker, without rewriting stored exports.
        while (true) {
            List<String[]> batch = new ArrayList<>();
            try (Cursor rows = db.rawQuery("SELECT id,record FROM runs WHERE caption IS NULL LIMIT 25", null)) {
                while (rows.moveToNext()) {
                    String caption;
                    try {
                        caption = new Record(new JSONObject(rows.getString(1))).caption();
                    } catch (JSONException | RuntimeException malformed) {
                        caption = "Saved run";
                    }
                    batch.add(new String[] {caption, rows.getString(0)});
                }
            }
            if (batch.isEmpty()) break;
            for (String[] args : batch) db.execSQL("UPDATE runs SET caption=? WHERE id=?", args);
        }
    }

    void save(Record record) {
        ContentValues values = new ContentValues();
        values.put("id", record.id());
        values.put("started", record.json.optLong("started_at_epoch_ms"));
        values.put("record", record.json.toString());
        values.put("caption", record.caption());
        SQLiteDatabase db = getWritableDatabase();
        db.beginTransaction();
        try {
            db.insertOrThrow(TABLE, null, values);
            db.execSQL("DELETE FROM runs WHERE rowid IN (SELECT rowid FROM runs ORDER BY rowid DESC LIMIT -1 OFFSET "
                    + HISTORY_LIMIT + ")");
            db.setTransactionSuccessful();
        } finally {
            db.endTransaction();
        }
    }

    static final int PAGE_SIZE = 25;

    static final class Summary {
        final String id, caption;
        final long started;
        Summary(String id, String caption, long started) {
            this.id = id;
            this.caption = caption;
            this.started = started;
        }
    }

    List<Summary> recent(int offset) {
        List<Summary> records = new ArrayList<>();
        try (Cursor cursor = getReadableDatabase().query(TABLE, new String[] {"id", "caption", "started"}, null, null, null,
                null, "started DESC, rowid DESC", (PAGE_SIZE + 1) + " OFFSET " + offset)) {
            while (cursor.moveToNext()) {
                records.add(new Summary(cursor.getString(0), cursor.getString(1), cursor.getLong(2)));
            }
        }
        return records;
    }

    Record find(String id) throws JSONException {
        try (Cursor cursor = getReadableDatabase().query(TABLE, new String[] {"record"}, "id = ?",
                new String[] {id}, null, null, null)) {
            return cursor.moveToFirst() ? new Record(new JSONObject(cursor.getString(0))) : null;
        }
    }

    void delete(String id) {
        getWritableDatabase().delete(TABLE, "id = ?", new String[] {id});
    }

    static final class Trace implements PipelineRunner.Progress {
        private final RunTiming timing = new RunTiming(SystemClock::elapsedRealtimeNanos);
        private final long wallTime = System.currentTimeMillis();
        private final JSONArray events = new JSONArray();
        private final Consumer<String> progress;
        private String stage = "Starting run";
        private String failedStep;
        private DeviceSpecs.MemorySample beforeMemory;

        Trace(Consumer<String> progress) {
            this.progress = progress;
        }

        void begin(boolean modelLoaded) {
            beforeMemory = DeviceSpecs.sampleMemory();
            timing.begin(modelLoaded);
        }

        @Override
        public void accept(String label) {
            stage = label;
            append(label, timing.attemptElapsed());
            progress.accept(label);
        }

        @Override
        public void startStep(String id, String label, String operation) {
            timing.startStep(id, label, operation);
            append(label + " started", timing.attemptElapsed());
        }

        @Override
        public void finishStep() {
            timing.finishStep();
        }

        @Override
        public void load(String label, PipelineRunner.Action action) throws Exception {
            accept(label);
            RunTiming.Span span = timing.startModelLoad(label);
            boolean loaded = false;
            try {
                action.run();
                loaded = true;
            } finally {
                timing.finishModelLoad(span, loaded);
            }
        }

        void stop(String error) {
            failedStep = timing.failedStep();
            timing.finish(error);
            append(error == null ? "Prediction complete" : "Run stopped at " + stage, timing.attemptMs);
        }

        private void append(String label, double millis) {
            if (events.length() < 128) {
                try {
                    events.put(new JSONObject().put("message", label).put("elapsed_ms", millis));
                } catch (JSONException impossible) {
                    throw new IllegalStateException(impossible);
                }
            }
        }

        String stage() {
            return stage;
        }

        Record finish(Context context, Project project, JSONObject outputs, String error) throws JSONException, IOException {
            return finish(context, project, outputs, error, null, null);
        }

        Record finish(Context context, Project project, JSONObject outputs, String error,
                PipelineRunner runner, BenchmarkStats benchmark) throws JSONException, IOException {
            return finishInternal(context, project, outputs, error, runner, benchmark, null);
        }

        Record finishEvaluation(Context context, Project project, JSONObject evaluation, String error,
                PipelineRunner runner) throws JSONException, IOException {
            return finishInternal(context, project, null, error, runner, null, evaluation);
        }

        private Record finishInternal(Context context, Project project, JSONObject outputs, String error,
                PipelineRunner runner, BenchmarkStats benchmark, JSONObject evaluation) throws JSONException, IOException {
            JSONObject identity = new JSONObject().put("id", project.id).put("name", project.name)
                    .put("version", project.version).put("content_sha256", project.contentFingerprint());
            JSONObject device = DeviceSpecs.collect(context);
            DeviceSpecs.MemorySample afterMemory = DeviceSpecs.sampleMemory();
            JSONObject memory = DeviceSpecs.memoryJson(beforeMemory, afterMemory);
            JSONObject failure = error == null ? null : new JSONObject().put("message", error)
                    .put("code", failedStep != null ? "step.failed" : timing.totalMs == null ? "input.invalid" : "pipeline.failed")
                    .put("step_id", failedStep).put("stage", stage);
            JSONObject runtime = new JSONObject(project.runtime.toString())
                    .put("id", project.adapter.id).put("version", project.runtimeVersion());
            if (runner != null) {
                runtime.put("threads", runner.configuredThreads());
                runtime.put("accelerator_requested", runner.acceleratorRequested());
                runtime.put("accelerator_used", runner.acceleratorUsed());
            }
            JSONObject report = new JSONObject().put("schema_version", 2).put("run_id", UUID.randomUUID().toString())
                    .put("timing_schema_version", RunTiming.VERSION).put("timing_state", timing.state)
                    .put("total_pipeline_ms", timing.totalMs == null ? JSONObject.NULL : timing.totalMs)
                    .put("attempt_elapsed_ms", timing.attemptMs)
                    .put("model_state", timing.modelState).put("step_timings", spans(timing.steps))
                    .put("model_loads", spans(timing.modelLoads))
                    .put("project", identity).put("started_at_epoch_ms", wallTime)
                    .put("elapsed_ms", timing.totalMs == null ? timing.attemptMs : timing.totalMs)
                    .put("status", error == null ? "success" : "failed")
                    .put("outputs", outputs == null ? JSONObject.NULL : outputs)
                    .put("error", error).put("failure", failure).put("log", events).put("device", device)
                    .put("memory", memory).put("runtime", runtime)
                    .put("result_views", project.outputs);
            if (evaluation != null) {
                report.put("evaluation", evaluation);
            }
            if (benchmark != null) {
                report.put("benchmark", new JSONObject()
                        .put("warm_runs", benchmark.warmRuns)
                        .put("first_run_was_warm", "warm".equals(timing.modelState))
                        .put("cold_ms", benchmark.coldMs)
                        .put("min_ms", benchmark.minMs)
                        .put("median_ms", benchmark.medianMs)
                        .put("p95_ms", benchmark.p95Ms)
                        .put("max_ms", benchmark.maxMs)
                        .put("mean_ms", benchmark.meanMs)
                        .put("throughput_rps", benchmark.throughputRps));
            }
            return new Record(report);
        }

        private static JSONArray spans(List<RunTiming.Span> spans) throws JSONException {
            JSONArray result = new JSONArray();
            for (RunTiming.Span span : spans) {
                result.put(new JSONObject().put("step_id", span.id).put("display_name", span.name)
                        .put("operation", span.operation).put("start_ms", span.startMs).put("end_ms", span.endMs)
                        .put("duration_ms", span.endMs - span.startMs).put("status", span.status).put("error", span.error));
            }
            return result;
        }
    }

    static final class Record {
        final JSONObject json;

        Record(JSONObject json) {
            this.json = json;
        }

        String id() {
            return json.optString("run_id");
        }

        String caption() {
            return title() + " \u00b7 " + projectLine();
        }

        String projectLine() {
            JSONObject identity = json.optJSONObject("project");
            if (identity == null) return "Saved project";
            return identity.optString("name") + " · Version " + identity.optString("version");
        }

        String date() {
            return DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.MEDIUM)
                    .format(new Date(json.optLong("started_at_epoch_ms")));
        }

        String deviceLine() {
            return DeviceSpecs.formatFromJson(json.optJSONObject("device"));
        }

        String runtimeLine() {
            JSONObject rt = json.optJSONObject("runtime");
            if (rt == null) return "";
            String id = rt.optString("id");
            String acc = rt.optString("accelerator_used", rt.optString("accelerator_requested"));
            int threads = rt.optInt("threads", -1);
            StringBuilder sb = new StringBuilder();
            if (!id.isEmpty()) sb.append(id);
            if (!acc.isEmpty()) {
                if (sb.length() > 0) sb.append(" \u00b7 ");
                sb.append(acc.toUpperCase(Locale.ROOT));
            }
            if (threads > 0) {
                if (sb.length() > 0) sb.append(" \u00b7 ");
                sb.append(threads).append(threads == 1 ? " thread" : " threads");
            }
            return sb.toString();
        }

        String memoryLine() {
            return DeviceSpecs.formatMemoryFromJson(json.optJSONObject("memory"));
        }

        String title() {
            JSONObject eval = json.optJSONObject("evaluation");
            if (eval != null) {
                int rows = eval.optInt("rows_evaluated", 0);
                if (!"success".equals(json.optString("status")) || rows <= 0) {
                    return "Failed evaluation";
                }
                JSONObject metrics = eval.optJSONObject("metrics");
                JSONObject primary = metrics == null ? null : metrics.optJSONObject(eval.optString("primary_output"));
                if (primary != null) {
                    String task = primary.optString("task");
                    if ("regression".equals(task)) {
                        return "Eval \u00b7 MAE " + formatTitleNumber(primary.optDouble("mae")) + " \u00b7 " + rows + " rows";
                    }
                    if ("classification".equals(task)) {
                        return String.format(Locale.ROOT, "Eval \u00b7 %.1f%% acc \u00b7 %d rows",
                                primary.optDouble("accuracy") * 100.0, rows);
                    }
                }
                return "Eval \u00b7 " + rows + " rows";
            }
            JSONObject output = json.optJSONObject("outputs");
            if (output == null) {
                return "Failed run";
            }
            JSONArray controls = json.optJSONArray("result_views");
            JSONObject first = controls == null ? null : controls.optJSONObject(0);
            if (first == null) {
                return output.optString("prediction", "Prediction");
            }
            if ("boxes".equals(first.optString("view"))) {
                JSONArray boxes = output.optJSONArray(first.optString("name"));
                int count = boxes == null ? 0 : boxes.length();
                if (count == 0) return "0 detections";
                JSONObject top = boxes.optJSONObject(0);
                String topLbl = top == null ? "" : top.optString("label");
                return count == 1 && !topLbl.isEmpty() ? topLbl : count + " detections";
            }
            return (output.optString(first.optString("name")) + " " + first.optString("unit")).trim();
        }

        private static String formatTitleNumber(double value) {
            if (!Double.isFinite(value)) return "\u2014";
            double abs = Math.abs(value);
            if (abs >= 100.0) return String.format(Locale.ROOT, "%.1f", value);
            if (abs >= 1.0) return String.format(Locale.ROOT, "%.2f", value);
            return String.format(Locale.ROOT, "%.3f", value);
        }

        String summary() {
            return summary(null);
        }

        String summary(String prepared) {
            String time = timeLabel();
            JSONObject output = json.optJSONObject("outputs");
            if (output == null) {
                return json.optString("error") + "\n" + time;
            }
            StringBuilder suffix = new StringBuilder("\n\n").append(time);
            JSONObject bench = json.optJSONObject("benchmark");
            if (bench != null) {
                suffix.append(String.format(Locale.ROOT,
                        "\nBenchmark (%dx warm)   cold %.1f ms \u00b7 median %.1f ms \u00b7 p95 %.1f ms \u00b7 min %.1f ms \u00b7 max %.1f ms \u00b7 %.1f inf/s",
                        bench.optInt("warm_runs"), bench.optDouble("cold_ms"), bench.optDouble("median_ms"),
                        bench.optDouble("p95_ms"), bench.optDouble("min_ms"), bench.optDouble("max_ms"),
                        bench.optDouble("throughput_rps")));
            }
            String rt = runtimeLine();
            if (!rt.isEmpty()) suffix.append("\nRuntime   ").append(rt);
            String mem = memoryLine();
            if (!mem.isEmpty()) suffix.append("\nMemory   ").append(mem);
            JSONArray views = json.optJSONArray("result_views");
            if (views != null) {
                return (prepared == null ? RunPresentation.outputs(views, output) : prepared) + suffix;
            }
            JSONObject labels = json.optJSONObject("result_labels");
            if (labels == null) labels = new JSONObject();
            StringBuilder display = new StringBuilder(labels.optString("prediction", "Prediction"))
                    .append("   ").append(output.optString("prediction")).append("\n").append(time);
            JSONArray scores = output.optJSONArray("scores");
            JSONArray classes = output.optJSONArray("classes");
            if (scores != null && classes != null) {
                display.append("\n\n").append(labels.optString("scores", "Scores"));
                for (int i = 0; i < scores.length(); i++) {
                    display.append(String.format(Locale.ROOT, "\n%s   %.3f", classes.optString(i), scores.optDouble(i)));
                }
            }
            return display.toString();
        }

        private String timeLabel() {
            if (!json.has("timing_schema_version")) {
                return String.format(Locale.ROOT, "Recorded time   %.0f ms", json.optDouble("elapsed_ms"));
            }
            if (json.isNull("total_pipeline_ms")) {
                return "Pipeline did not start";
            }
            return String.format(Locale.ROOT, "%s   %.1f ms", "complete".equals(json.optString("timing_state"))
                    ? "Total pipeline time" : "Partial pipeline time", json.optDouble("total_pipeline_ms"));
        }

        RunTimingBreakdown breakdown() {
            boolean hasTotal = json.has("timing_schema_version")
                    ? !json.isNull("total_pipeline_ms")
                    : json.has("elapsed_ms");
            double totalMs = json.has("timing_schema_version")
                    ? (json.isNull("total_pipeline_ms") ? 0.0 : json.optDouble("total_pipeline_ms", 0.0))
                    : json.optDouble("elapsed_ms", 0.0);
            double attemptMs = json.has("attempt_elapsed_ms")
                    ? json.optDouble("attempt_elapsed_ms", totalMs)
                    : totalMs;
            String state = json.optString("model_state", "unknown");
            return RunTimingBreakdown.compute(
                    hasTotal,
                    totalMs,
                    attemptMs,
                    state,
                    toSpanData(json.optJSONArray("step_timings")),
                    toSpanData(json.optJSONArray("model_loads")),
                    toEventData(json.optJSONArray("log")));
        }

        private static List<RunTimingBreakdown.SpanData> toSpanData(JSONArray spans) {
            List<RunTimingBreakdown.SpanData> list = new ArrayList<>();
            if (spans == null) return list;
            for (int i = 0; i < spans.length(); i++) {
                JSONObject span = spans.optJSONObject(i);
                if (span == null) continue;
                double start = span.optDouble("start_ms", 0.0);
                double end = span.has("end_ms")
                        ? span.optDouble("end_ms", start + span.optDouble("duration_ms", 0.0))
                        : start + span.optDouble("duration_ms", 0.0);
                list.add(new RunTimingBreakdown.SpanData(
                        span.optString("step_id"),
                        span.optString("display_name"),
                        start,
                        end,
                        "failed".equals(span.optString("status"))));
            }
            return list;
        }

        private static List<RunTimingBreakdown.EventData> toEventData(JSONArray events) {
            List<RunTimingBreakdown.EventData> list = new ArrayList<>();
            if (events == null) return list;
            for (int i = 0; i < events.length(); i++) {
                JSONObject ev = events.optJSONObject(i);
                if (ev == null) continue;
                list.add(new RunTimingBreakdown.EventData(
                        ev.optString("message"),
                        ev.optDouble("elapsed_ms", 0.0)));
            }
            return list;
        }

        String logs() {
            RunTimingBreakdown bd = breakdown();
            StringBuilder display = new StringBuilder();
            if (!bd.steps.isEmpty()) {
                display.append("Breakdown (").append(bd.modelState).append(")\n");
                if (bd.modelLoadMs > 0.05) {
                    display.append("Model load (cold)   ").append(RunTimingBreakdown.formatMs(bd.modelLoadMs)).append('\n');
                }
                for (RunTimingBreakdown.StepRow step : bd.steps) {
                    display.append(step.label).append("   ").append(RunTimingBreakdown.formatMs(step.pureMs));
                    if (step.failed) display.append(" (failed)");
                    display.append('\n');
                }
                if (bd.overheadMs >= 0.05) {
                    display.append("Overhead   ").append(RunTimingBreakdown.formatMs(bd.overheadMs)).append('\n');
                }
                if (bd.validationMs >= 0.05) {
                    display.append("Input validation   ").append(RunTimingBreakdown.formatMs(bd.validationMs)).append('\n');
                }
                display.append("End-to-end (from tap)   ").append(RunTimingBreakdown.formatMs(bd.endToEndMs)).append("\n\n");
            }
            display.append("Events\n");
            for (RunTimingBreakdown.TimelineRow row : bd.timeline) {
                display.append(RunTimingBreakdown.formatOffsetMs(row.offsetMs))
                        .append(" (").append(RunTimingBreakdown.formatDeltaMs(row.deltaMs)).append(")   ")
                        .append(row.message).append('\n');
            }
            return display.toString();
        }
    }
}
