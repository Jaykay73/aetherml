package dev.aether.mobile;

import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.database.sqlite.SQLiteDatabase;
import android.database.sqlite.SQLiteOpenHelper;
import android.os.Build;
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

        Trace(Consumer<String> progress) {
            this.progress = progress;
        }

        void begin(boolean modelLoaded) {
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
            JSONObject identity = new JSONObject().put("id", project.id).put("name", project.name)
                    .put("version", project.version).put("content_sha256", project.contentFingerprint());
            JSONObject device = new JSONObject().put("manufacturer", Build.MANUFACTURER).put("model", Build.MODEL)
                    .put("android_version", Build.VERSION.RELEASE).put("android_api", Build.VERSION.SDK_INT)
                    .put("abi", Build.SUPPORTED_ABIS[0]).put("app_version", BuildConfig.VERSION_NAME);
            JSONObject failure = error == null ? null : new JSONObject().put("message", error)
                    .put("code", failedStep != null ? "step.failed" : timing.totalMs == null ? "input.invalid" : "pipeline.failed")
                    .put("step_id", failedStep).put("stage", stage);
            JSONObject runtime = new JSONObject(project.runtime.toString())
                    .put("id", project.adapter.id).put("version", project.runtimeVersion());
            JSONObject report = new JSONObject().put("schema_version", 2).put("run_id", UUID.randomUUID().toString())
                    .put("timing_schema_version", RunTiming.VERSION).put("timing_state", timing.state)
                    .put("total_pipeline_ms", timing.totalMs == null ? JSONObject.NULL : timing.totalMs)
                    .put("attempt_elapsed_ms", timing.attemptMs)
                    .put("model_state", timing.modelState).put("step_timings", spans(timing.steps))
                    .put("model_loads", spans(timing.modelLoads))
                    .put("project", identity).put("started_at_epoch_ms", wallTime)
                    .put("elapsed_ms", timing.totalMs == null ? timing.attemptMs : timing.totalMs)
                    .put("status", error == null ? "success" : "failed").put("outputs", outputs)
                    .put("error", error).put("failure", failure).put("log", events).put("device", device).put("runtime", runtime)
                    .put("result_views", project.outputs);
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

        String title() {
            JSONObject output = json.optJSONObject("outputs");
            if (output == null) {
                return "Failed run";
            }
            JSONArray controls = json.optJSONArray("result_views");
            JSONObject first = controls == null ? null : controls.optJSONObject(0);
            return first == null ? output.optString("prediction", "Prediction")
                    : (output.optString(first.optString("name")) + " " + first.optString("unit")).trim();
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
            JSONArray views = json.optJSONArray("result_views");
            if (views != null) {
                return (prepared == null ? RunPresentation.outputs(views, output) : prepared) + "\n\n" + time;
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

        String logs() {
            JSONArray events = json.optJSONArray("log");
            StringBuilder display = new StringBuilder();
            JSONArray steps = json.optJSONArray("step_timings");
            if (steps != null && steps.length() > 0) {
                display.append("Step timings\n");
                appendSpans(display, steps);
                JSONArray loads = json.optJSONArray("model_loads");
                display.append("\nModel state   ").append(json.optString("model_state")).append('\n');
                appendSpans(display, loads);
                display.append("\nTotal includes time between steps and runtime overhead. Model load spans can overlap steps.\n\nEvents\n");
            }
            if (events == null) {
                return display.toString();
            }
            for (int i = 0; i < events.length(); i++) {
                JSONObject event = events.optJSONObject(i);
                if (event == null) continue;
                display.append(String.format(Locale.ROOT, "%s   %.0f ms\n",
                        event.optString("message"), event.optDouble("elapsed_ms")));
            }
            return display.toString();
        }

        private static void appendSpans(StringBuilder display, JSONArray spans) {
            if (spans == null) {
                return;
            }
            for (int i = 0; i < spans.length(); i++) {
                JSONObject span = spans.optJSONObject(i);
                if (span == null) continue;
                display.append(String.format(Locale.ROOT, "%s   %.1f ms%s\n", span.optString("display_name"),
                        span.optDouble("duration_ms"), "failed".equals(span.optString("status")) ? " (failed)" : ""));
            }
        }
    }
}
