package dev.aether.mobile;

import android.app.AlertDialog;
import android.content.ActivityNotFoundException;
import android.content.Context;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.os.SystemClock;
import android.provider.OpenableColumns;
import android.text.TextUtils;
import android.view.View;
import android.widget.LinearLayout;
import android.widget.RadioButton;
import android.widget.RadioGroup;
import android.widget.ScrollView;
import android.widget.TextView;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/** Batch CSV and media-ZIP test-set evaluation controller with target picking and cancellation. */
final class EvaluationController {
    private static final long MAX_EVAL_ZIP_BYTES = 64L * 1024L * 1024L;
    private static final int MAX_EVAL_ZIP_ENTRIES = 5_000;

    private volatile AtomicBoolean activeCancel;

    boolean isRunning() {
        return activeCancel != null;
    }

    void cancelActive(MainActivity activity) {
        AtomicBoolean flag = activeCancel;
        if (flag != null) {
            flag.set(true);
            activity.setStatusText("Canceling evaluation...");
        }
    }

    void start(MainActivity activity, Project project) {
        if (activity.isBusy() || activity.isSessionRunning() || project == null) {
            return;
        }
        if (project.hasBundledEvalSet()) {
            String assetName = new File(project.evalSetAsset).getName();
            String pickerOption = project.hasMediaInput() ? "Choose ZIP test set..." : "Choose CSV file...";
            String[] choices = new String[] {"Run bundled test set (" + assetName + ")", pickerOption};
            activity.showTrackedDialog(new AlertDialog.Builder(activity).setTitle("Evaluate test set")
                    .setItems(choices, (dialog, which) -> {
                        if (which == 0) {
                            runEvaluation(activity, project.assetFile(project.evalSetAsset), null, "Bundled " + assetName);
                        } else {
                            openDocumentPicker(activity, project);
                        }
                    }).create());
        } else {
            openDocumentPicker(activity, project);
        }
    }

    private static void openDocumentPicker(MainActivity activity, Project project) {
        try {
            activity.markPickerProject(project.folder.getName());
            Intent picker = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            picker.addCategory(Intent.CATEGORY_OPENABLE);
            picker.setType("*/*");
            if (project.hasMediaInput()) {
                picker.putExtra(Intent.EXTRA_MIME_TYPES, new String[] {
                        "application/zip", "application/x-zip-compressed", "application/octet-stream"
                });
            } else {
                picker.putExtra(Intent.EXTRA_MIME_TYPES, new String[] {
                        "text/csv", "text/comma-separated-values", "application/csv",
                        "text/plain", "application/vnd.ms-excel"
                });
            }
            activity.startActivityForResult(picker, MainActivity.EVAL_CSV);
        } catch (ActivityNotFoundException error) {
            activity.markPickerProject(null);
            activity.setStatusText("No file picker is available on this phone.");
        }
    }

    static String resolveDisplayName(Context context, Uri uri, String fallback) {
        try (Cursor cursor = context.getContentResolver().query(
                uri, new String[] {OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (cursor != null && cursor.moveToFirst()) {
                String name = cursor.getString(0);
                if (name != null && !name.trim().isEmpty()) {
                    return name.trim();
                }
            }
        } catch (Exception ignored) {
            // Fall back to default filename below.
        }
        return fallback;
    }

    private static String sampleCsvValue(CsvTable table, String column) {
        int limit = Math.min(10, table.rows.size());
        for (int i = 0; i < limit; i++) {
            String cell = table.rows.get(i).cell(column).trim();
            if (!cell.isEmpty()) {
                return cell.length() > 24 ? cell.substring(0, 21) + "..." : cell;
            }
        }
        return null;
    }

    void runEvaluation(MainActivity activity, File bundledFile, Uri pickedUri, String sourceLabel) {
        Project selected = activity.currentProject();
        if (activity.isBusy() || activity.isSessionRunning() || selected == null) {
            return;
        }
        MainActivity.TestSession attempt = activity.prepareSessionForEvaluation();
        AtomicBoolean cancelFlag = new AtomicBoolean(false);
        activeCancel = cancelFlag;
        activity.setEvaluationUiRunning(true, () -> cancelActive(activity));

        activity.executor().submit(() -> {
            File tempMediaRoot = null;
            boolean handedOff = false;
            try {
                CsvTable table;
                File mediaRoot = null;
                if (bundledFile != null) {
                    try (InputStream in = new FileInputStream(bundledFile)) {
                        table = CsvTable.parse(in, CsvTable.DEFAULT_MAX_BYTES, CsvTable.DEFAULT_MAX_ROWS);
                    }
                } else if (selected.hasMediaInput()) {
                    tempMediaRoot = extractEvalZip(activity, pickedUri, cancelFlag);
                    File manifestCsv = findManifestCsv(tempMediaRoot);
                    try (InputStream in = new FileInputStream(manifestCsv)) {
                        table = CsvTable.parse(in, CsvTable.DEFAULT_MAX_BYTES, CsvTable.DEFAULT_MAX_ROWS);
                    }
                    mediaRoot = tempMediaRoot;
                } else {
                    try (InputStream in = activity.getContentResolver().openInputStream(pickedUri)) {
                        table = CsvTable.parse(in, CsvTable.DEFAULT_MAX_BYTES, CsvTable.DEFAULT_MAX_ROWS);
                    }
                }

                if (cancelFlag.get()) {
                    finishCanceled(activity, attempt, 0, table.rows.size(), cancelFlag);
                    return;
                }

                Map<String, String> inputColMap = new LinkedHashMap<>();
                for (int i = 0; i < selected.tabularInputs.length(); i++) {
                    JSONObject field = selected.tabularInputs.getJSONObject(i);
                    String name = field.getString("name");
                    String resolved = table.resolveHeader(name);
                    if (resolved != null) {
                        inputColMap.put(name, resolved);
                    } else if (field.optBoolean("required", true) && !field.has("default")) {
                        throw new IOException("Evaluation CSV is missing required column '" + name
                                + "'. Found columns: " + TextUtils.join(", ", table.headers) + ".");
                    }
                }

                if (selected.hasImageInput()) {
                    String imgCol = table.resolveHeader(selected.imageName);
                    if (imgCol == null) {
                        throw new IOException("Evaluation manifest is missing image column '" + selected.imageName
                                + "'. Found columns: " + TextUtils.join(", ", table.headers) + ".");
                    }
                    inputColMap.put(selected.imageName, imgCol);
                }
                if (selected.hasAudioInput()) {
                    String audCol = table.resolveHeader(selected.audioName);
                    if (audCol == null) {
                        throw new IOException("Evaluation manifest is missing audio column '" + selected.audioName
                                + "'. Found columns: " + TextUtils.join(", ", table.headers) + ".");
                    }
                    inputColMap.put(selected.audioName, audCol);
                }

                List<JSONObject> evaluableOutputs = new ArrayList<>();
                List<JSONObject> matchedOutputs = new ArrayList<>();
                Map<String, String> outputColMap = new LinkedHashMap<>();
                for (int i = 0; i < selected.outputs.length(); i++) {
                    JSONObject out = selected.outputs.getJSONObject(i);
                    String name = out.getString("name");
                    String view = out.optString("view");
                    if ("score".equals(view) || "label".equals(view)) {
                        evaluableOutputs.add(out);
                        String resolved = table.resolveHeader(name);
                        if (resolved != null) {
                            matchedOutputs.add(out);
                            outputColMap.put(name, resolved);
                        }
                    }
                }
                if (evaluableOutputs.isEmpty()) {
                    throw new IOException("Evaluation requires at least one 'score' or 'label' output.");
                }

                if (matchedOutputs.isEmpty()) {
                    Set<String> matchedInputCols = new HashSet<>(inputColMap.values());
                    List<String> extraCols = new ArrayList<>();
                    for (String col : table.headers) {
                        if (!matchedInputCols.contains(col)) {
                            extraCols.add(col);
                        }
                    }
                    List<String> candidates = EvalMetrics.rankTargetCandidates(
                            extraCols.isEmpty() ? table.headers : extraCols);
                    JSONObject primaryOut = evaluableOutputs.get(0);
                    String primaryName = primaryOut.getString("name");
                    String primaryLabel = primaryOut.optString("label", primaryName);
                    final File mediaDirForRun = mediaRoot;
                    handedOff = true;

                    activity.runOnUiThread(() -> {
                        if (activeCancel == cancelFlag) {
                            activeCancel = null;
                        }
                        attempt.state = MainActivity.TestState.EDITING;
                        MainActivity view = attempt.activeView();
                        if (view == null) {
                            deleteRecursively(mediaDirForRun);
                            return;
                        }
                        view.setEvaluationUiRunning(false, null);
                        view.setBusy(false, "Choose the target column in " + sourceLabel);

                        LinearLayout box = view.column();
                        box.setPadding(view.dp(20), view.dp(12), view.dp(20), view.dp(4));

                        TextView subtitle = view.text(
                                sourceLabel + " has no '" + primaryName + "' column. Choose the column with expected "
                                        + primaryLabel + " values:",
                                13, AppTheme.MUTED, false);
                        subtitle.setPadding(0, 0, 0, view.dp(10));
                        box.addView(subtitle);

                        ScrollView scroll = new ScrollView(view);
                        RadioGroup group = new RadioGroup(view);
                        for (int i = 0; i < candidates.size(); i++) {
                            String col = candidates.get(i);
                            String sample = sampleCsvValue(table, col);
                            RadioButton rb = new RadioButton(view);
                            rb.setId(View.generateViewId());
                            rb.setTag(col);
                            rb.setText(sample != null ? col + "  (e.g. " + sample + ")" : col);
                            rb.setTextColor(AppTheme.INK);
                            rb.setTextSize(15);
                            rb.setPadding(view.dp(6), view.dp(8), view.dp(4), view.dp(8));
                            group.addView(rb);
                            if (i == 0) {
                                rb.setChecked(true);
                            }
                        }
                        scroll.addView(group);
                        box.addView(scroll);

                        view.showTrackedDialog(new AlertDialog.Builder(view)
                                .setTitle("Select expected column")
                                .setView(box)
                                .setNegativeButton("Cancel", (dialog, which) -> {
                                    if (mediaDirForRun != null) {
                                        view.executor().submit(() -> deleteRecursively(mediaDirForRun));
                                    }
                                    view.setStatusText("Evaluation canceled.");
                                })
                                .setPositiveButton("Evaluate", (dialog, which) -> {
                                    int checkedId = group.getCheckedRadioButtonId();
                                    View checked = group.findViewById(checkedId);
                                    String chosenCol = checked != null && checked.getTag() instanceof String
                                            ? (String) checked.getTag()
                                            : candidates.get(0);
                                    List<JSONObject> chosenOuts = new ArrayList<>();
                                    chosenOuts.add(primaryOut);
                                    Map<String, String> chosenMap = new LinkedHashMap<>();
                                    chosenMap.put(primaryName, chosenCol);
                                    AtomicBoolean runCancel = new AtomicBoolean(false);
                                    activeCancel = runCancel;
                                    attempt.state = MainActivity.TestState.RUNNING;
                                    view.setEvaluationUiRunning(true, () -> cancelActive(view));
                                    view.setBusy(true, "Evaluating target '" + chosenCol + "'");
                                    view.executor().submit(() -> {
                                        try {
                                            executeEvaluationTable(
                                                    view, selected, table, mediaDirForRun, sourceLabel,
                                                    inputColMap, chosenOuts, chosenMap, attempt, runCancel);
                                        } finally {
                                            deleteRecursively(mediaDirForRun);
                                        }
                                    });
                                })
                                .setOnCancelListener(dialog -> {
                                    if (mediaDirForRun != null) {
                                        view.executor().submit(() -> deleteRecursively(mediaDirForRun));
                                    }
                                    view.setStatusText("Evaluation canceled.");
                                })
                                .create());
                    });
                    return;
                }

                executeEvaluationTable(
                        activity, selected, table, mediaRoot, sourceLabel,
                        inputColMap, matchedOutputs, outputColMap, attempt, cancelFlag);
            } catch (Exception | LinkageError error) {
                if (cancelFlag.get()) {
                    finishCanceled(activity, attempt, 0, 0, cancelFlag);
                } else {
                    if (activeCancel == cancelFlag) {
                        activeCancel = null;
                    }
                    String failure = error instanceof IOException && error.getMessage() != null
                            ? error.getMessage()
                            : MainActivity.runError("Reading test set", error);
                    finishFailedEvaluation(activity, selected, sourceLabel, failure, attempt);
                }
            } finally {
                if (!handedOff) {
                    deleteRecursively(tempMediaRoot);
                }
            }
        });
    }

    private static File extractEvalZip(Context context, Uri zipUri, AtomicBoolean cancelFlag) throws IOException {
        File tempDir = File.createTempFile("aether-eval-", "", context.getCacheDir());
        if (!tempDir.delete() || !tempDir.mkdirs()) {
            throw new IOException("Could not prepare temporary evaluation folder.");
        }
        String canonicalRoot = tempDir.getCanonicalPath() + File.separator;
        long totalBytes = 0;
        int entryCount = 0;
        byte[] buffer = new byte[8192];
        try (InputStream raw = context.getContentResolver().openInputStream(zipUri)) {
            if (raw == null) {
                throw new IOException("Could not open the selected ZIP file.");
            }
            try (ZipInputStream zis = new ZipInputStream(raw)) {
                ZipEntry entry;
                while ((entry = zis.getNextEntry()) != null) {
                    if (cancelFlag.get()) {
                        throw new IOException("Evaluation canceled.");
                    }
                    entryCount++;
                    if (entryCount > MAX_EVAL_ZIP_ENTRIES) {
                        throw new IOException("Evaluation ZIP exceeds " + MAX_EVAL_ZIP_ENTRIES + " entries.");
                    }
                    String name = entry.getName().replace('\\', '/');
                    if (name.isEmpty() || name.startsWith("/") || name.contains("..")) {
                        throw new IOException("Unsafe path in evaluation ZIP: " + entry.getName());
                    }
                    File outFile = new File(tempDir, name);
                    String canonicalOut = outFile.getCanonicalPath();
                    if (!canonicalOut.equals(tempDir.getCanonicalPath()) && !canonicalOut.startsWith(canonicalRoot)) {
                        throw new IOException("Unsafe path in evaluation ZIP: " + entry.getName());
                    }
                    if (entry.isDirectory()) {
                        if (!outFile.exists() && !outFile.mkdirs()) {
                            throw new IOException("Could not create folder in evaluation ZIP.");
                        }
                        continue;
                    }
                    File parent = outFile.getParentFile();
                    if (parent != null && !parent.exists() && !parent.mkdirs()) {
                        throw new IOException("Could not create parent folder in evaluation ZIP.");
                    }
                    try (FileOutputStream fos = new FileOutputStream(outFile)) {
                        int read;
                        while ((read = zis.read(buffer)) != -1) {
                            totalBytes += read;
                            if (totalBytes > MAX_EVAL_ZIP_BYTES) {
                                throw new IOException("Evaluation ZIP exceeds the 64 MB extracted size limit.");
                            }
                            fos.write(buffer, 0, read);
                        }
                    }
                }
            }
        } catch (IOException error) {
            deleteRecursively(tempDir);
            throw error;
        }
        return tempDir;
    }

    private static File findManifestCsv(File rootDir) throws IOException {
        File[] files = rootDir.listFiles();
        if (files == null) {
            throw new IOException("Evaluation ZIP is empty.");
        }
        List<File> csvs = new ArrayList<>();
        for (File f : files) {
            if (f.isFile() && f.getName().toLowerCase(java.util.Locale.ROOT).endsWith(".csv")) {
                if ("manifest.csv".equalsIgnoreCase(f.getName())) {
                    return f;
                }
                csvs.add(f);
            }
        }
        if (csvs.size() == 1) {
            return csvs.get(0);
        }
        if (csvs.isEmpty()) {
            throw new IOException("Evaluation ZIP must contain manifest.csv (or a single root .csv file).");
        }
        throw new IOException("Multiple CSV files in evaluation ZIP; name the test manifest manifest.csv.");
    }

    private static File resolveSafeMediaFile(File rootDir, String relativePath, String kind) throws IOException {
        String rel = relativePath == null ? "" : relativePath.trim().replace('\\', '/');
        if (rel.isEmpty() || rel.startsWith("/") || rel.contains("..") || rootDir == null) {
            throw new IOException("Invalid " + kind + " path: '" + relativePath + "'.");
        }
        File target = new File(rootDir, rel);
        String canonicalRoot = rootDir.getCanonicalPath() + File.separator;
        if (!target.getCanonicalPath().startsWith(canonicalRoot) || !target.isFile()) {
            throw new IOException(kind + " file not found in evaluation ZIP: '" + rel + "'.");
        }
        return target;
    }

    private static void deleteRecursively(File target) {
        if (target == null || !target.exists()) return;
        File[] children = target.listFiles();
        if (children != null) {
            for (File child : children) {
                deleteRecursively(child);
            }
        }
        target.delete();
    }

    private void finishCanceled(MainActivity activity, MainActivity.TestSession attempt,
            int evaluatedCount, int totalRows, AtomicBoolean cancelFlag) {
        if (activeCancel == cancelFlag) {
            activeCancel = null;
        }
        String msg = totalRows > 0
                ? "Evaluation canceled (" + evaluatedCount + "/" + totalRows + " rows)."
                : "Evaluation canceled.";
        activity.runOnUiThread(() -> {
            attempt.state = MainActivity.TestState.EDITING;
            MainActivity view = attempt.activeView();
            if (view != null) {
                view.setEvaluationUiRunning(false, null);
                view.setBusy(false, msg);
            }
        });
    }

    private void finishFailedEvaluation(MainActivity activity, Project selected, String sourceLabel,
            String failure, MainActivity.TestSession attempt) {
        RunStore.Trace trace = new RunStore.Trace(msg -> {});
        PipelineRunner runner = activity.currentRunner();
        trace.begin(runner != null && runner.modelLoaded());
        trace.accept("Preparing test set");
        trace.stop(failure);
        try {
            JSONObject evaluation = new JSONObject()
                    .put("source", sourceLabel)
                    .put("rows_total", 0)
                    .put("rows_evaluated", 0)
                    .put("rows_failed", 0)
                    .put("errors", new JSONArray())
                    .put("primary_output", "");
            RunStore.Record record = trace.finishEvaluation(activity, selected, evaluation, failure, runner);
            String message = "Evaluation failed";
            try {
                activity.currentRunStore().save(record);
            } catch (RuntimeException ignored) {
                message += ". Could not save this evaluation to history.";
            }
            String outcome = message;
            activity.runOnUiThread(() -> {
                attempt.record = record;
                attempt.overlayBitmap = null;
                attempt.outcome = outcome;
                attempt.state = MainActivity.TestState.FAILED;
                MainActivity view = attempt.activeView();
                if (view != null) {
                    view.setEvaluationUiRunning(false, null);
                    view.setBusy(false, outcome);
                    view.displayResult();
                    view.revealResult();
                }
            });
        } catch (Exception error) {
            activity.runOnUiThread(() -> {
                attempt.state = MainActivity.TestState.EDITING;
                MainActivity view = attempt.activeView();
                if (view != null) {
                    view.setEvaluationUiRunning(false, null);
                    view.setBusy(false, failure);
                }
            });
        }
    }

    private void executeEvaluationTable(
            MainActivity activity,
            Project selected,
            CsvTable table,
            File mediaRoot,
            String sourceLabel,
            Map<String, String> inputColMap,
            List<JSONObject> evalOutputs,
            Map<String, String> outputColMap,
            MainActivity.TestSession attempt,
            AtomicBoolean cancelFlag) {
        PipelineRunner runner = activity.currentRunner();
        RunStore.Trace trace = new RunStore.Trace(message -> activity.runOnUiThread(() -> {
            MainActivity view = attempt.activeView();
            if (view != null) view.setStatusText(message);
        }));
        JSONObject evaluation = null;
        String failure = null;
        int totalRows = table.rows.size();
        int evaluatedCount = 0;
        try {
            trace.begin(runner.modelLoaded());
            runner.ensureLoaded();
            Map<String, String> scoreLinks = classifyScoreLinks(selected);
            Map<String, EvalMetrics.RegressionAccumulator> regAccs = new LinkedHashMap<>();
            Map<String, EvalMetrics.ClassificationAccumulator> clfAccs = new LinkedHashMap<>();
            for (JSONObject out : evalOutputs) {
                String name = out.getString("name");
                if ("score".equals(out.optString("view"))) {
                    regAccs.put(name, new EvalMetrics.RegressionAccumulator());
                } else {
                    clfAccs.put(name, new EvalMetrics.ClassificationAccumulator());
                }
            }

            int stepNotify = totalRows <= 25 ? 1 : Math.max(1, totalRows / 50);
            double[] rawDurations = new double[totalRows];
            int failedCount = 0;
            JSONArray rowErrors = new JSONArray();

            for (int idx = 0; idx < totalRows; idx++) {
                if (cancelFlag.get()) {
                    trace.stop("Evaluation canceled");
                    finishCanceled(activity, attempt, evaluatedCount, totalRows, cancelFlag);
                    return;
                }
                if (idx % stepNotify == 0 || idx == totalRows - 1) {
                    int displayIdx = idx + 1;
                    activity.runOnUiThread(() -> {
                        MainActivity view = attempt.activeView();
                        if (view != null) view.setStatusText("Evaluating " + displayIdx + "/" + totalRows);
                    });
                }
                CsvTable.Row row = table.rows.get(idx);
                try {
                    Map<String, Object> inputs = new HashMap<>();
                    if (selected.tabularInputs.length() > 0) {
                        JSONObject rawInputs = buildCsvInputs(selected.tabularInputs, row, inputColMap);
                        inputs.putAll(TabularInputs.validate(selected.tabularInputs, rawInputs));
                    }
                    if (selected.hasImageInput()) {
                        String relImg = row.cell(inputColMap.get(selected.imageName));
                        inputs.put(selected.imageName, resolveSafeMediaFile(mediaRoot, relImg, "image"));
                    }
                    if (selected.hasAudioInput()) {
                        String relAud = row.cell(inputColMap.get(selected.audioName));
                        inputs.put(selected.audioName, resolveSafeMediaFile(mediaRoot, relAud, "audio"));
                    }

                    Map<String, Double> expectedScores = new HashMap<>();
                    Map<String, String> expectedLabels = new HashMap<>();
                    for (JSONObject out : evalOutputs) {
                        String outName = out.getString("name");
                        String csvCol = outputColMap.get(outName);
                        String cellVal = row.cell(csvCol);
                        if ("score".equals(out.optString("view"))) {
                            String trimmed = cellVal.trim();
                            if (trimmed.isEmpty()) {
                                throw new IOException("Missing expected score for '" + outName + "'.");
                            }
                            double parsed = Double.parseDouble(trimmed);
                            if (!Double.isFinite(parsed)) {
                                throw new IOException("Expected value for '" + outName + "' must be finite.");
                            }
                            expectedScores.put(outName, parsed);
                        } else {
                            String trimmed = cellVal.trim();
                            if (trimmed.isEmpty()) {
                                throw new IOException("Missing expected label for '" + outName + "'.");
                            }
                            expectedLabels.put(outName, trimmed);
                        }
                    }

                    long tStart = SystemClock.elapsedRealtimeNanos();
                    JSONObject outJson = runner.result(inputs, msg -> {});
                    double rowMs = (SystemClock.elapsedRealtimeNanos() - tStart) / 1e6;

                    for (JSONObject out : evalOutputs) {
                        String outName = out.getString("name");
                        if ("score".equals(out.optString("view"))) {
                            double pred = outJson.getDouble(outName);
                            if (!Double.isFinite(pred)) {
                                throw new IOException("Predicted value for '" + outName + "' is not finite.");
                            }
                            regAccs.get(outName).add(row.rowNumber, expectedScores.get(outName), pred);
                        } else {
                            String pred = outJson.getString(outName);
                            Double conf = null;
                            String scoresKey = scoreLinks.get(outName);
                            if (scoresKey != null) {
                                JSONArray scoresArr = outJson.optJSONArray(scoresKey);
                                if (scoresArr != null && scoresArr.length() > 0) {
                                    double best = Double.NEGATIVE_INFINITY;
                                    for (int s = 0; s < scoresArr.length(); s++) {
                                        best = Math.max(best, scoresArr.optDouble(s, Double.NEGATIVE_INFINITY));
                                    }
                                    if (Double.isFinite(best)) conf = best;
                                }
                            }
                            clfAccs.get(outName).add(row.rowNumber, expectedLabels.get(outName), pred, conf);
                        }
                    }
                    rawDurations[evaluatedCount++] = rowMs;
                } catch (Exception | LinkageError rowErr) {
                    failedCount++;
                    if (rowErrors.length() < EvalMetrics.WORST_LIMIT) {
                        String msg = rowErr.getMessage();
                        if (msg == null || msg.trim().isEmpty()) {
                            msg = rowErr.getClass().getSimpleName();
                        }
                        rowErrors.put(new JSONObject().put("row", row.rowNumber).put("message", msg));
                    }
                }
            }

            if (cancelFlag.get()) {
                trace.stop("Evaluation canceled");
                finishCanceled(activity, attempt, evaluatedCount, totalRows, cancelFlag);
                return;
            }

            double[] durations = new double[evaluatedCount];
            System.arraycopy(rawDurations, 0, durations, 0, evaluatedCount);
            EvalMetrics.LatencySummary latency = EvalMetrics.LatencySummary.compute(durations);

            JSONObject metricsJson = new JSONObject();
            for (JSONObject out : evalOutputs) {
                String outName = out.getString("name");
                if (evaluatedCount == 0) continue;
                if ("score".equals(out.optString("view"))) {
                    metricsJson.put(outName, MainActivity.regressionToJson(regAccs.get(outName).finish()));
                } else {
                    metricsJson.put(outName, MainActivity.classificationToJson(clfAccs.get(outName).finish()));
                }
            }

            evaluation = new JSONObject()
                    .put("source", sourceLabel)
                    .put("rows_total", totalRows)
                    .put("rows_evaluated", evaluatedCount)
                    .put("rows_failed", failedCount)
                    .put("errors", rowErrors)
                    .put("primary_output", evalOutputs.get(0).getString("name"))
                    .put("latency", MainActivity.latencyToJson(latency))
                    .put("metrics", metricsJson);
            if (evaluatedCount == 0) {
                failure = "No rows could be evaluated. Check column values in the dataset.";
            }
        } catch (Exception | LinkageError error) {
            if (cancelFlag.get()) {
                trace.stop("Evaluation canceled");
                finishCanceled(activity, attempt, evaluatedCount, totalRows, cancelFlag);
                return;
            }
            failure = error instanceof IOException && error.getMessage() != null
                    ? error.getMessage()
                    : MainActivity.runError(trace.stage(), error);
        } finally {
            trace.stop(failure);
            if (activeCancel == cancelFlag) {
                activeCancel = null;
            }
        }

        try {
            RunStore.Record record = trace.finishEvaluation(activity, selected, evaluation, failure, runner);
            String message = failure == null ? "Evaluation complete" : "Evaluation failed";
            try {
                activity.currentRunStore().save(record);
            } catch (RuntimeException error) {
                message += ". Could not save this evaluation to history.";
            }
            String outcome = message;
            activity.runOnUiThread(() -> {
                attempt.record = record;
                attempt.overlayBitmap = null;
                attempt.outcome = outcome;
                attempt.state = "success".equals(record.json.optString("status"))
                        ? MainActivity.TestState.RESULT : MainActivity.TestState.FAILED;
                MainActivity view = attempt.activeView();
                if (view != null) {
                    view.setEvaluationUiRunning(false, null);
                    view.setBusy(false, outcome);
                    view.displayResult();
                    view.revealResult();
                }
            });
        } catch (Exception error) {
            activity.runOnUiThread(() -> {
                attempt.state = MainActivity.TestState.EDITING;
                MainActivity view = attempt.activeView();
                if (view != null) {
                    view.setEvaluationUiRunning(false, null);
                    view.setBusy(false, "Could not prepare evaluation result.");
                }
            });
        }
    }

    private static JSONObject buildCsvInputs(JSONArray fields, CsvTable.Row row, Map<String, String> inputColMap)
            throws JSONException, IOException {
        JSONObject raw = new JSONObject();
        for (int i = 0; i < fields.length(); i++) {
            JSONObject field = fields.getJSONObject(i);
            String name = field.getString("name");
            String kind = field.getString("type");
            String csvCol = inputColMap.get(name);
            if (csvCol == null) {
                if (field.has("default")) {
                    raw.put(name, field.get("default"));
                }
                continue;
            }
            String cell = row.cell(csvCol);
            boolean blank = "text".equals(kind) ? cell.isEmpty() : cell.trim().isEmpty();
            if (blank) {
                if (field.has("default")) {
                    raw.put(name, field.get("default"));
                } else if (!field.optBoolean("required", true)) {
                    raw.put(name, JSONObject.NULL);
                } else if ("text".equals(kind)) {
                    raw.put(name, cell);
                } else {
                    throw new IOException("Missing required value for '" + name + "'.");
                }
                continue;
            }
            if ("toggle".equals(kind)) {
                raw.put(name, EvalMetrics.parseBool(cell));
            } else if ("integer".equals(kind)) {
                raw.put(name, EvalMetrics.parseIntegralInt(cell));
            } else if ("number".equals(kind)) {
                raw.put(name, Double.parseDouble(cell.trim()));
            } else if ("choice".equals(kind)) {
                JSONArray choices = field.optJSONArray("choices");
                raw.put(name, TabularInputs.containsSafe(choices, cell) ? cell : cell.trim());
            } else {
                raw.put(name, cell);
            }
        }
        return raw;
    }

    private static Map<String, String> classifyScoreLinks(Project selected) {
        Map<String, String> links = new HashMap<>();
        for (int i = 0; i < selected.steps.length(); i++) {
            JSONObject step = selected.steps.optJSONObject(i);
            if (step != null && "classify".equals(step.optString("kind"))) {
                JSONArray outputs = step.optJSONArray("outputs");
                if (outputs != null && outputs.length() == 2) {
                    links.put(outputs.optString(0), outputs.optString(1));
                }
            }
        }
        return links;
    }
}
