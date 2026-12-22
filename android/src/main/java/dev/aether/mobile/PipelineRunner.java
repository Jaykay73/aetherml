package dev.aether.mobile;

import android.content.Context;
import java.io.File;
import java.io.IOException;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;
import org.json.JSONArray;
import org.json.JSONObject;

/** Shared sequential executor for native pre/postprocessing steps and model runners. */
abstract class PipelineRunner implements AutoCloseable {
    interface Action {
        void run() throws Exception;
    }

    interface Progress extends Consumer<String> {
        default void startStep(String id, String label, String operation) {}
        default void finishStep() {}
        default void load(String label, Action action) throws Exception { action.run(); }
    }

    final Context context;
    final Project project;

    PipelineRunner(Context context, Project project) {
        this.context = context.getApplicationContext();
        this.project = project;
    }

    static PipelineRunner create(Context context, Project project) {
        return project.adapter.factory.create(context, project);
    }

    Map<String, Object> tabularInputs(JSONObject raw, Consumer<String> progress) throws Exception {
        progress.accept("Validating input fields");
        return TabularInputs.validate(project.tabularInputs, raw);
    }

    @SuppressWarnings("unchecked")
    final Map<String, Object> execute(Map<String, Object> inputs, Progress progress) throws Exception {
        Map<String, Object> values = new HashMap<>(inputs);
        for (int i = 0; i < project.parsedSteps.size(); i++) {
            Map<String, Object> step = project.parsedSteps.get(i);
            String name = (String) step.get("name");
            Object displayObj = step.get("display_name");
            String label = displayObj instanceof String ? (String) displayObj : name;
            String kind = (String) step.get("kind");
            progress.startStep(name, label, kind);

            Map<String, Object> bindings = (Map<String, Object>) step.get("inputs");
            Map<String, Object> arguments = new HashMap<>();
            for (Map.Entry<String, Object> entry : bindings.entrySet()) {
                Map<String, Object> ref = (Map<String, Object>) entry.getValue();
                arguments.put(entry.getKey(), values.get(ref.get("value")));
            }

            Object[] result = dispatchStep(kind, label, step, arguments, progress);
            List<Object> outputs = (List<Object>) step.get("outputs");
            for (int j = 0; j < outputs.size(); j++) {
                values.put((String) outputs.get(j), result[j]);
            }
            if ("classify".equals(kind) && outputs.size() == 2) {
                if (result.length >= 3 && result[2] != null) {
                    values.put("_classes_" + outputs.get(1), result[2]);
                } else {
                    values.put("_classes_" + outputs.get(1), step.get("labels"));
                }
            }
            progress.finishStep();
            progress.accept(label + " finished");
        }
        return values;
    }

    @SuppressWarnings("unchecked")
    private Object[] dispatchStep(String kind, String label, Map<String, Object> step,
            Map<String, Object> arguments, Progress progress) throws Exception {
        switch (kind) {
            case "image_preprocess":
                progress.accept("Preparing image");
                return AndroidImageDecoder.decodeAndPreprocess(
                        (File) arguments.get("image"), project.formats, project.orientation, step);
            case "audio_preprocess":
                progress.accept("Preparing audio");
                return NativeOps.audioPreprocess((File) arguments.get("audio"), step);
            case "tabular_features":
                progress.accept("Preparing numeric features");
                return NativeOps.tabularFeatures(step, arguments);
            case "affine_values":
                progress.accept(label);
                return NativeOps.affineValues(step, arguments);
            case "math_transform":
                progress.accept(label);
                return NativeOps.mathTransform(step, arguments);
            case "combine_values":
                progress.accept(label);
                return NativeOps.combineValues(step, arguments);
            case "ordinal_encode":
                progress.accept(label);
                return NativeOps.ordinalEncode(step, arguments);
            case "quantize":
                progress.accept(label);
                return NativeOps.quantize(step, arguments);
            case "dequantize":
                progress.accept(label);
                return NativeOps.dequantize(step, arguments);
            case "one_hot_encode":
                progress.accept(label);
                return NativeOps.oneHotEncode(step, arguments);
            case "text_tokenize":
                progress.accept("Tokenizing text");
                return NativeOps.textTokenize(step, arguments);
            case "token_classify":
                progress.accept("Classifying tokens");
                return NativeOps.tokenClassify(step, arguments);
            case "classify":
                progress.accept("Preparing results");
                return NativeOps.classify(step, arguments);
            case "detect_boxes":
                progress.accept("Decoding detections");
                return NativeOps.detectBoxes(step, arguments);
            case "segment_mask":
                progress.accept("Decoding mask");
                return NativeOps.segmentMask(step, arguments);
            case "detect_keypoints":
                progress.accept("Decoding keypoints");
                return NativeOps.detectKeypoints(step, arguments);
            case "ctc_decode":
                progress.accept("Decoding transcript");
                return NativeOps.ctcDecode(step, arguments);
            case "extract_scalar":
                progress.accept(label);
                return NativeOps.extractScalar(step, arguments);
            default:
                return runModelStep(step, arguments, progress);
        }
    }

    final JSONObject result(Map<String, Object> inputs, Progress progress) throws Exception {
        Map<String, Object> values = execute(inputs, progress);
        JSONObject output = new JSONObject();
        for (int i = 0; i < project.outputs.length(); i++) {
            JSONObject control = project.outputs.getJSONObject(i);
            String name = control.getString("name");
            Object val = toJsonValue(values.get(name));
            output.put(name, val);
            if ("scores".equals(control.optString("view")) && values.containsKey("_classes_" + name)) {
                output.put("classes", new JSONArray((List<?>) values.get("_classes_" + name)));
            }
        }
        return output;
    }

    private static Object toJsonValue(Object raw) throws Exception {
        if (raw instanceof TensorValue) {
            return ((TensorValue) raw).toDisplayValue();
        }
        if (raw instanceof List) {
            JSONArray array = new JSONArray();
            for (Object item : (List<?>) raw) {
                array.put(toJsonValue(item));
            }
            return array;
        }
        if (raw instanceof Map) {
            JSONObject obj = new JSONObject();
            for (Map.Entry<?, ?> entry : ((Map<?, ?>) raw).entrySet()) {
                obj.put(String.valueOf(entry.getKey()), toJsonValue(entry.getValue()));
            }
            return obj;
        }
        return raw;
    }

    void verifyExamples() throws Exception {
        ensureLoaded();
        for (int index = 0; index < project.examples.length(); index++) {
            JSONObject example = project.examples.getJSONObject(index);
            JSONObject exInputs = example.getJSONObject("inputs");
            Map<String, Object> inputs = new HashMap<>(TabularInputs.validate(project.tabularInputs, exInputs));
            if (project.hasImageInput()) {
                String assetPath = exInputs.getJSONObject(project.imageName).getString("asset");
                inputs.put(project.imageName, project.assetFile(assetPath));
            }
            if (project.hasAudioInput()) {
                String assetPath = exInputs.getJSONObject(project.audioName).getString("asset");
                inputs.put(project.audioName, project.assetFile(assetPath));
            }
            JSONObject actual = result(inputs, step -> {});
            JSONObject expected = example.optJSONObject("expected");
            if (expected == null) {
                continue;
            }
            double tolerance = example.getDouble("tolerance");
            if (!Double.isFinite(tolerance) || tolerance < 0) {
                throw failedReference();
            }
            boolean hasExplicitTol = (example.has("abs_tol") && !example.isNull("abs_tol"))
                    || (example.has("rel_tol") && !example.isNull("rel_tol"));
            double relTol = hasExplicitTol
                    ? (example.has("rel_tol") && !example.isNull("rel_tol") ? example.getDouble("rel_tol") : 0.0)
                    : tolerance;
            double absTol = hasExplicitTol
                    ? (example.has("abs_tol") && !example.isNull("abs_tol") ? example.getDouble("abs_tol") : 0.0)
                    : tolerance;
            if (!Double.isFinite(relTol) || relTol < 0 || !Double.isFinite(absTol) || absTol < 0) {
                throw failedReference();
            }
            for (int i = 0; i < project.outputs.length(); i++) {
                JSONObject outSpec = project.outputs.getJSONObject(i);
                String name = outSpec.getString("name");
                String view = outSpec.getString("view");
                if ("label".equals(view) || "text".equals(view)) {
                    if (!expected.getString(name).equals(actual.getString(name))) {
                        throw failedReference();
                    }
                } else if ("score".equals(view)) {
                    if (!close(actual.getDouble(name), expected.getDouble(name), relTol, absTol)) {
                        throw failedReference();
                    }
                } else if ("scores".equals(view)) {
                    JSONArray actArr = actual.getJSONArray(name);
                    JSONArray expArr = expected.getJSONArray(name);
                    if (actArr.length() != expArr.length()) {
                        throw failedReference();
                    }
                    for (int j = 0; j < expArr.length(); j++) {
                        if (!close(actArr.getDouble(j), expArr.getDouble(j), relTol, absTol)) {
                            throw failedReference();
                        }
                    }
                } else if ("boxes".equals(view)) {
                    JSONArray actArr = actual.getJSONArray(name);
                    JSONArray expArr = expected.getJSONArray(name);
                    if (actArr.length() != expArr.length()) {
                        throw failedReference();
                    }
                    for (int j = 0; j < expArr.length(); j++) {
                        JSONObject actBox = actArr.getJSONObject(j);
                        JSONObject expBox = expArr.getJSONObject(j);
                        if (!expBox.getString("label").equals(actBox.getString("label"))
                                || !close(actBox.getDouble("score"), expBox.getDouble("score"), relTol, absTol)) {
                            throw failedReference();
                        }
                        JSONArray actCoords = actBox.getJSONArray("box");
                        JSONArray expCoords = expBox.getJSONArray("box");
                        if (actCoords.length() != 4 || expCoords.length() != 4) {
                            throw failedReference();
                        }
                        for (int c = 0; c < 4; c++) {
                            if (!close(actCoords.getDouble(c), expCoords.getDouble(c), relTol, absTol)) {
                                throw failedReference();
                            }
                        }
                    }
                } else if ("mask".equals(view)) {
                    JSONObject actMask = actual.getJSONObject(name);
                    JSONObject expMask = expected.getJSONObject(name);
                    if (actMask.getInt("width") != expMask.getInt("width")
                            || actMask.getInt("height") != expMask.getInt("height")
                            || !actMask.getJSONArray("rle").toString().equals(expMask.getJSONArray("rle").toString())) {
                        throw failedReference();
                    }
                } else if ("keypoints".equals(view)) {
                    JSONArray actPts = actual.getJSONObject(name).getJSONArray("points");
                    JSONArray expPts = expected.getJSONObject(name).getJSONArray("points");
                    if (actPts.length() != expPts.length()) {
                        throw failedReference();
                    }
                    for (int j = 0; j < expPts.length(); j++) {
                        JSONObject ap = actPts.getJSONObject(j);
                        JSONObject ep = expPts.getJSONObject(j);
                        if (!ep.getString("label").equals(ap.getString("label"))
                                || ep.getBoolean("visible") != ap.getBoolean("visible")
                                || !close(ap.getDouble("x"), ep.getDouble("x"), relTol, absTol)
                                || !close(ap.getDouble("y"), ep.getDouble("y"), relTol, absTol)
                                || !close(ap.getDouble("score"), ep.getDouble("score"), relTol, absTol)) {
                            throw failedReference();
                        }
                    }
                } else if ("tokens".equals(view)) {
                    JSONArray actToks = actual.getJSONArray(name);
                    JSONArray expToks = expected.getJSONArray(name);
                    if (actToks.length() != expToks.length()) {
                        throw failedReference();
                    }
                    for (int j = 0; j < expToks.length(); j++) {
                        JSONObject at = actToks.getJSONObject(j);
                        JSONObject et = expToks.getJSONObject(j);
                        if (!et.getString("token").equals(at.getString("token"))
                                || !et.getString("label").equals(at.getString("label"))
                                || et.getInt("index") != at.getInt("index")
                                || !close(at.getDouble("score"), et.getDouble("score"), relTol, absTol)) {
                            throw failedReference();
                        }
                    }
                }
            }
        }
    }

    int configuredThreads() {
        return RuntimeConfig.load(context).resolvedThreads();
    }

    String acceleratorRequested() {
        return RuntimeConfig.load(context).accelerator;
    }

    String acceleratorUsed() {
        return acceleratorRequested();
    }

    private static boolean close(double actual, double expected, double relTol, double absTol) {
        return Double.isFinite(actual) && Double.isFinite(expected)
                && Math.abs(actual - expected) <= Math.max(absTol, relTol * Math.max(Math.abs(actual), Math.abs(expected)));
    }

    abstract void ensureLoaded() throws Exception;

    abstract Object[] runModelStep(Map<String, Object> step, Map<String, Object> arguments, Progress progress) throws Exception;

    abstract boolean modelLoaded();

    final IOException failedReference() {
        return new IOException("The new model failed a reference example. Your saved project is still available.");
    }

    @Override
    public abstract void close();
}
