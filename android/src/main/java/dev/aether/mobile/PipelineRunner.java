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
                values.put("_classes_" + outputs.get(1), step.get("labels"));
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
                return new Object[] {
                        AndroidImageDecoder.decodeAndPreprocess(
                                (File) arguments.get("image"), project.formats, project.orientation, step)
                };
            case "tabular_features":
                progress.accept("Preparing numeric features");
                return NativeOps.tabularFeatures(step, arguments);
            case "affine_values":
                progress.accept(label);
                return NativeOps.affineValues(step, arguments);
            case "math_transform":
                progress.accept(label);
                return NativeOps.mathTransform(step, arguments);
            case "one_hot_encode":
                progress.accept(label);
                return NativeOps.oneHotEncode(step, arguments);
            case "classify":
                progress.accept("Preparing results");
                return NativeOps.classify(step, arguments);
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
            Object val = values.get(name);
            if (val instanceof TensorValue) {
                val = ((TensorValue) val).toDisplayValue();
            } else if (val instanceof List) {
                val = new JSONArray((List<?>) val);
            }
            output.put(name, val);
            if ("scores".equals(control.optString("view")) && values.containsKey("_classes_" + name)) {
                output.put("classes", new JSONArray((List<?>) values.get("_classes_" + name)));
            }
        }
        return output;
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
            JSONObject actual = result(inputs, step -> {});
            JSONObject expected = example.optJSONObject("expected");
            if (expected == null) {
                continue;
            }
            double tolerance = example.getDouble("tolerance");
            if (!Double.isFinite(tolerance) || tolerance < 0) {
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
                    if (!close(actual.getDouble(name), expected.getDouble(name), tolerance)) {
                        throw failedReference();
                    }
                } else if ("scores".equals(view)) {
                    JSONArray actArr = actual.getJSONArray(name);
                    JSONArray expArr = expected.getJSONArray(name);
                    if (actArr.length() != expArr.length()) {
                        throw failedReference();
                    }
                    for (int j = 0; j < expArr.length(); j++) {
                        if (!close(actArr.getDouble(j), expArr.getDouble(j), tolerance)) {
                            throw failedReference();
                        }
                    }
                }
            }
        }
    }

    private static boolean close(double actual, double expected, double tolerance) {
        return Double.isFinite(actual) && Double.isFinite(expected)
                && Math.abs(actual - expected) <= Math.max(tolerance, tolerance * Math.max(Math.abs(actual), Math.abs(expected)));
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
