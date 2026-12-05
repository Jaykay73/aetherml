package dev.aether.mobile;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxJavaType;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;
import android.content.Context;
import java.io.File;
import java.io.IOException;
import java.lang.reflect.Array;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** Generic ONNX Runtime (.onnx) runner supporting chained models, ai.onnx.ml, threads, and NNAPI. */
final class OnnxRunner extends PipelineRunner {
    private static final class LoadedModel {
        final OrtSession session;
        final String[] inputNames;
        final TensorValue.DType[] inputDtypes;
        final int[][] inputShapes;
        final String[] outputNames;
        final TensorValue.DType[] outputDtypes;

        LoadedModel(OrtSession session, String[] inputNames, TensorValue.DType[] inputDtypes,
                int[][] inputShapes, String[] outputNames, TensorValue.DType[] outputDtypes) {
            this.session = session;
            this.inputNames = inputNames;
            this.inputDtypes = inputDtypes;
            this.inputShapes = inputShapes;
            this.outputNames = outputNames;
            this.outputDtypes = outputDtypes;
        }
    }

    private OrtEnvironment env;
    private final Map<String, LoadedModel> models = new HashMap<>();
    private final int modelStepCount;
    private String acceleratorUsed = "cpu";
    private int activeThreads = 1;

    OnnxRunner(Context context, Project project) {
        super(context, project);
        int count = 0;
        for (Map<String, Object> step : project.parsedSteps) {
            if ("onnx".equals(step.get("kind"))) {
                count++;
            }
        }
        modelStepCount = count;
    }

    @Override
    void ensureLoaded() throws Exception {
        if (modelStepCount == 0) {
            throw new IOException("The ONNX project has no onnx model step.");
        }
        for (Map<String, Object> step : project.parsedSteps) {
            if ("onnx".equals(step.get("kind"))) {
                loadModel(step);
            }
        }
    }

    @SuppressWarnings("unchecked")
    private void loadModel(Map<String, Object> step) throws IOException {
        String stepName = (String) step.get("name");
        if (models.containsKey(stepName)) {
            return;
        }
        File modelFile = project.assetFile((String) step.get("model"));
        RuntimeConfig config = RuntimeConfig.load(context);
        activeThreads = config.resolvedThreads();
        try {
            env = OrtEnvironment.getEnvironment();
            OrtSession candidate = createSessionWithFallback(modelFile, config);
            boolean kept = false;
            try {
                Map<String, NodeInfo> modelInputs = candidate.getInputInfo();
                Map<String, NodeInfo> modelOutputs = candidate.getOutputInfo();
                List<Map<String, Object>> inSpecs = (List<Map<String, Object>>) step.get("input_specs");
                List<Map<String, Object>> outSpecs = (List<Map<String, Object>>) step.get("output_specs");

                String[] inputNames = new String[inSpecs.size()];
                TensorValue.DType[] inputDtypes = new TensorValue.DType[inSpecs.size()];
                int[][] inputShapes = new int[inSpecs.size()][];
                for (int i = 0; i < inSpecs.size(); i++) {
                    Map<String, Object> spec = inSpecs.get(i);
                    String name = (String) spec.get("name");
                    NodeInfo node = modelInputs.get(name);
                    if (node == null || !(node.getInfo() instanceof TensorInfo)) {
                        throw new IOException("ONNX model is missing tensor input: " + name);
                    }
                    TensorInfo info = (TensorInfo) node.getInfo();
                    TensorValue.DType expectedDtype = TensorValue.DType.fromWire((String) spec.get("dtype"));
                    validateTensorInfo(name, info, expectedDtype, (List<Object>) spec.get("shape"));
                    inputNames[i] = name;
                    inputDtypes[i] = expectedDtype;
                    inputShapes[i] = toIntShape(info.getShape());
                }

                String[] outputNames = new String[outSpecs.size()];
                TensorValue.DType[] outputDtypes = new TensorValue.DType[outSpecs.size()];
                for (int i = 0; i < outSpecs.size(); i++) {
                    Map<String, Object> spec = outSpecs.get(i);
                    String name = (String) spec.get("name");
                    NodeInfo node = modelOutputs.get(name);
                    if (node == null || !(node.getInfo() instanceof TensorInfo)) {
                        throw new IOException("ONNX model is missing tensor output (check ZipMap): " + name);
                    }
                    TensorInfo info = (TensorInfo) node.getInfo();
                    TensorValue.DType expectedDtype = TensorValue.DType.fromWire((String) spec.get("dtype"));
                    validateTensorInfo(name, info, expectedDtype, (List<Object>) spec.get("shape"));
                    outputNames[i] = name;
                    outputDtypes[i] = expectedDtype;
                }
                models.put(stepName, new LoadedModel(candidate, inputNames, inputDtypes, inputShapes, outputNames, outputDtypes));
                kept = true;
            } finally {
                if (!kept) {
                    candidate.close();
                }
            }
        } catch (OrtException error) {
            throw new IOException("The bundle could not load its ONNX model.", error);
        }
    }

    private OrtSession createSessionWithFallback(File modelFile, RuntimeConfig config) throws OrtException {
        if ("nnapi".equals(config.accelerator)) {
            OrtSession.SessionOptions nnapiOpts = new OrtSession.SessionOptions();
            try {
                nnapiOpts.setIntraOpNumThreads(activeThreads);
                nnapiOpts.addNnapi();
                OrtSession session = env.createSession(modelFile.getPath(), nnapiOpts);
                acceleratorUsed = "nnapi";
                return session;
            } catch (OrtException | RuntimeException ignored) {
                // Fall back to CPU when NNAPI rejects dynamic shapes, ops, or device capabilities.
            } finally {
                nnapiOpts.close();
            }
        }
        OrtSession.SessionOptions cpuOpts = new OrtSession.SessionOptions();
        try {
            cpuOpts.setIntraOpNumThreads(activeThreads);
            acceleratorUsed = "nnapi".equals(config.accelerator) ? "cpu (nnapi fallback)" : "cpu";
            return env.createSession(modelFile.getPath(), cpuOpts);
        } finally {
            cpuOpts.close();
        }
    }

    private static void validateTensorInfo(String name, TensorInfo info, TensorValue.DType expectedDtype,
            List<Object> expectedShape) throws IOException {
        if (mapType(info.type) != expectedDtype) {
            throw new IOException("ONNX tensor '" + name + "' dtype differs from manifest.");
        }
        long[] actualShape = info.getShape();
        if (actualShape.length != expectedShape.size()) {
            throw new IOException("ONNX tensor '" + name + "' rank differs from manifest.");
        }
        for (int i = 0; i < actualShape.length; i++) {
            Object dim = expectedShape.get(i);
            if (dim != null && actualShape[i] > 0 && ((Number) dim).longValue() != actualShape[i]) {
                throw new IOException("ONNX tensor '" + name + "' shape differs from manifest.");
            }
        }
    }

    private static int[] toIntShape(long[] raw) {
        int[] out = new int[raw.length];
        for (int i = 0; i < raw.length; i++) {
            out[i] = raw[i] > 0 ? (int) raw[i] : -1;
        }
        return out;
    }

    private static TensorValue.DType mapType(OnnxJavaType type) throws IOException {
        switch (type) {
            case FLOAT: return TensorValue.DType.FLOAT32;
            case INT32: return TensorValue.DType.INT32;
            case INT64: return TensorValue.DType.INT64;
            case UINT8: return TensorValue.DType.UINT8;
            case INT8: return TensorValue.DType.INT8;
            case STRING: return TensorValue.DType.STRING;
            default: throw new IOException("Unsupported ONNX tensor dtype: " + type);
        }
    }

    @Override
    Object[] runModelStep(Map<String, Object> step, Map<String, Object> arguments, Progress progress) throws Exception {
        String stepName = (String) step.get("name");
        if (!models.containsKey(stepName)) {
            progress.load("Loading model", () -> loadModel(step));
        }
        LoadedModel model = models.get(stepName);
        progress.accept("Running prediction");
        Map<String, OnnxTensor> feed = new HashMap<>();
        Set<String> requested = new HashSet<>();
        for (String outName : model.outputNames) {
            requested.add(outName);
        }
        try {
            for (int i = 0; i < model.inputNames.length; i++) {
                TensorValue tv = TensorValue.coerceInput(arguments.get("in_" + i), model.inputDtypes[i], model.inputShapes[i]);
                feed.put(model.inputNames[i], toOnnxTensor(tv));
            }
            try (OrtSession.Result result = model.session.run(feed, requested)) {
                Object[] outputs = new Object[model.outputNames.length];
                for (int i = 0; i < model.outputNames.length; i++) {
                    final String outName = model.outputNames[i];
                    OnnxValue val = result.get(outName).orElseThrow(
                            () -> new IOException("Missing ONNX output: " + outName));
                    if (!(val instanceof OnnxTensor)) {
                        throw new IOException("ONNX output must be a tensor: " + outName);
                    }
                    outputs[i] = fromOnnxTensor((OnnxTensor) val, model.outputDtypes[i]);
                }
                return outputs;
            }
        } finally {
            for (OnnxTensor tensor : feed.values()) {
                tensor.close();
            }
        }
    }

    private OnnxTensor toOnnxTensor(TensorValue tv) throws OrtException {
        long[] shape = new long[tv.shape.length];
        for (int i = 0; i < tv.shape.length; i++) {
            shape[i] = tv.shape[i];
        }
        switch (tv.dtype) {
            case FLOAT32: return OnnxTensor.createTensor(env, FloatBuffer.wrap(tv.floats), shape);
            case INT32: return OnnxTensor.createTensor(env, IntBuffer.wrap(tv.ints), shape);
            case INT64: return OnnxTensor.createTensor(env, LongBuffer.wrap(tv.longs), shape);
            case UINT8: {
                ByteBuffer buf = ByteBuffer.allocateDirect(tv.bytes.length).order(ByteOrder.nativeOrder());
                buf.put(tv.bytes).rewind();
                return OnnxTensor.createTensor(env, buf, shape, OnnxJavaType.UINT8);
            }
            case INT8: {
                ByteBuffer buf = ByteBuffer.allocateDirect(tv.bytes.length).order(ByteOrder.nativeOrder());
                buf.put(tv.bytes).rewind();
                return OnnxTensor.createTensor(env, buf, shape, OnnxJavaType.INT8);
            }
            case STRING: return OnnxTensor.createTensor(env, tv.strings, shape);
            default: throw new IllegalStateException();
        }
    }

    private static TensorValue fromOnnxTensor(OnnxTensor tensor, TensorValue.DType expectedDtype) throws OrtException {
        TensorInfo info = tensor.getInfo();
        int[] shape = new int[info.getShape().length];
        int count = 1;
        for (int i = 0; i < shape.length; i++) {
            shape[i] = (int) info.getShape()[i];
            count *= shape[i];
        }
        switch (expectedDtype) {
            case FLOAT32: {
                FloatBuffer buf = tensor.getFloatBuffer();
                float[] out = new float[count];
                buf.get(out);
                return TensorValue.ofFloats(shape, out);
            }
            case INT32: {
                IntBuffer buf = tensor.getIntBuffer();
                int[] out = new int[count];
                buf.get(out);
                return TensorValue.ofInts(shape, out);
            }
            case INT64: {
                LongBuffer buf = tensor.getLongBuffer();
                long[] out = new long[count];
                buf.get(out);
                return TensorValue.ofLongs(shape, out);
            }
            case UINT8:
            case INT8: {
                ByteBuffer buf = tensor.getByteBuffer();
                byte[] out = new byte[count];
                buf.get(out);
                return TensorValue.ofBytes(expectedDtype, shape, out);
            }
            case STRING: {
                List<String> flat = new ArrayList<>(count);
                flattenStrings(tensor.getValue(), flat);
                return TensorValue.ofStrings(shape, flat.toArray(new String[0]));
            }
            default:
                throw new IllegalStateException();
        }
    }

    private static void flattenStrings(Object value, List<String> out) {
        if (value instanceof String) {
            out.add((String) value);
        } else if (value != null && value.getClass().isArray()) {
            int len = Array.getLength(value);
            for (int i = 0; i < len; i++) {
                flattenStrings(Array.get(value, i), out);
            }
        }
    }

    @Override
    int configuredThreads() {
        return activeThreads;
    }

    @Override
    String acceleratorUsed() {
        return acceleratorUsed;
    }

    @Override
    boolean modelLoaded() {
        return modelStepCount > 0 && models.size() == modelStepCount;
    }

    @Override
    public void close() {
        for (LoadedModel model : models.values()) {
            try {
                model.session.close();
            } catch (OrtException ignored) {
                // Closing best-effort on teardown.
            }
        }
        models.clear();
    }
}
