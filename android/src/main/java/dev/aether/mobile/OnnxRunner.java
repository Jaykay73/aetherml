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

/** Generic ONNX Runtime (.onnx) runner supporting tensors and ai.onnx.ml pipelines. */
final class OnnxRunner extends PipelineRunner {
    private OrtEnvironment env;
    private OrtSession session;
    private String[] inputNames;
    private TensorValue.DType[] inputDtypes;
    private int[][] inputShapes;
    private String[] outputNames;
    private TensorValue.DType[] outputDtypes;

    OnnxRunner(Context context, Project project) {
        super(context, project);
    }

    @Override
    void ensureLoaded() throws Exception {
        loadModel(findModelStep());
    }

    private Map<String, Object> findModelStep() throws IOException {
        for (Map<String, Object> step : project.parsedSteps) {
            if ("onnx".equals(step.get("kind"))) {
                return step;
            }
        }
        throw new IOException("The ONNX project has no onnx model step.");
    }

    @SuppressWarnings("unchecked")
    private void loadModel(Map<String, Object> step) throws IOException {
        if (session != null) {
            return;
        }
        File modelFile = project.assetFile((String) step.get("model"));
        try {
            env = OrtEnvironment.getEnvironment();
            OrtSession.SessionOptions options = new OrtSession.SessionOptions();
            try {
                options.setIntraOpNumThreads(1);
                OrtSession candidate = env.createSession(modelFile.getPath(), options);
                try {
                    Map<String, NodeInfo> modelInputs = candidate.getInputInfo();
                    Map<String, NodeInfo> modelOutputs = candidate.getOutputInfo();
                    List<Map<String, Object>> inSpecs = (List<Map<String, Object>>) step.get("input_specs");
                    List<Map<String, Object>> outSpecs = (List<Map<String, Object>>) step.get("output_specs");

                    inputNames = new String[inSpecs.size()];
                    inputDtypes = new TensorValue.DType[inSpecs.size()];
                    inputShapes = new int[inSpecs.size()][];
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

                    outputNames = new String[outSpecs.size()];
                    outputDtypes = new TensorValue.DType[outSpecs.size()];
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
                    session = candidate;
                } finally {
                    if (session != candidate) {
                        candidate.close();
                    }
                }
            } finally {
                options.close();
            }
        } catch (OrtException error) {
            throw new IOException("The bundle could not load its ONNX model.", error);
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
        if (session == null) {
            progress.load("Loading model", () -> loadModel(step));
        }
        progress.accept("Running prediction");
        Map<String, OnnxTensor> feed = new HashMap<>();
        Set<String> requested = new HashSet<>();
        for (String outName : outputNames) {
            requested.add(outName);
        }
        try {
            for (int i = 0; i < inputNames.length; i++) {
                TensorValue tv = TensorValue.coerceInput(arguments.get("in_" + i), inputDtypes[i], inputShapes[i]);
                feed.put(inputNames[i], toOnnxTensor(tv));
            }
            try (OrtSession.Result result = session.run(feed, requested)) {
                Object[] outputs = new Object[outputNames.length];
                for (int i = 0; i < outputNames.length; i++) {
                    final String outName = outputNames[i];
                    OnnxValue val = result.get(outName).orElseThrow(
                            () -> new IOException("Missing ONNX output: " + outName));
                    if (!(val instanceof OnnxTensor)) {
                        throw new IOException("ONNX output must be a tensor: " + outName);
                    }
                    outputs[i] = fromOnnxTensor((OnnxTensor) val, outputDtypes[i]);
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
    boolean modelLoaded() {
        return session != null;
    }

    @Override
    public void close() {
        if (session != null) {
            try {
                session.close();
            } catch (OrtException ignored) {
                // Closing best-effort on teardown.
            }
            session = null;
        }
    }
}
