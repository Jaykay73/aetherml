package dev.aether.mobile;

import android.content.Context;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.tensorflow.lite.DataType;
import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.Tensor;

/** Generic LiteRT (.tflite) runner with dynamic tensor verification and warm buffer reuse. */
final class LiteRtRunner extends PipelineRunner {
    private Interpreter interpreter;
    private int[] inputIndices;
    private TensorValue.DType[] inputDtypes;
    private int[][] inputShapes;
    private ByteBuffer[] inputBuffers;
    private int[] outputIndices;
    private TensorValue.DType[] outputDtypes;
    private int[][] outputShapes;
    private Map<Integer, ByteBuffer> allOutputBuffers;

    LiteRtRunner(Context context, Project project) {
        super(context, project);
    }

    @Override
    void ensureLoaded() throws IOException {
        Map<String, Object> step = findModelStep();
        loadModel(step);
    }

    private Map<String, Object> findModelStep() throws IOException {
        for (Map<String, Object> step : project.parsedSteps) {
            if ("litert".equals(step.get("kind"))) {
                return step;
            }
        }
        throw new IOException("The LiteRT project has no litert model step.");
    }

    @SuppressWarnings("unchecked")
    private void loadModel(Map<String, Object> step) throws IOException {
        if (interpreter != null) {
            return;
        }
        File modelFile = project.assetFile((String) step.get("model"));
        try (FileInputStream stream = new FileInputStream(modelFile)) {
            Interpreter candidate = new Interpreter(
                    stream.getChannel().map(FileChannel.MapMode.READ_ONLY, 0, modelFile.length()),
                    new Interpreter.Options().setNumThreads(1));
            try {
                candidate.allocateTensors();
                List<Map<String, Object>> inSpecs = (List<Map<String, Object>>) step.get("input_specs");
                List<Map<String, Object>> outSpecs = (List<Map<String, Object>>) step.get("output_specs");

                Map<String, Integer> modelInputs = new HashMap<>();
                for (int i = 0; i < candidate.getInputTensorCount(); i++) {
                    modelInputs.put(candidate.getInputTensor(i).name(), i);
                }
                Map<String, Integer> modelOutputs = new HashMap<>();
                for (int i = 0; i < candidate.getOutputTensorCount(); i++) {
                    modelOutputs.put(candidate.getOutputTensor(i).name(), i);
                }

                inputIndices = new int[inSpecs.size()];
                inputDtypes = new TensorValue.DType[inSpecs.size()];
                inputShapes = new int[inSpecs.size()][];
                inputBuffers = new ByteBuffer[inSpecs.size()];
                for (int i = 0; i < inSpecs.size(); i++) {
                    Map<String, Object> spec = inSpecs.get(i);
                    String name = (String) spec.get("name");
                    Integer idx = modelInputs.get(name);
                    if (idx == null) {
                        throw new IOException("LiteRT model is missing input tensor: " + name);
                    }
                    Tensor tensor = candidate.getInputTensor(idx);
                    TensorValue.DType expectedDtype = TensorValue.DType.fromWire((String) spec.get("dtype"));
                    validateTensor(tensor, expectedDtype, (List<Object>) spec.get("shape"));
                    inputIndices[i] = idx;
                    inputDtypes[i] = expectedDtype;
                    inputShapes[i] = tensor.shape();
                    inputBuffers[i] = ByteBuffer.allocateDirect(tensor.numBytes()).order(ByteOrder.nativeOrder());
                }

                outputIndices = new int[outSpecs.size()];
                outputDtypes = new TensorValue.DType[outSpecs.size()];
                outputShapes = new int[outSpecs.size()][];
                for (int i = 0; i < outSpecs.size(); i++) {
                    Map<String, Object> spec = outSpecs.get(i);
                    String name = (String) spec.get("name");
                    Integer idx = modelOutputs.get(name);
                    if (idx == null) {
                        throw new IOException("LiteRT model is missing output tensor: " + name);
                    }
                    Tensor tensor = candidate.getOutputTensor(idx);
                    TensorValue.DType expectedDtype = TensorValue.DType.fromWire((String) spec.get("dtype"));
                    validateTensor(tensor, expectedDtype, (List<Object>) spec.get("shape"));
                    outputIndices[i] = idx;
                    outputDtypes[i] = expectedDtype;
                    outputShapes[i] = tensor.shape();
                }

                allOutputBuffers = new HashMap<>();
                for (int i = 0; i < candidate.getOutputTensorCount(); i++) {
                    allOutputBuffers.put(i, ByteBuffer.allocateDirect(candidate.getOutputTensor(i).numBytes())
                            .order(ByteOrder.nativeOrder()));
                }
                interpreter = candidate;
            } finally {
                if (interpreter != candidate) {
                    candidate.close();
                }
            }
        } catch (IllegalArgumentException error) {
            throw new IOException("The bundle could not load its LiteRT model.", error);
        }
    }

    private static void validateTensor(Tensor tensor, TensorValue.DType expectedDtype, List<Object> expectedShape)
            throws IOException {
        if (mapDataType(tensor.dataType()) != expectedDtype) {
            throw new IOException("LiteRT tensor '" + tensor.name() + "' dtype differs from manifest.");
        }
        int[] actualShape = tensor.shape();
        if (actualShape.length != expectedShape.size()) {
            throw new IOException("LiteRT tensor '" + tensor.name() + "' rank differs from manifest.");
        }
        for (int i = 0; i < actualShape.length; i++) {
            Object dim = expectedShape.get(i);
            if (dim != null && ((Number) dim).intValue() != actualShape[i]) {
                throw new IOException("LiteRT tensor '" + tensor.name() + "' shape differs from manifest.");
            }
        }
    }

    private static TensorValue.DType mapDataType(DataType type) throws IOException {
        switch (type) {
            case FLOAT32: return TensorValue.DType.FLOAT32;
            case INT32: return TensorValue.DType.INT32;
            case INT64: return TensorValue.DType.INT64;
            case UINT8: return TensorValue.DType.UINT8;
            case INT8: return TensorValue.DType.INT8;
            default: throw new IOException("Unsupported LiteRT tensor dtype: " + type);
        }
    }

    @Override
    Object[] runModelStep(Map<String, Object> step, Map<String, Object> arguments, Progress progress) throws Exception {
        if (interpreter == null) {
            progress.load("Loading model", () -> loadModel(step));
        }
        progress.accept("Running prediction");
        Object[] runInputs = new Object[interpreter.getInputTensorCount()];
        for (int i = 0; i < inputIndices.length; i++) {
            TensorValue tv = TensorValue.coerceInput(arguments.get("in_" + i), inputDtypes[i], inputShapes[i]);
            ByteBuffer buf = inputBuffers[i];
            buf.clear();
            writeBuffer(tv, buf);
            buf.rewind();
            runInputs[inputIndices[i]] = buf;
        }
        Map<Integer, Object> runOutputs = new HashMap<>();
        for (Map.Entry<Integer, ByteBuffer> entry : allOutputBuffers.entrySet()) {
            entry.getValue().clear();
            runOutputs.put(entry.getKey(), entry.getValue());
        }
        interpreter.runForMultipleInputsOutputs(runInputs, runOutputs);
        Object[] results = new Object[outputIndices.length];
        for (int i = 0; i < outputIndices.length; i++) {
            ByteBuffer buf = allOutputBuffers.get(outputIndices[i]);
            buf.rewind();
            results[i] = readBuffer(outputDtypes[i], outputShapes[i], buf);
        }
        return results;
    }

    private static void writeBuffer(TensorValue tv, ByteBuffer buf) {
        switch (tv.dtype) {
            case FLOAT32: buf.asFloatBuffer().put(tv.floats); break;
            case INT32: buf.asIntBuffer().put(tv.ints); break;
            case INT64: buf.asLongBuffer().put(tv.longs); break;
            case UINT8:
            case INT8: buf.put(tv.bytes); break;
            default: throw new IllegalArgumentException("LiteRT does not support string tensors.");
        }
    }

    private static TensorValue readBuffer(TensorValue.DType dtype, int[] shape, ByteBuffer buf) {
        int n = 1;
        for (int d : shape) n *= d;
        switch (dtype) {
            case FLOAT32: {
                float[] out = new float[n];
                buf.asFloatBuffer().get(out);
                return TensorValue.ofFloats(shape, out);
            }
            case INT32: {
                int[] out = new int[n];
                buf.asIntBuffer().get(out);
                return TensorValue.ofInts(shape, out);
            }
            case INT64: {
                long[] out = new long[n];
                buf.asLongBuffer().get(out);
                return TensorValue.ofLongs(shape, out);
            }
            case UINT8:
            case INT8: {
                byte[] out = new byte[n];
                buf.get(out);
                return TensorValue.ofBytes(dtype, shape, out);
            }
            default:
                throw new IllegalStateException();
        }
    }

    @Override
    boolean modelLoaded() {
        return interpreter != null;
    }

    @Override
    public void close() {
        if (interpreter != null) {
            interpreter.close();
            interpreter = null;
            inputBuffers = null;
            allOutputBuffers = null;
        }
    }
}
