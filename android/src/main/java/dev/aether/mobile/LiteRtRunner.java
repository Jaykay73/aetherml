package dev.aether.mobile;

import android.content.Context;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.tensorflow.lite.DataType;
import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.Tensor;

/** Generic LiteRT (.tflite) runner supporting chained models, buffer reuse, threads, and NNAPI. */
final class LiteRtRunner extends PipelineRunner {
    private static final class LoadedModel {
        final Interpreter interpreter;
        final int[] inputIndices;
        final TensorValue.DType[] inputDtypes;
        final int[][] inputShapes;
        final ByteBuffer[] inputBuffers;
        final int[] outputIndices;
        final TensorValue.DType[] outputDtypes;
        final int[][] outputShapes;
        final Map<Integer, ByteBuffer> allOutputBuffers;

        LoadedModel(Interpreter interpreter, int[] inputIndices, TensorValue.DType[] inputDtypes,
                int[][] inputShapes, ByteBuffer[] inputBuffers, int[] outputIndices,
                TensorValue.DType[] outputDtypes, int[][] outputShapes,
                Map<Integer, ByteBuffer> allOutputBuffers) {
            this.interpreter = interpreter;
            this.inputIndices = inputIndices;
            this.inputDtypes = inputDtypes;
            this.inputShapes = inputShapes;
            this.inputBuffers = inputBuffers;
            this.outputIndices = outputIndices;
            this.outputDtypes = outputDtypes;
            this.outputShapes = outputShapes;
            this.allOutputBuffers = allOutputBuffers;
        }
    }

    private final Map<String, LoadedModel> models = new HashMap<>();
    private final int modelStepCount;
    private String acceleratorUsed = "cpu";
    private int activeThreads = 1;

    LiteRtRunner(Context context, Project project) {
        super(context, project);
        int count = 0;
        for (Map<String, Object> step : project.parsedSteps) {
            if ("litert".equals(step.get("kind"))) {
                count++;
            }
        }
        modelStepCount = count;
    }

    @Override
    void ensureLoaded() throws IOException {
        if (modelStepCount == 0) {
            throw new IOException("The LiteRT project has no litert model step.");
        }
        for (Map<String, Object> step : project.parsedSteps) {
            if ("litert".equals(step.get("kind"))) {
                loadModel(step);
            }
        }
    }

    @SuppressWarnings({"unchecked", "deprecation"})
    private Interpreter createInterpreterWithFallback(MappedByteBuffer mapped, RuntimeConfig config) {
        if ("nnapi".equals(config.accelerator)) {
            try {
                Interpreter.Options nnapiOpts = new Interpreter.Options().setNumThreads(activeThreads);
                nnapiOpts.setUseNNAPI(true);
                Interpreter candidate = new Interpreter(mapped, nnapiOpts);
                candidate.allocateTensors();
                acceleratorUsed = "nnapi";
                return candidate;
            } catch (RuntimeException ignored) {
                // Fall back to CPU when NNAPI delegation fails for this model or SoC.
            }
        }
        Interpreter candidate = new Interpreter(mapped, new Interpreter.Options().setNumThreads(activeThreads));
        candidate.allocateTensors();
        acceleratorUsed = "nnapi".equals(config.accelerator) ? "cpu (nnapi fallback)" : "cpu";
        return candidate;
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
        try (FileInputStream stream = new FileInputStream(modelFile)) {
            MappedByteBuffer mapped = stream.getChannel().map(FileChannel.MapMode.READ_ONLY, 0, modelFile.length());
            Interpreter candidate = createInterpreterWithFallback(mapped, config);
            boolean kept = false;
            try {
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

                int[] inputIndices = new int[inSpecs.size()];
                TensorValue.DType[] inputDtypes = new TensorValue.DType[inSpecs.size()];
                int[][] inputShapes = new int[inSpecs.size()][];
                ByteBuffer[] inputBuffers = new ByteBuffer[inSpecs.size()];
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

                int[] outputIndices = new int[outSpecs.size()];
                TensorValue.DType[] outputDtypes = new TensorValue.DType[outSpecs.size()];
                int[][] outputShapes = new int[outSpecs.size()][];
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

                Map<Integer, ByteBuffer> allOutputBuffers = new HashMap<>();
                for (int i = 0; i < candidate.getOutputTensorCount(); i++) {
                    allOutputBuffers.put(i, ByteBuffer.allocateDirect(candidate.getOutputTensor(i).numBytes())
                            .order(ByteOrder.nativeOrder()));
                }
                models.put(stepName, new LoadedModel(
                        candidate, inputIndices, inputDtypes, inputShapes, inputBuffers,
                        outputIndices, outputDtypes, outputShapes, allOutputBuffers));
                kept = true;
            } finally {
                if (!kept) {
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
        String stepName = (String) step.get("name");
        if (!models.containsKey(stepName)) {
            progress.load("Loading model", () -> loadModel(step));
        }
        LoadedModel model = models.get(stepName);
        progress.accept("Running prediction");
        Object[] runInputs = new Object[model.interpreter.getInputTensorCount()];
        for (int i = 0; i < model.inputIndices.length; i++) {
            TensorValue tv = TensorValue.coerceInput(arguments.get("in_" + i), model.inputDtypes[i], model.inputShapes[i]);
            ByteBuffer buf = model.inputBuffers[i];
            buf.clear();
            writeBuffer(tv, buf);
            buf.rewind();
            runInputs[model.inputIndices[i]] = buf;
        }
        Map<Integer, Object> runOutputs = new HashMap<>();
        for (Map.Entry<Integer, ByteBuffer> entry : model.allOutputBuffers.entrySet()) {
            entry.getValue().clear();
            runOutputs.put(entry.getKey(), entry.getValue());
        }
        model.interpreter.runForMultipleInputsOutputs(runInputs, runOutputs);
        Object[] results = new Object[model.outputIndices.length];
        for (int i = 0; i < model.outputIndices.length; i++) {
            ByteBuffer buf = model.allOutputBuffers.get(model.outputIndices[i]);
            buf.rewind();
            results[i] = readBuffer(model.outputDtypes[i], model.outputShapes[i], buf);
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
            model.interpreter.close();
        }
        models.clear();
    }
}
