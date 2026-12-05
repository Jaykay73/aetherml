package dev.aether.mobile;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Base64;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Desktop JVM parity test comparing Java NativeOps against Python aether.native_ops vectors. */
public final class NativeOpsParityTest {
    @SuppressWarnings("unchecked")
    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args[0]);
        Map<String, Object> vectors = StrictJson.parseObject(Files.readString(dir.resolve("vectors.json")));

        // 1. ImagePreprocess parity across RGB/grayscale, bilinear/nearest, NHWC/NCHW, float32/uint8/int8.
        List<Object> imageCases = (List<Object>) vectors.get("images");
        for (Object item : imageCases) {
            Map<String, Object> c = (Map<String, Object>) item;
            int srcW = ((Number) c.get("src_w")).intValue();
            int srcH = ((Number) c.get("src_h")).intValue();
            List<Object> argbList = (List<Object>) c.get("argb");
            int[] argb = new int[argbList.size()];
            for (int i = 0; i < argb.length; i++) {
                argb[i] = ((Number) argbList.get(i)).intValue();
            }
            Map<String, Object> step = (Map<String, Object>) c.get("step");
            TensorValue actual = NativeOps.preprocessPixels(argb, srcW, srcH, step);
            List<Object> expectedFlat = (List<Object>) c.get("expected_flat");
            double[] actualDoubles = actual.asDoubles();
            if (actualDoubles.length != expectedFlat.size()) {
                throw new AssertionError("Image length mismatch for " + c.get("name"));
            }
            double tol = "float32".equals(actual.dtype.wire) ? 1e-4 : 0.0;
            for (int i = 0; i < actualDoubles.length; i++) {
                double exp = ((Number) expectedFlat.get(i)).doubleValue();
                if (Math.abs(actualDoubles[i] - exp) > tol) {
                    throw new AssertionError("Pixel mismatch in " + c.get("name") + " at " + i
                            + ": expected " + exp + ", got " + actualDoubles[i]);
                }
            }
        }

        // 2. TabularFeatures parity.
        Map<String, Object> tfCase = (Map<String, Object>) vectors.get("tabular_features");
        Object[] tfOut = NativeOps.tabularFeatures((Map<String, Object>) tfCase.get("step"),
                (Map<String, Object>) tfCase.get("args"));
        double[] tfActual = ((TensorValue) tfOut[0]).asDoubles();
        List<Object> tfExp = (List<Object>) tfCase.get("expected");
        for (int i = 0; i < tfExp.size(); i++) {
            assertClose(tfActual[i], ((Number) tfExp.get(i)).doubleValue(), 1e-5, "tabular_features");
        }

        // 3. AffineValues parity.
        Map<String, Object> affCase = (Map<String, Object>) vectors.get("affine_values");
        Object[] affOut = NativeOps.affineValues((Map<String, Object>) affCase.get("step"),
                (Map<String, Object>) affCase.get("args"));
        List<Object> affExp = (List<Object>) affCase.get("expected");
        for (int i = 0; i < affExp.size(); i++) {
            assertClose(((Number) affOut[i]).doubleValue(), ((Number) affExp.get(i)).doubleValue(), 1e-9, "affine_values");
        }

        // 4. MathTransform parity.
        Map<String, Object> mathCase = (Map<String, Object>) vectors.get("math_transform");
        Object[] mathOut = NativeOps.mathTransform((Map<String, Object>) mathCase.get("step"),
                (Map<String, Object>) mathCase.get("args"));
        List<Object> mathExp = (List<Object>) mathCase.get("expected");
        for (int i = 0; i < mathExp.size(); i++) {
            assertClose(((Number) mathOut[i]).doubleValue(), ((Number) mathExp.get(i)).doubleValue(), 1e-9, "math_transform");
        }

        // 5. OneHotEncode parity.
        List<Object> ohCases = (List<Object>) vectors.get("one_hot");
        for (Object item : ohCases) {
            Map<String, Object> ohCase = (Map<String, Object>) item;
            Object[] ohOut = NativeOps.oneHotEncode((Map<String, Object>) ohCase.get("step"),
                    (Map<String, Object>) ohCase.get("args"));
            List<Object> ohExp = (List<Object>) ohCase.get("expected");
            for (int i = 0; i < ohExp.size(); i++) {
                assertClose(((Number) ohOut[i]).doubleValue(), ((Number) ohExp.get(i)).doubleValue(), 0.0, "one_hot");
            }
        }

        // 6. Classify parity (softmax + raw + ties).
        List<Object> clsCases = (List<Object>) vectors.get("classify");
        for (Object item : clsCases) {
            Map<String, Object> clsCase = (Map<String, Object>) item;
            List<Object> logitsObj = (List<Object>) clsCase.get("logits");
            float[] logits = new float[logitsObj.size()];
            for (int i = 0; i < logits.length; i++) logits[i] = ((Number) logitsObj.get(i)).floatValue();
            Map<String, Object> argsMap = new HashMap<>();
            argsMap.put("value", TensorValue.ofFloats(new int[] {1, logits.length}, logits));
            Object[] clsOut = NativeOps.classify((Map<String, Object>) clsCase.get("step"), argsMap);
            if (!clsCase.get("expected_label").equals(clsOut[0])) {
                throw new AssertionError("Classify label mismatch: expected " + clsCase.get("expected_label")
                        + ", got " + clsOut[0]);
            }
            if (clsOut.length > 1) {
                List<Double> actualScores = (List<Double>) clsOut[1];
                List<Object> expScores = (List<Object>) clsCase.get("expected_scores");
                for (int i = 0; i < expScores.size(); i++) {
                    assertClose(actualScores.get(i), ((Number) expScores.get(i)).doubleValue(), 1e-6, "classify_scores");
                }
            }
        }

        // 7. ExtractScalar parity.
        Map<String, Object> exCase = (Map<String, Object>) vectors.get("extract_scalar");
        List<Object> exArrObj = (List<Object>) exCase.get("tensor");
        float[] exArr = new float[exArrObj.size()];
        for (int i = 0; i < exArr.length; i++) exArr[i] = ((Number) exArrObj.get(i)).floatValue();
        Map<String, Object> exArgs = Map.of("value", TensorValue.ofFloats(new int[] {1, exArr.length}, exArr));
        Object[] exOut = NativeOps.extractScalar((Map<String, Object>) exCase.get("step"), exArgs);
        assertClose(((Number) exOut[0]).doubleValue(), ((Number) exCase.get("expected")).doubleValue(), 1e-5, "extract_scalar");

        // 8. DetectBoxes parity (score_class xyxy + class_scores cxcywh NMS).
        List<Object> boxCases = (List<Object>) vectors.get("detect_boxes");
        for (Object item : boxCases) {
            Map<String, Object> bc = (Map<String, Object>) item;
            List<Object> flatObj = (List<Object>) bc.get("tensor");
            List<Object> shapeObj = (List<Object>) bc.get("shape");
            float[] flat = new float[flatObj.size()];
            for (int i = 0; i < flat.length; i++) flat[i] = ((Number) flatObj.get(i)).floatValue();
            int[] shape = new int[shapeObj.size()];
            for (int i = 0; i < shape.length; i++) shape[i] = ((Number) shapeObj.get(i)).intValue();
            Object[] boxOut = NativeOps.detectBoxes(
                    (Map<String, Object>) bc.get("step"),
                    Map.of("value", TensorValue.ofFloats(shape, flat)));
            List<Map<String, Object>> actualBoxes = (List<Map<String, Object>>) boxOut[0];
            List<Object> expectedBoxes = (List<Object>) bc.get("expected");
            if (actualBoxes.size() != expectedBoxes.size()) {
                throw new AssertionError("DetectBoxes count mismatch in " + bc.get("name")
                        + ": expected " + expectedBoxes.size() + ", got " + actualBoxes.size());
            }
            for (int i = 0; i < expectedBoxes.size(); i++) {
                Map<String, Object> exp = (Map<String, Object>) expectedBoxes.get(i);
                Map<String, Object> act = actualBoxes.get(i);
                if (!exp.get("label").equals(act.get("label"))) {
                    throw new AssertionError("DetectBoxes label mismatch in " + bc.get("name"));
                }
                assertClose(((Number) act.get("score")).doubleValue(), ((Number) exp.get("score")).doubleValue(), 1e-5, "box_score");
                List<Object> ec = (List<Object>) exp.get("box");
                List<Object> ac = (List<Object>) act.get("box");
                for (int c = 0; c < 4; c++) {
                    assertClose(((Number) ac.get(c)).doubleValue(), ((Number) ec.get(c)).doubleValue(), 1e-4, "box_coord");
                }
            }
        }

        // 9. TextTokenize parity (wordpiece + punctuation + attention mask, whitespace).
        List<Object> tokCases = (List<Object>) vectors.get("text_tokenize");
        for (Object item : tokCases) {
            Map<String, Object> tc = (Map<String, Object>) item;
            Object[] tokOut = NativeOps.textTokenize(
                    (Map<String, Object>) tc.get("step"),
                    (Map<String, Object>) tc.get("args"));
            double[] actIds = ((TensorValue) tokOut[0]).asDoubles();
            List<Object> expIds = (List<Object>) tc.get("expected_ids");
            if (actIds.length != expIds.size()) {
                throw new AssertionError("TextTokenize length mismatch in " + tc.get("name"));
            }
            for (int i = 0; i < expIds.size(); i++) {
                assertClose(actIds[i], ((Number) expIds.get(i)).doubleValue(), 0.0, "tok_id");
            }
            if (tc.containsKey("expected_mask")) {
                double[] actMask = ((TensorValue) tokOut[1]).asDoubles();
                List<Object> expMask = (List<Object>) tc.get("expected_mask");
                for (int i = 0; i < expMask.size(); i++) {
                    assertClose(actMask[i], ((Number) expMask.get(i)).doubleValue(), 0.0, "tok_mask");
                }
            }
        }

        // 10. AudioPreprocess parity (PCM16 WAV -> mel/linear spectrogram).
        List<Object> audioCases = (List<Object>) vectors.get("audio_preprocess");
        for (Object item : audioCases) {
            Map<String, Object> ac = (Map<String, Object>) item;
            byte[] wavBytes = Base64.getDecoder().decode((String) ac.get("wav_b64"));
            TensorValue actualAudio = NativeOps.audioPreprocessBytes(wavBytes, (Map<String, Object>) ac.get("step"));
            double[] actSpec = actualAudio.asDoubles();
            List<Object> expSpec = (List<Object>) ac.get("expected_flat");
            if (actSpec.length != expSpec.size()) {
                throw new AssertionError("AudioPreprocess length mismatch in " + ac.get("name")
                        + ": expected " + expSpec.size() + ", got " + actSpec.length);
            }
            for (int i = 0; i < expSpec.size(); i++) {
                assertClose(actSpec[i], ((Number) expSpec.get(i)).doubleValue(), 1e-4, "audio_" + ac.get("name"));
            }
        }
    }

    private static void assertClose(double actual, double expected, double tol, String label) {
        if (Math.abs(actual - expected) > tol) {
            throw new AssertionError(label + " mismatch: expected " + expected + ", got " + actual);
        }
    }
}
