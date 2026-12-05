package dev.aether.mobile;

import java.nio.file.Files;
import java.nio.file.Path;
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
    }

    private static void assertClose(double actual, double expected, double tol, String label) {
        if (Math.abs(actual - expected) > tol) {
            throw new AssertionError(label + " mismatch: expected " + expected + ", got " + actual);
        }
    }
}
