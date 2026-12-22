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
            Object[] imgOut = NativeOps.preprocessPixelsWithMeta(argb, srcW, srcH, step);
            TensorValue actual = (TensorValue) imgOut[0];
            if (c.containsKey("expected_meta")) {
                double[] actMeta = ((TensorValue) imgOut[1]).asDoubles();
                List<Object> expMeta = (List<Object>) c.get("expected_meta");
                for (int i = 0; i < expMeta.size(); i++) {
                    assertClose(actMeta[i], ((Number) expMeta.get(i)).doubleValue(), 1e-4, "img_meta_" + c.get("name"));
                }
            }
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

        // 11. CombineValues parity.
        Map<String, Object> combCase = (Map<String, Object>) vectors.get("combine_values");
        Object[] combOut = NativeOps.combineValues((Map<String, Object>) combCase.get("step"), (Map<String, Object>) combCase.get("args"));
        List<Object> combExp = (List<Object>) combCase.get("expected");
        for (int i = 0; i < combExp.size(); i++) {
            assertClose(((Number) combOut[i]).doubleValue(), ((Number) combExp.get(i)).doubleValue(), 1e-9, "combine_values");
        }

        // 12. OrdinalEncode parity.
        for (Object item : (List<Object>) vectors.get("ordinal_encode")) {
            Map<String, Object> oc = (Map<String, Object>) item;
            Object[] oo = NativeOps.ordinalEncode((Map<String, Object>) oc.get("step"), (Map<String, Object>) oc.get("args"));
            assertClose(((Number) oo[0]).doubleValue(), ((Number) oc.get("expected")).doubleValue(), 0.0, "ordinal_encode");
        }

        // 13. Quantize & Dequantize parity.
        Map<String, Object> qCase = (Map<String, Object>) vectors.get("quantize");
        List<Object> qInObj = (List<Object>) qCase.get("tensor");
        float[] qIn = new float[qInObj.size()];
        for (int i = 0; i < qIn.length; i++) qIn[i] = ((Number) qInObj.get(i)).floatValue();
        Object[] qOut = NativeOps.quantize((Map<String, Object>) qCase.get("step"),
                Map.of("value", TensorValue.ofFloats(new int[] {1, qIn.length}, qIn)));
        double[] qActual = ((TensorValue) qOut[0]).asDoubles();
        List<Object> qExp = (List<Object>) qCase.get("expected");
        for (int i = 0; i < qExp.size(); i++) {
            assertClose(qActual[i], ((Number) qExp.get(i)).doubleValue(), 0.0, "quantize");
        }

        Map<String, Object> dqCase = (Map<String, Object>) vectors.get("dequantize");
        List<Object> dqInObj = (List<Object>) dqCase.get("tensor");
        byte[] dqIn = new byte[dqInObj.size()];
        for (int i = 0; i < dqIn.length; i++) dqIn[i] = (byte) ((Number) dqInObj.get(i)).intValue();
        Object[] dqOut = NativeOps.dequantize((Map<String, Object>) dqCase.get("step"),
                Map.of("value", TensorValue.ofBytes(TensorValue.DType.UINT8, new int[] {1, dqIn.length}, dqIn)));
        double[] dqActual = ((TensorValue) dqOut[0]).asDoubles();
        List<Object> dqExp = (List<Object>) dqCase.get("expected");
        for (int i = 0; i < dqExp.size(); i++) {
            assertClose(dqActual[i], ((Number) dqExp.get(i)).doubleValue(), 1e-5, "dequantize");
        }

        // 14. TextTokenize BPE parity.
        Map<String, Object> bpeCase = (Map<String, Object>) vectors.get("text_tokenize_bpe");
        Object[] bpeOut = NativeOps.textTokenize((Map<String, Object>) bpeCase.get("step"), (Map<String, Object>) bpeCase.get("args"));
        double[] bpeIds = ((TensorValue) bpeOut[0]).asDoubles();
        List<Object> bpeExp = (List<Object>) bpeCase.get("expected_ids");
        for (int i = 0; i < bpeExp.size(); i++) {
            assertClose(bpeIds[i], ((Number) bpeExp.get(i)).doubleValue(), 0.0, "text_tokenize_bpe");
        }

        // 15. SegmentMask parity.
        Map<String, Object> segCase = (Map<String, Object>) vectors.get("segment_mask");
        TensorValue segTensor = makeFloatTensor(segCase);
        Object[] segOut = NativeOps.segmentMask((Map<String, Object>) segCase.get("step"), Map.of("value", segTensor));
        Map<String, Object> segMap = (Map<String, Object>) segOut[0];
        List<Object> actRle = (List<Object>) segMap.get("rle");
        List<Object> expRle = (List<Object>) segCase.get("expected_rle");
        if (actRle.size() != expRle.size()) {
            throw new AssertionError("SegmentMask RLE length mismatch");
        }
        for (int i = 0; i < expRle.size(); i++) {
            assertClose(((Number) actRle.get(i)).doubleValue(), ((Number) expRle.get(i)).doubleValue(), 0.0, "segment_mask_rle");
        }

        // 16. DetectKeypoints parity.
        Map<String, Object> kpCase = (Map<String, Object>) vectors.get("detect_keypoints");
        Object[] kpOut = NativeOps.detectKeypoints((Map<String, Object>) kpCase.get("step"), Map.of("value", makeFloatTensor(kpCase)));
        List<Map<String, Object>> actPts = (List<Map<String, Object>>) ((Map<String, Object>) kpOut[0]).get("points");
        List<Object> expPts = (List<Object>) ((Map<String, Object>) kpCase.get("expected")).get("points");
        for (int i = 0; i < expPts.size(); i++) {
            Map<String, Object> ep = (Map<String, Object>) expPts.get(i);
            Map<String, Object> ap = actPts.get(i);
            assertClose(((Number) ap.get("x")).doubleValue(), ((Number) ep.get("x")).doubleValue(), 1e-5, "kp_x");
            assertClose(((Number) ap.get("y")).doubleValue(), ((Number) ep.get("y")).doubleValue(), 1e-5, "kp_y");
            assertClose(((Number) ap.get("score")).doubleValue(), ((Number) ep.get("score")).doubleValue(), 1e-5, "kp_score");
            if (!ep.get("visible").equals(ap.get("visible"))) {
                throw new AssertionError("DetectKeypoints visibility mismatch");
            }
        }

        // 17. DetectBoxes un-letterbox parity.
        Map<String, Object> lbBoxCase = (Map<String, Object>) vectors.get("detect_boxes_letterbox");
        List<Object> metaList = (List<Object>) lbBoxCase.get("meta");
        float[] metaArr = new float[metaList.size()];
        for (int i = 0; i < metaArr.length; i++) metaArr[i] = ((Number) metaList.get(i)).floatValue();
        Map<String, Object> lbArgs = new HashMap<>();
        lbArgs.put("value", makeFloatTensor(lbBoxCase));
        lbArgs.put("image_meta", TensorValue.ofFloats(new int[] {8}, metaArr));
        Object[] lbOut = NativeOps.detectBoxes((Map<String, Object>) lbBoxCase.get("step"), lbArgs);
        List<Map<String, Object>> lbAct = (List<Map<String, Object>>) lbOut[0];
        List<Object> lbExp = (List<Object>) lbBoxCase.get("expected");
        List<Object> ec = (List<Object>) ((Map<String, Object>) lbExp.get(0)).get("box");
        List<Object> ac = (List<Object>) lbAct.get(0).get("box");
        for (int c = 0; c < 4; c++) {
            assertClose(((Number) ac.get(c)).doubleValue(), ((Number) ec.get(c)).doubleValue(), 1e-4, "box_letterbox");
        }

        // 18. CTCDecode parity.
        Map<String, Object> ctcCase = (Map<String, Object>) vectors.get("ctc_decode");
        Object[] ctcOut = NativeOps.ctcDecode((Map<String, Object>) ctcCase.get("step"), Map.of("value", makeFloatTensor(ctcCase)));
        if (!ctcCase.get("expected").equals(ctcOut[0])) {
            throw new AssertionError("CTCDecode mismatch: expected " + ctcCase.get("expected") + ", got " + ctcOut[0]);
        }

        // 19. TokenClassify parity.
        Map<String, Object> tcCase = (Map<String, Object>) vectors.get("token_classify");
        Map<String, Object> tcArgs = new HashMap<>();
        tcArgs.put("value", makeFloatTensor(tcCase));
        tcArgs.put("text", tcCase.get("text"));
        Object[] tcOut = NativeOps.tokenClassify((Map<String, Object>) tcCase.get("step"), tcArgs);
        List<Map<String, Object>> tcAct = (List<Map<String, Object>>) tcOut[0];
        List<Object> tcExp = (List<Object>) tcCase.get("expected");
        if (tcAct.size() != tcExp.size()) {
            throw new AssertionError("TokenClassify count mismatch");
        }
        for (int i = 0; i < tcExp.size(); i++) {
            Map<String, Object> et = (Map<String, Object>) tcExp.get(i);
            Map<String, Object> at = tcAct.get(i);
            if (!et.get("token").equals(at.get("token")) || !et.get("label").equals(at.get("label"))) {
                throw new AssertionError("TokenClassify mismatch at " + i);
            }
            assertClose(((Number) at.get("score")).doubleValue(), ((Number) et.get("score")).doubleValue(), 1e-5, "tc_score");
        }
    }

    @SuppressWarnings("unchecked")
    private static TensorValue makeFloatTensor(Map<String, Object> spec) {
        List<Object> flatObj = (List<Object>) spec.get("tensor");
        List<Object> shapeObj = (List<Object>) spec.get("shape");
        float[] flat = new float[flatObj.size()];
        for (int i = 0; i < flat.length; i++) flat[i] = ((Number) flatObj.get(i)).floatValue();
        int[] shape = new int[shapeObj.size()];
        for (int i = 0; i < shape.length; i++) shape[i] = ((Number) shapeObj.get(i)).intValue();
        return TensorValue.ofFloats(shape, flat);
    }

    private static void assertClose(double actual, double expected, double tol, String label) {
        if (Math.abs(actual - expected) > tol) {
            throw new AssertionError(label + " mismatch: expected " + expected + ", got " + actual);
        }
    }
}
