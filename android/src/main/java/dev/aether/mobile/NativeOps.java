package dev.aether.mobile;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** Pure-Java implementations of registered Aether 0.8 pre/postprocessing operations. */
final class NativeOps {
    private static final double MAX_NUMBER = 1e12;
    private static final int MAX_AUDIO_BYTES = 32 * 1024 * 1024;
    private static final String ASCII_PUNCT = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

    private NativeOps() {}

    @SuppressWarnings("unchecked")
    static TensorValue preprocessPixels(int[] argb, int srcW, int srcH, Map<String, Object> step) {
        if (srcW < 1 || srcH < 1 || (long) srcW * srcH > CompatibilityChecker.MAX_IMAGE_PIXELS
                || argb.length != srcW * srcH) {
            throw new IllegalArgumentException("Choose an image of 12 megapixels or less.");
        }
        List<Object> size = (List<Object>) step.get("size");
        int dstH = ((Number) size.get(0)).intValue();
        int dstW = ((Number) size.get(1)).intValue();
        boolean grayscale = "grayscale".equals(step.get("color"));
        boolean nearest = "nearest".equals(step.get("resize"));
        boolean nchw = "NCHW".equals(step.get("layout"));
        float scale = ((Number) step.get("scale")).floatValue();
        TensorValue.DType dtype = TensorValue.DType.fromWire((String) step.get("dtype"));
        int channels = grayscale ? 1 : 3;

        float[] mean = null;
        float[] std = null;
        if (step.containsKey("mean") && step.containsKey("std")) {
            List<Object> meanList = (List<Object>) step.get("mean");
            List<Object> stdList = (List<Object>) step.get("std");
            mean = new float[channels];
            std = new float[channels];
            for (int c = 0; c < channels; c++) {
                mean[c] = ((Number) meanList.get(c)).floatValue();
                std[c] = ((Number) stdList.get(c)).floatValue();
            }
        }

        int total = dstH * dstW * channels;
        float[] resized = new float[total];
        if (nearest) {
            float yRatio = (float) srcH / (float) dstH;
            float xRatio = (float) srcW / (float) dstW;
            int[] xs = new int[dstW];
            for (int x = 0; x < dstW; x++) {
                int ix = (int) Math.floor((x + 0.5f) * xRatio);
                xs[x] = Math.max(0, Math.min(srcW - 1, ix));
            }
            for (int y = 0; y < dstH; y++) {
                int iy = Math.max(0, Math.min(srcH - 1, (int) Math.floor((y + 0.5f) * yRatio)));
                int rowSrc = iy * srcW;
                int rowDst = y * dstW;
                for (int x = 0; x < dstW; x++) {
                    int p = argb[rowSrc + xs[x]];
                    int dBase = (rowDst + x) * channels;
                    if (grayscale) {
                        resized[dBase] = pixelLuma(p);
                    } else {
                        resized[dBase] = (p >> 16) & 0xff;
                        resized[dBase + 1] = (p >> 8) & 0xff;
                        resized[dBase + 2] = p & 0xff;
                    }
                }
            }
        } else {
            float yRatio = (float) srcH / (float) dstH;
            float xRatio = (float) srcW / (float) dstW;
            int[] x0s = new int[dstW];
            int[] x1s = new int[dstW];
            float[] fxs = new float[dstW];
            for (int x = 0; x < dstW; x++) {
                float sx = Math.max(0.0f, Math.min((float) (srcW - 1), (x + 0.5f) * xRatio - 0.5f));
                int x0 = (int) Math.floor(sx);
                x0s[x] = x0;
                x1s[x] = Math.min(x0 + 1, srcW - 1);
                fxs[x] = sx - (float) x0;
            }
            for (int y = 0; y < dstH; y++) {
                float sy = Math.max(0.0f, Math.min((float) (srcH - 1), (y + 0.5f) * yRatio - 0.5f));
                int y0 = (int) Math.floor(sy);
                int y1 = Math.min(y0 + 1, srcH - 1);
                float fy = sy - (float) y0;
                float oneMinusFy = 1.0f - fy;
                int row0 = y0 * srcW;
                int row1 = y1 * srcW;
                int rowDst = y * dstW;
                for (int x = 0; x < dstW; x++) {
                    float fx = fxs[x];
                    float oneMinusFx = 1.0f - fx;
                    int p00 = argb[row0 + x0s[x]];
                    int p01 = argb[row0 + x1s[x]];
                    int p10 = argb[row1 + x0s[x]];
                    int p11 = argb[row1 + x1s[x]];
                    int dBase = (rowDst + x) * channels;
                    if (grayscale) {
                        float top = pixelLuma(p00) * oneMinusFx + pixelLuma(p01) * fx;
                        float bot = pixelLuma(p10) * oneMinusFx + pixelLuma(p11) * fx;
                        resized[dBase] = top * oneMinusFy + bot * fy;
                    } else {
                        for (int c = 0; c < 3; c++) {
                            int shift = (2 - c) * 8;
                            float v00 = (p00 >> shift) & 0xff;
                            float v01 = (p01 >> shift) & 0xff;
                            float v10 = (p10 >> shift) & 0xff;
                            float v11 = (p11 >> shift) & 0xff;
                            float top = v00 * oneMinusFx + v01 * fx;
                            float bot = v10 * oneMinusFx + v11 * fx;
                            resized[dBase + c] = top * oneMinusFy + bot * fy;
                        }
                    }
                }
            }
        }

        if (scale != 1.0f) {
            for (int i = 0; i < total; i++) {
                resized[i] *= scale;
            }
        }
        if (mean != null) {
            for (int i = 0; i < dstH * dstW; i++) {
                int base = i * channels;
                for (int c = 0; c < channels; c++) {
                    resized[base + c] = (resized[base + c] - mean[c]) / std[c];
                }
            }
        }

        int[] shape = nchw ? new int[] {1, channels, dstH, dstW} : new int[] {1, dstH, dstW, channels};
        int hw = dstH * dstW;
        if (dtype == TensorValue.DType.FLOAT32) {
            if (!nchw) {
                return TensorValue.ofFloats(shape, resized);
            }
            float[] transposed = new float[total];
            for (int p = 0; p < hw; p++) {
                int base = p * channels;
                for (int c = 0; c < channels; c++) {
                    transposed[c * hw + p] = resized[base + c];
                }
            }
            return TensorValue.ofFloats(shape, transposed);
        }
        byte[] quantized = new byte[total];
        int minVal = dtype == TensorValue.DType.UINT8 ? 0 : -128;
        int maxVal = dtype == TensorValue.DType.UINT8 ? 255 : 127;
        for (int p = 0; p < hw; p++) {
            int base = p * channels;
            for (int c = 0; c < channels; c++) {
                int q = Math.max(minVal, Math.min(maxVal, (int) Math.floor(resized[base + c] + 0.5f)));
                int dstIndex = nchw ? (c * hw + p) : (base + c);
                quantized[dstIndex] = (byte) q;
            }
        }
        return TensorValue.ofBytes(dtype, shape, quantized);
    }

    @SuppressWarnings("unchecked")
    static Object[] tabularFeatures(Map<String, Object> step, Map<String, Object> args) {
        List<Object> order = (List<Object>) step.get("order");
        String dtypeWire = (String) step.get("dtype");
        int rank = ((Number) step.get("rank")).intValue();
        int n = order.size();
        int[] shape = rank == 2 ? new int[] {1, n} : new int[] {n};
        if ("float32".equals(dtypeWire)) {
            float[] data = new float[n];
            for (int i = 0; i < n; i++) {
                data[i] = (float) scalarNumber(args.get(order.get(i)));
            }
            return new Object[] {TensorValue.ofFloats(shape, data)};
        } else if ("int32".equals(dtypeWire)) {
            int[] data = new int[n];
            for (int i = 0; i < n; i++) {
                long v = scalarInteger(args.get(order.get(i)));
                if (v < Integer.MIN_VALUE || v > Integer.MAX_VALUE) {
                    throw new IllegalArgumentException("Integer feature out of 32-bit range.");
                }
                data[i] = (int) v;
            }
            return new Object[] {TensorValue.ofInts(shape, data)};
        } else {
            long[] data = new long[n];
            for (int i = 0; i < n; i++) {
                data[i] = scalarInteger(args.get(order.get(i)));
            }
            return new Object[] {TensorValue.ofLongs(shape, data)};
        }
    }

    @SuppressWarnings("unchecked")
    static Object[] affineValues(Map<String, Object> step, Map<String, Object> args) {
        List<Object> outputs = (List<Object>) step.get("outputs");
        Map<String, Object> rules = (Map<String, Object>) step.get("rules");
        Object[] result = new Object[outputs.size()];
        for (int i = 0; i < outputs.size(); i++) {
            String key = (String) outputs.get(i);
            List<Object> pair = (List<Object>) rules.get(key);
            double x = scalarNumber(args.get(key));
            double scale = ((Number) pair.get(0)).doubleValue();
            double offset = ((Number) pair.get(1)).doubleValue();
            result[i] = checkFinite(x * scale + offset);
        }
        return result;
    }

    @SuppressWarnings("unchecked")
    static Object[] mathTransform(Map<String, Object> step, Map<String, Object> args) {
        List<Object> outputs = (List<Object>) step.get("outputs");
        Map<String, Object> rules = (Map<String, Object>) step.get("rules");
        Object[] result = new Object[outputs.size()];
        for (int i = 0; i < outputs.size(); i++) {
            String key = (String) outputs.get(i);
            List<Object> rule = (List<Object>) rules.get(key);
            double x = scalarNumber(args.get(key));
            String op = (String) rule.get(0);
            double out;
            switch (op) {
                case "log":
                    if (x <= 0) throw new IllegalArgumentException("Input for log must be positive.");
                    out = Math.log(x);
                    break;
                case "log1p":
                    if (x <= -1) throw new IllegalArgumentException("Input for log1p must be greater than -1.");
                    out = Math.log1p(x);
                    break;
                case "sqrt":
                    if (x < 0) throw new IllegalArgumentException("Input for sqrt must be nonnegative.");
                    out = Math.sqrt(x);
                    break;
                case "abs":
                    out = Math.abs(x);
                    break;
                case "clip":
                    double min = ((Number) rule.get(1)).doubleValue();
                    double max = ((Number) rule.get(2)).doubleValue();
                    out = Math.min(Math.max(x, min), max);
                    break;
                default:
                    throw new IllegalArgumentException("Unsupported math_transform operation: " + op);
            }
            result[i] = checkFinite(out);
        }
        return result;
    }

    @SuppressWarnings("unchecked")
    static Object[] oneHotEncode(Map<String, Object> step, Map<String, Object> args) {
        List<Object> choices = (List<Object>) step.get("choices");
        List<Object> outputs = (List<Object>) step.get("outputs");
        String value = String.valueOf(args.get("value"));
        if (!choices.contains(value)) {
            throw new IllegalArgumentException("Choice value outside declared options.");
        }
        int offset = outputs.size() == choices.size() ? 0 : 1;
        Object[] result = new Object[outputs.size()];
        for (int i = 0; i < outputs.size(); i++) {
            result[i] = value.equals(choices.get(i + offset)) ? 1.0 : 0.0;
        }
        return result;
    }

    @SuppressWarnings("unchecked")
    static Object[] classify(Map<String, Object> step, Map<String, Object> args) {
        List<Object> labels = (List<Object>) step.get("labels");
        List<Object> outputs = (List<Object>) step.get("outputs");
        boolean softmax = Boolean.TRUE.equals(step.get("softmax"));
        TensorValue tensor = (TensorValue) args.get("value");
        if (tensor.shape.length == 2 && tensor.shape[0] != 1) {
            throw new IllegalArgumentException("Classify expects batch size 1.");
        }
        if (tensor.shape.length != 1 && tensor.shape.length != 2) {
            throw new IllegalArgumentException("Classify expects a 1D vector or [1, C] tensor.");
        }
        double[] raw = tensor.asDoubles();
        if (raw.length != labels.size()) {
            throw new IllegalArgumentException("Classify expected " + labels.size() + " scores, got " + raw.length);
        }
        double peak = Double.NEGATIVE_INFINITY;
        for (double v : raw) {
            if (!Double.isFinite(v)) {
                throw new IllegalArgumentException("Model output contains non-finite scores.");
            }
            if (v > peak) peak = v;
        }
        double[] scores = new double[raw.length];
        if (softmax) {
            double sum = 0.0;
            for (int i = 0; i < raw.length; i++) {
                scores[i] = Math.exp(raw[i] - peak);
                sum += scores[i];
            }
            for (int i = 0; i < raw.length; i++) {
                scores[i] /= sum;
            }
        } else {
            System.arraycopy(raw, 0, scores, 0, raw.length);
        }
        int best = 0;
        for (int i = 1; i < scores.length; i++) {
            if (scores[i] > scores[best]) {
                best = i;
            }
        }
        String winner = (String) labels.get(best);
        if (outputs.size() == 1) {
            return new Object[] {winner};
        }
        List<Double> scoreList = new ArrayList<>(scores.length);
        for (double s : scores) {
            scoreList.add(s);
        }
        return new Object[] {winner, scoreList};
    }

    static Object[] extractScalar(Map<String, Object> step, Map<String, Object> args) {
        int index = ((Number) step.get("index")).intValue();
        Object raw = args.get("value");
        if (raw instanceof TensorValue) {
            return new Object[] {((TensorValue) raw).scalarAt(index)};
        }
        if (index != 0) {
            throw new IllegalArgumentException("Scalar index out of range.");
        }
        return new Object[] {raw};
    }

    private static final class BoxCandidate {
        final double score;
        final int classId;
        final double x1, y1, x2, y2;
        final int order;

        BoxCandidate(double score, int classId, double x1, double y1, double x2, double y2, int order) {
            this.score = score;
            this.classId = classId;
            this.x1 = x1;
            this.y1 = y1;
            this.x2 = x2;
            this.y2 = y2;
            this.order = order;
        }
    }

    private static double boxIou(BoxCandidate a, BoxCandidate b) {
        double ix1 = Math.max(a.x1, b.x1);
        double iy1 = Math.max(a.y1, b.y1);
        double ix2 = Math.min(a.x2, b.x2);
        double iy2 = Math.min(a.y2, b.y2);
        double inter = Math.max(0.0, ix2 - ix1) * Math.max(0.0, iy2 - iy1);
        if (inter <= 0.0) return 0.0;
        double areaA = Math.max(0.0, a.x2 - a.x1) * Math.max(0.0, a.y2 - a.y1);
        double areaB = Math.max(0.0, b.x2 - b.x1) * Math.max(0.0, b.y2 - b.y1);
        double union = areaA + areaB - inter;
        return union > 0.0 ? inter / union : 0.0;
    }

    @SuppressWarnings("unchecked")
    static Object[] detectBoxes(Map<String, Object> step, Map<String, Object> args) {
        List<Object> labels = (List<Object>) step.get("labels");
        String boxFormat = (String) step.get("box_format");
        String scoreMode = (String) step.get("score_mode");
        double scoreThreshold = ((Number) step.get("score_threshold")).doubleValue();
        double iouThreshold = ((Number) step.get("iou_threshold")).doubleValue();
        int maxDetections = ((Number) step.get("max_detections")).intValue();
        TensorValue tensor = (TensorValue) args.get("value");

        int rows;
        int cols;
        if (tensor.shape.length == 3 && tensor.shape[0] == 1) {
            rows = tensor.shape[1];
            cols = tensor.shape[2];
        } else if (tensor.shape.length == 2) {
            rows = tensor.shape[0];
            cols = tensor.shape[1];
        } else {
            throw new IllegalArgumentException("DetectBoxes expects a 2D [N, M] or 3D [1, N, M] detection tensor.");
        }

        int numClasses = labels.size();
        boolean useScoreClass;
        if ("score_class".equals(scoreMode)) {
            if (cols != 6) throw new IllegalArgumentException("DetectBoxes score_class expects 6 columns.");
            useScoreClass = true;
        } else if ("class_scores".equals(scoreMode)) {
            if (cols != 4 + numClasses) throw new IllegalArgumentException("DetectBoxes class_scores column mismatch.");
            useScoreClass = false;
        } else {
            if (numClasses != 2 && cols == 4 + numClasses) {
                useScoreClass = false;
            } else if (cols == 6) {
                useScoreClass = true;
            } else if (cols == 4 + numClasses) {
                useScoreClass = false;
            } else {
                throw new IllegalArgumentException("DetectBoxes tensor columns do not match score_class or labels.");
            }
        }

        double[] raw = tensor.asDoubles();
        boolean centerSize = "cxcywh".equals(boxFormat);
        List<BoxCandidate> candidates = new ArrayList<>();
        int candOrder = 0;
        for (int r = 0; r < rows; r++) {
            int base = r * cols;
            for (int c = 0; c < cols; c++) {
                if (!Double.isFinite(raw[base + c])) {
                    throw new IllegalArgumentException("Detection tensor contains non-finite values.");
                }
            }
            double b0 = raw[base];
            double b1 = raw[base + 1];
            double b2 = raw[base + 2];
            double b3 = raw[base + 3];
            double x1 = centerSize ? (b0 - b2 * 0.5) : b0;
            double y1 = centerSize ? (b1 - b3 * 0.5) : b1;
            double x2 = centerSize ? (b0 + b2 * 0.5) : b2;
            double y2 = centerSize ? (b1 + b3 * 0.5) : b3;
            if (useScoreClass) {
                double score = raw[base + 4];
                if (score < scoreThreshold) continue;
                double cidRaw = raw[base + 5];
                int cid = (int) Math.round(cidRaw);
                if (Math.abs(cidRaw - cid) > 1e-3 || cid < 0 || cid >= numClasses) {
                    throw new IllegalArgumentException("DetectBoxes class index out of range.");
                }
                candidates.add(new BoxCandidate(score, cid, x1, y1, x2, y2, candOrder++));
            } else {
                for (int cid = 0; cid < numClasses; cid++) {
                    double score = raw[base + 4 + cid];
                    if (score >= scoreThreshold) {
                        candidates.add(new BoxCandidate(score, cid, x1, y1, x2, y2, candOrder++));
                    }
                }
            }
        }

        candidates.sort((a, b) -> {
            int cmp = Double.compare(b.score, a.score);
            return cmp != 0 ? cmp : Integer.compare(a.order, b.order);
        });

        Map<Integer, List<BoxCandidate>> keptByClass = new HashMap<>();
        List<Map<String, Object>> results = new ArrayList<>();
        for (BoxCandidate cand : candidates) {
            List<BoxCandidate> prior = keptByClass.get(cand.classId);
            if (prior == null) {
                prior = new ArrayList<>();
                keptByClass.put(cand.classId, prior);
            }
            boolean suppressed = false;
            for (BoxCandidate prev : prior) {
                if (boxIou(cand, prev) > iouThreshold) {
                    suppressed = true;
                    break;
                }
            }
            if (suppressed) continue;
            prior.add(cand);
            Map<String, Object> item = new HashMap<>();
            item.put("label", labels.get(cand.classId));
            item.put("score", cand.score);
            item.put("box", Arrays.asList(cand.x1, cand.y1, cand.x2, cand.y2));
            results.add(item);
            if (results.size() >= maxDetections) {
                break;
            }
        }
        return new Object[] {results};
    }

    @SuppressWarnings("unchecked")
    static Object[] textTokenize(Map<String, Object> step, Map<String, Object> args) {
        Object rawText = args.get("text");
        if (!(rawText instanceof String)) {
            throw new IllegalArgumentException("TextTokenize input must be text.");
        }
        String text = (String) rawText;
        boolean lowercase = Boolean.TRUE.equals(step.get("lowercase"));
        if (lowercase) {
            text = text.toLowerCase(Locale.ROOT);
        }
        String mode = (String) step.get("mode");
        Map<String, Object> rawVocab = (Map<String, Object>) step.get("vocab");
        Map<String, Integer> vocab = new HashMap<>(rawVocab.size() * 2);
        for (Map.Entry<String, Object> e : rawVocab.entrySet()) {
            vocab.put(e.getKey(), ((Number) e.getValue()).intValue());
        }
        String unkToken = (String) step.get("unk_token");
        Integer unkObj = vocab.get(unkToken);
        if (unkObj == null) {
            throw new IllegalArgumentException("TextTokenize unk_token missing from vocab.");
        }
        int unkId = unkObj;
        int maxLength = ((Number) step.get("max_length")).intValue();
        int padId = ((Number) step.get("pad_id")).intValue();
        Integer clsId = step.containsKey("cls_id") && step.get("cls_id") != null
                ? ((Number) step.get("cls_id")).intValue() : null;
        Integer sepId = step.containsKey("sep_id") && step.get("sep_id") != null
                ? ((Number) step.get("sep_id")).intValue() : null;
        String dtype = (String) step.get("dtype");
        List<Object> outputs = (List<Object>) step.get("outputs");

        List<String> basicTokens = splitBasicTokens(text, "whitespace".equals(mode));
        List<Integer> tokenIds = new ArrayList<>();
        if ("whitespace".equals(mode)) {
            for (String tok : basicTokens) {
                Integer id = vocab.get(tok);
                tokenIds.add(id != null ? id : unkId);
            }
        } else {
            for (String basic : basicTokens) {
                if (basic.length() > 100) {
                    tokenIds.add(unkId);
                    continue;
                }
                int start = 0;
                List<Integer> subIds = new ArrayList<>();
                boolean bad = false;
                while (start < basic.length()) {
                    int end = basic.length();
                    Integer found = null;
                    while (start < end) {
                        String sub = start == 0 ? basic.substring(start, end) : "##" + basic.substring(start, end);
                        Integer hit = vocab.get(sub);
                        if (hit != null) {
                            found = hit;
                            break;
                        }
                        end--;
                    }
                    if (found == null) {
                        bad = true;
                        break;
                    }
                    subIds.add(found);
                    start = end;
                }
                if (bad) {
                    tokenIds.add(unkId);
                } else {
                    tokenIds.addAll(subIds);
                }
            }
        }

        int reserve = (clsId != null ? 1 : 0) + (sepId != null ? 1 : 0);
        int limit = Math.max(0, maxLength - reserve);
        List<Integer> seq = new ArrayList<>(maxLength);
        if (clsId != null && seq.size() < maxLength) seq.add(clsId);
        int take = Math.min(tokenIds.size(), limit);
        for (int i = 0; i < take && seq.size() < maxLength - (sepId != null ? 1 : 0); i++) {
            seq.add(tokenIds.get(i));
        }
        if (sepId != null && seq.size() < maxLength) seq.add(sepId);
        int realLen = seq.size();
        while (seq.size() < maxLength) seq.add(padId);

        int[] shape = new int[] {1, maxLength};
        if ("int64".equals(dtype)) {
            long[] idsOut = new long[maxLength];
            long[] maskOut = new long[maxLength];
            for (int i = 0; i < maxLength; i++) {
                idsOut[i] = seq.get(i);
                maskOut[i] = i < realLen ? 1L : 0L;
            }
            if (outputs.size() == 1) {
                return new Object[] {TensorValue.ofLongs(shape, idsOut)};
            }
            return new Object[] {TensorValue.ofLongs(shape, idsOut), TensorValue.ofLongs(shape, maskOut)};
        } else {
            int[] idsOut = new int[maxLength];
            int[] maskOut = new int[maxLength];
            for (int i = 0; i < maxLength; i++) {
                idsOut[i] = seq.get(i);
                maskOut[i] = i < realLen ? 1 : 0;
            }
            if (outputs.size() == 1) {
                return new Object[] {TensorValue.ofInts(shape, idsOut)};
            }
            return new Object[] {TensorValue.ofInts(shape, idsOut), TensorValue.ofInts(shape, maskOut)};
        }
    }

    private static List<String> splitBasicTokens(String text, boolean whitespaceOnly) {
        List<String> out = new ArrayList<>();
        int n = text.length();
        int i = 0;
        while (i < n) {
            while (i < n && Character.isWhitespace(text.charAt(i))) i++;
            if (i >= n) break;
            int start = i;
            while (i < n && !Character.isWhitespace(text.charAt(i))) i++;
            String chunk = text.substring(start, i);
            if (whitespaceOnly) {
                out.add(chunk);
            } else {
                StringBuilder buf = new StringBuilder();
                for (int k = 0; k < chunk.length(); k++) {
                    char ch = chunk.charAt(k);
                    if (ASCII_PUNCT.indexOf(ch) >= 0) {
                        if (buf.length() > 0) {
                            out.add(buf.toString());
                            buf.setLength(0);
                        }
                        out.add(String.valueOf(ch));
                    } else {
                        buf.append(ch);
                    }
                }
                if (buf.length() > 0) {
                    out.add(buf.toString());
                }
            }
        }
        return out;
    }

    static Object[] audioPreprocess(File wavFile, Map<String, Object> step) throws IOException {
        if (wavFile == null || !wavFile.isFile()) {
            throw new IOException("Audio input file was not found.");
        }
        if (wavFile.length() > MAX_AUDIO_BYTES) {
            throw new IOException("Choose a WAV file of 32 MiB or less.");
        }
        byte[] raw = readAllBytes(wavFile);
        return new Object[] {audioPreprocessBytes(raw, step)};
    }

    static TensorValue audioPreprocessBytes(byte[] wavBytes, Map<String, Object> step) {
        int sampleRate = ((Number) step.get("sample_rate")).intValue();
        int maxSamples = ((Number) step.get("max_samples")).intValue();
        int frameLength = ((Number) step.get("frame_length")).intValue();
        int frameStep = ((Number) step.get("frame_step")).intValue();
        Integer nMels = step.containsKey("n_mels") && step.get("n_mels") != null
                ? ((Number) step.get("n_mels")).intValue() : null;
        Double logOffset = step.containsKey("log_offset") && step.get("log_offset") != null
                ? ((Number) step.get("log_offset")).doubleValue() : null;
        String layout = (String) step.get("layout");

        float[] samples = decodeWavPcm16(wavBytes, sampleRate, maxSamples);
        int numFrames = 1 + (maxSamples - frameLength) / frameStep;
        int nBins = frameLength / 2 + 1;
        double[] window = new double[frameLength];
        for (int n = 0; n < frameLength; n++) {
            window[n] = 0.5 * (1.0 - Math.cos(2.0 * Math.PI * n / frameLength));
        }
        double[][] melFb = nMels != null ? melFilterbank(sampleRate, frameLength, nMels) : null;
        int outCols = nMels != null ? nMels : nBins;
        float[] outData = new float[numFrames * outCols];

        double[] re = new double[frameLength];
        double[] im = new double[frameLength];
        double[] mag = new double[nBins];
        for (int f = 0; f < numFrames; f++) {
            int offset = f * frameStep;
            for (int n = 0; n < frameLength; n++) {
                re[n] = samples[offset + n] * window[n];
                im[n] = 0.0;
            }
            fft(re, im);
            for (int k = 0; k < nBins; k++) {
                mag[k] = Math.hypot(re[k], im[k]);
            }
            int rowBase = f * outCols;
            if (melFb != null) {
                for (int m = 0; m < nMels; m++) {
                    double acc = 0.0;
                    for (int k = 0; k < nBins; k++) {
                        acc += mag[k] * melFb[k][m];
                    }
                    if (logOffset != null) {
                        acc = Math.log(acc + logOffset);
                    }
                    outData[rowBase + m] = (float) acc;
                }
            } else {
                for (int k = 0; k < nBins; k++) {
                    double val = logOffset != null ? Math.log(mag[k] + logOffset) : mag[k];
                    outData[rowBase + k] = (float) val;
                }
            }
        }

        int[] shape = "NHWC".equals(layout)
                ? new int[] {1, numFrames, outCols, 1}
                : new int[] {1, numFrames, outCols};
        return TensorValue.ofFloats(shape, outData);
    }

    static float[] decodeWavPcm16(byte[] wavBytes, int targetSampleRate, int maxSamples) {
        if (wavBytes == null || wavBytes.length < 12
                || wavBytes[0] != 'R' || wavBytes[1] != 'I' || wavBytes[2] != 'F' || wavBytes[3] != 'F'
                || wavBytes[8] != 'W' || wavBytes[9] != 'A' || wavBytes[10] != 'V' || wavBytes[11] != 'E') {
            throw new IllegalArgumentException("Audio must be an uncompressed RIFF/WAVE file.");
        }
        ByteBuffer buf = ByteBuffer.wrap(wavBytes).order(ByteOrder.LITTLE_ENDIAN);
        int offset = 12;
        int audioFmt = -1, channels = -1, srcRate = -1, bits = -1;
        int dataStart = -1, dataLen = -1;
        while (offset + 8 <= wavBytes.length) {
            String id = new String(wavBytes, offset, 4);
            long sizeLong = Integer.toUnsignedLong(buf.getInt(offset + 4));
            int chunkSize = (int) Math.min(sizeLong, wavBytes.length - (offset + 8));
            int bodyStart = offset + 8;
            if ("fmt ".equals(id) && chunkSize >= 16) {
                audioFmt = Short.toUnsignedInt(buf.getShort(bodyStart));
                channels = Short.toUnsignedInt(buf.getShort(bodyStart + 2));
                srcRate = (int) Integer.toUnsignedLong(buf.getInt(bodyStart + 4));
                bits = Short.toUnsignedInt(buf.getShort(bodyStart + 14));
            } else if ("data".equals(id)) {
                dataStart = bodyStart;
                dataLen = chunkSize;
            }
            long next = (long) bodyStart + sizeLong + (sizeLong & 1L);
            if (next <= offset || next > wavBytes.length) break;
            offset = (int) next;
        }
        if (audioFmt < 0 || dataStart < 0) {
            throw new IllegalArgumentException("WAV file is missing fmt or data chunk.");
        }
        if (audioFmt != 1 || bits != 16 || channels < 1 || srcRate < 1) {
            throw new IllegalArgumentException("Only 16-bit PCM WAV audio is supported.");
        }
        int frameBytes = channels * 2;
        int nFrames = dataLen / frameBytes;
        if (nFrames <= 0) {
            throw new IllegalArgumentException("WAV file contains no audio samples.");
        }
        float[] out = new float[maxSamples];
        if (srcRate != targetSampleRate) {
            double ratio = srcRate / (double) targetSampleRate;
            long estimated = Math.round(((long) nFrames * (long) targetSampleRate) / (double) srcRate);
            int outLen = (int) Math.min(maxSamples, Math.max(1L, estimated));
            for (int i = 0; i < outLen; i++) {
                double pos = i * ratio;
                int i0 = Math.min((int) Math.floor(pos), nFrames - 1);
                int i1 = Math.min(i0 + 1, nFrames - 1);
                double frac = pos - i0;
                double m0 = monoSample(buf, dataStart, frameBytes, channels, i0);
                double m1 = i1 == i0 ? m0 : monoSample(buf, dataStart, frameBytes, channels, i1);
                out[i] = (float) (m0 * (1.0 - frac) + m1 * frac);
            }
        } else {
            int take = Math.min(nFrames, maxSamples);
            for (int i = 0; i < take; i++) {
                out[i] = (float) monoSample(buf, dataStart, frameBytes, channels, i);
            }
        }
        return out;
    }

    private static float pixelLuma(int p) {
        return ((p >> 16) & 0xff) * 0.299f + ((p >> 8) & 0xff) * 0.587f + (p & 0xff) * 0.114f;
    }

    private static double monoSample(ByteBuffer buf, int dataStart, int frameBytes, int channels, int frameIndex) {
        double sum = 0.0;
        int pos = dataStart + frameIndex * frameBytes;
        for (int c = 0; c < channels; c++) {
            sum += buf.getShort(pos + c * 2);
        }
        return (sum / channels) / 32768.0;
    }

    private static double[][] melFilterbank(int sampleRate, int frameLength, int nMels) {
        int nBins = frameLength / 2 + 1;
        double melMax = 2595.0 * Math.log10(1.0 + (sampleRate * 0.5) / 700.0);
        double[] hz = new double[nMels + 2];
        for (int i = 0; i < nMels + 2; i++) {
            double mel = melMax * i / (nMels + 1);
            hz[i] = 700.0 * (Math.pow(10.0, mel / 2595.0) - 1.0);
        }
        double[][] fb = new double[nBins][nMels];
        double df = sampleRate / (double) frameLength;
        for (int m = 0; m < nMels; m++) {
            double left = hz[m], center = hz[m + 1], right = hz[m + 2];
            for (int k = 0; k < nBins; k++) {
                double f = k * df;
                if (f > left && f <= center && center > left) {
                    fb[k][m] = (f - left) / (center - left);
                } else if (f > center && f < right && right > center) {
                    fb[k][m] = (right - f) / (right - center);
                }
            }
        }
        return fb;
    }

    private static void fft(double[] re, double[] im) {
        int n = re.length;
        for (int i = 1, j = 0; i < n; i++) {
            int bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1) {
                j ^= bit;
            }
            j ^= bit;
            if (i < j) {
                double tr = re[i]; re[i] = re[j]; re[j] = tr;
                double ti = im[i]; im[i] = im[j]; im[j] = ti;
            }
        }
        for (int len = 2; len <= n; len <<= 1) {
            double ang = -2.0 * Math.PI / len;
            double wlenRe = Math.cos(ang);
            double wlenIm = Math.sin(ang);
            for (int i = 0; i < n; i += len) {
                double wRe = 1.0, wIm = 0.0;
                int half = len >> 1;
                for (int j = 0; j < half; j++) {
                    double uRe = re[i + j], uIm = im[i + j];
                    double vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
                    double vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
                    re[i + j] = uRe + vRe;
                    im[i + j] = uIm + vIm;
                    re[i + j + half] = uRe - vRe;
                    im[i + j + half] = uIm - vIm;
                    double nextRe = wRe * wlenRe - wIm * wlenIm;
                    wIm = wRe * wlenIm + wIm * wlenRe;
                    wRe = nextRe;
                }
            }
        }
    }

    private static byte[] readAllBytes(File file) throws IOException {
        try (FileInputStream in = new FileInputStream(file)) {
            ByteArrayOutputStream out = new ByteArrayOutputStream((int) Math.min(file.length(), 1024 * 1024));
            byte[] buf = new byte[16384];
            int n;
            while ((n = in.read(buf)) >= 0) {
                if (out.size() + n > MAX_AUDIO_BYTES) {
                    throw new IOException("Audio exceeds 32 MiB limit.");
                }
                out.write(buf, 0, n);
            }
            return out.toByteArray();
        }
    }

    private static double scalarNumber(Object raw) {
        if (raw instanceof Boolean) {
            return ((Boolean) raw) ? 1.0 : 0.0;
        }
        if (!(raw instanceof Number)) {
            throw new IllegalArgumentException("Expected numeric input.");
        }
        return checkFinite(((Number) raw).doubleValue());
    }

    private static long scalarInteger(Object raw) {
        if (raw instanceof Boolean) {
            return ((Boolean) raw) ? 1L : 0L;
        }
        if (raw instanceof Long) return (Long) raw;
        if (raw instanceof Integer) return ((Integer) raw).longValue();
        throw new IllegalArgumentException("Expected integer input.");
    }

    private static double checkFinite(double value) {
        if (!Double.isFinite(value) || Math.abs(value) > MAX_NUMBER) {
            throw new IllegalArgumentException("The numeric operation exceeded its finite range.");
        }
        return value;
    }
}
