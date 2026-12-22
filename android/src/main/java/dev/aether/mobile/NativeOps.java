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
    private static final int MAX_MASK_PIXELS = 262_144;
    private static final String ASCII_PUNCT = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

    private NativeOps() {}

    @SuppressWarnings("unchecked")
    static TensorValue preprocessPixels(int[] argb, int srcW, int srcH, Map<String, Object> step) {
        return (TensorValue) preprocessPixelsWithMeta(argb, srcW, srcH, step)[0];
    }

    @SuppressWarnings("unchecked")
    static Object[] preprocessPixelsWithMeta(int[] argb, int srcW, int srcH, Map<String, Object> step) {
        if (srcW < 1 || srcH < 1 || (long) srcW * srcH > CompatibilityChecker.MAX_IMAGE_PIXELS
                || argb.length != srcW * srcH) {
            throw new IllegalArgumentException("Choose an image of 12 megapixels or less.");
        }
        List<Object> size = (List<Object>) step.get("size");
        int dstH = ((Number) size.get(0)).intValue();
        int dstW = ((Number) size.get(1)).intValue();
        String color = (String) step.get("color");
        boolean grayscale = "grayscale".equals(color);
        boolean bgr = "bgr".equals(color);
        boolean nearest = "nearest".equals(step.get("resize"));
        String fit = step.containsKey("fit") && step.get("fit") != null ? (String) step.get("fit") : "stretch";
        float padValue = step.containsKey("pad_value") && step.get("pad_value") != null
                ? ((Number) step.get("pad_value")).floatValue() : 114.0f;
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

        int padX = 0, padY = 0, newW = dstW, newH = dstH;
        float[] resized = new float[dstH * dstW * channels];
        if ("center_crop".equals(fit)) {
            int cropW, cropH, xOff, yOff;
            if ((long) srcW * dstH > (long) dstW * srcH) {
                cropH = srcH;
                cropW = Math.max(1, Math.min(srcW, (int) Math.floor(srcH * ((double) dstW / (double) dstH) + 0.5)));
                xOff = (srcW - cropW) / 2;
                yOff = 0;
            } else {
                cropW = srcW;
                cropH = Math.max(1, Math.min(srcH, (int) Math.floor(srcW * ((double) dstH / (double) dstW) + 0.5)));
                xOff = 0;
                yOff = (srcH - cropH) / 2;
            }
            int[] cropped = new int[cropW * cropH];
            for (int y = 0; y < cropH; y++) {
                System.arraycopy(argb, (yOff + y) * srcW + xOff, cropped, y * cropW, cropW);
            }
            resized = resizeArgb(cropped, cropW, cropH, dstW, dstH, grayscale, bgr, nearest);
        } else if ("letterbox".equals(fit)) {
            double r = Math.min((double) dstW / (double) srcW, (double) dstH / (double) srcH);
            newW = Math.max(1, Math.min(dstW, (int) Math.floor(srcW * r + 0.5)));
            newH = Math.max(1, Math.min(dstH, (int) Math.floor(srcH * r + 0.5)));
            padX = (dstW - newW) / 2;
            padY = (dstH - newH) / 2;
            Arrays.fill(resized, padValue);
            float[] inner = resizeArgb(argb, srcW, srcH, newW, newH, grayscale, bgr, nearest);
            int rowFloats = newW * channels;
            for (int y = 0; y < newH; y++) {
                System.arraycopy(inner, y * rowFloats, resized, ((padY + y) * dstW + padX) * channels, rowFloats);
            }
        } else {
            resized = resizeArgb(argb, srcW, srcH, dstW, dstH, grayscale, bgr, nearest);
        }

        int total = dstH * dstW * channels;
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
        TensorValue imageTensor;
        if (dtype == TensorValue.DType.FLOAT32) {
            if (!nchw) {
                imageTensor = TensorValue.ofFloats(shape, resized);
            } else {
                float[] transposed = new float[total];
                for (int p = 0; p < hw; p++) {
                    int base = p * channels;
                    for (int c = 0; c < channels; c++) {
                        transposed[c * hw + p] = resized[base + c];
                    }
                }
                imageTensor = TensorValue.ofFloats(shape, transposed);
            }
        } else {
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
            imageTensor = TensorValue.ofBytes(dtype, shape, quantized);
        }
        List<Object> outputs = (List<Object>) step.get("outputs");
        if (outputs != null && outputs.size() == 2) {
            TensorValue meta = TensorValue.ofFloats(new int[] {8}, new float[] {
                    srcW, srcH, dstW, dstH, padX, padY, newW, newH
            });
            return new Object[] {imageTensor, meta};
        }
        return new Object[] {imageTensor};
    }

    private static float[] resizeArgb(int[] argb, int srcW, int srcH, int dstW, int dstH,
            boolean grayscale, boolean bgr, boolean nearest) {
        int channels = grayscale ? 1 : 3;
        float[] resized = new float[dstH * dstW * channels];
        float yRatio = (float) srcH / (float) dstH;
        float xRatio = (float) srcW / (float) dstW;
        if (nearest) {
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
                    } else if (bgr) {
                        resized[dBase] = p & 0xff;
                        resized[dBase + 1] = (p >> 8) & 0xff;
                        resized[dBase + 2] = (p >> 16) & 0xff;
                    } else {
                        resized[dBase] = (p >> 16) & 0xff;
                        resized[dBase + 1] = (p >> 8) & 0xff;
                        resized[dBase + 2] = p & 0xff;
                    }
                }
            }
        } else {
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
                            int shift = bgr ? (c * 8) : ((2 - c) * 8);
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
        return resized;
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
                case "exp":
                    if (x > 709.0) throw new IllegalArgumentException("Input for exp overflows float64.");
                    out = Math.exp(x);
                    break;
                case "expm1":
                    if (x > 709.0) throw new IllegalArgumentException("Input for expm1 overflows float64.");
                    out = Math.expm1(x);
                    break;
                case "sqrt":
                    if (x < 0) throw new IllegalArgumentException("Input for sqrt must be nonnegative.");
                    out = Math.sqrt(x);
                    break;
                case "abs":
                    out = Math.abs(x);
                    break;
                case "sigmoid":
                    out = sigmoid(x);
                    break;
                case "tanh":
                    out = Math.tanh(x);
                    break;
                case "pow":
                    double exp = ((Number) rule.get(1)).doubleValue();
                    if (x < 0.0 && exp != Math.rint(exp)) {
                        throw new IllegalArgumentException("Pow base cannot be negative for fractional exponent.");
                    }
                    if (x == 0.0 && exp < 0.0) {
                        throw new IllegalArgumentException("Pow base cannot be zero for negative exponent.");
                    }
                    out = Math.pow(x, exp);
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
    static Object[] combineValues(Map<String, Object> step, Map<String, Object> args) {
        List<Object> outputs = (List<Object>) step.get("outputs");
        Map<String, Object> rules = (Map<String, Object>) step.get("rules");
        Object[] result = new Object[outputs.size()];
        for (int i = 0; i < outputs.size(); i++) {
            String key = (String) outputs.get(i);
            List<Object> rule = (List<Object>) rules.get(key);
            double a = scalarNumber(args.get(rule.get(0)));
            String op = (String) rule.get(1);
            double b = scalarNumber(args.get(rule.get(2)));
            double out;
            switch (op) {
                case "add": out = a + b; break;
                case "sub": out = a - b; break;
                case "mul": out = a * b; break;
                case "div":
                    if (b == 0.0) throw new IllegalArgumentException("Division by zero in CombineValues.");
                    out = a / b;
                    break;
                case "min": out = Math.min(a, b); break;
                case "max": out = Math.max(a, b); break;
                default: throw new IllegalArgumentException("Unsupported combine_values op: " + op);
            }
            result[i] = checkFinite(out);
        }
        return result;
    }

    @SuppressWarnings("unchecked")
    static Object[] ordinalEncode(Map<String, Object> step, Map<String, Object> args) {
        List<Object> categories = (List<Object>) step.get("categories");
        long start = step.containsKey("start") ? ((Number) step.get("start")).longValue() : 0L;
        String value = String.valueOf(args.get("value"));
        int idx = categories.indexOf(value);
        if (idx >= 0) {
            return new Object[] {start + idx};
        }
        if (step.containsKey("unknown_index") && step.get("unknown_index") != null) {
            return new Object[] {((Number) step.get("unknown_index")).longValue()};
        }
        throw new IllegalArgumentException("Category outside declared options.");
    }

    static Object[] quantize(Map<String, Object> step, Map<String, Object> args) {
        double scale = ((Number) step.get("scale")).doubleValue();
        int zeroPoint = ((Number) step.get("zero_point")).intValue();
        TensorValue.DType dtype = TensorValue.DType.fromWire((String) step.get("dtype"));
        int minQ = dtype == TensorValue.DType.UINT8 ? 0 : -128;
        int maxQ = dtype == TensorValue.DType.UINT8 ? 255 : 127;
        TensorValue input = (TensorValue) args.get("value");
        double[] raw = input.asDoubles();
        byte[] out = new byte[raw.length];
        for (int i = 0; i < raw.length; i++) {
            if (!Double.isFinite(raw[i])) {
                throw new IllegalArgumentException("Quantize input contains non-finite values.");
            }
            int q = (int) Math.floor(raw[i] / scale + zeroPoint + 0.5);
            out[i] = (byte) Math.max(minQ, Math.min(maxQ, q));
        }
        return new Object[] {TensorValue.ofBytes(dtype, input.shape, out)};
    }

    static Object[] dequantize(Map<String, Object> step, Map<String, Object> args) {
        double scale = ((Number) step.get("scale")).doubleValue();
        int zeroPoint = ((Number) step.get("zero_point")).intValue();
        TensorValue input = (TensorValue) args.get("value");
        double[] raw = input.asDoubles();
        float[] out = new float[raw.length];
        for (int i = 0; i < raw.length; i++) {
            if (!Double.isFinite(raw[i])) {
                throw new IllegalArgumentException("Dequantize input contains non-finite values.");
            }
            out[i] = (float) ((raw[i] - zeroPoint) * scale);
        }
        return new Object[] {TensorValue.ofFloats(input.shape, out)};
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
        String activation = step.containsKey("activation") && step.get("activation") != null
                ? (String) step.get("activation") : (softmax ? "softmax" : "none");
        double threshold = step.containsKey("threshold") && step.get("threshold") != null
                ? ((Number) step.get("threshold")).doubleValue() : 0.5;
        boolean multiLabel = Boolean.TRUE.equals(step.get("multi_label"));
        Integer topK = step.containsKey("top_k") && step.get("top_k") != null
                ? ((Number) step.get("top_k")).intValue() : null;

        TensorValue tensor = (TensorValue) args.get("value");
        if (tensor.shape.length == 2 && tensor.shape[0] != 1) {
            throw new IllegalArgumentException("Classify expects batch size 1.");
        }
        if (tensor.shape.length != 1 && tensor.shape.length != 2) {
            throw new IllegalArgumentException("Classify expects a 1D vector or [1, C] tensor.");
        }
        double[] raw = tensor.asDoubles();
        boolean binaryOneLogit = "sigmoid".equals(activation) && labels.size() == 2 && raw.length == 1;
        if (!binaryOneLogit && raw.length != labels.size()) {
            throw new IllegalArgumentException("Classify expected " + labels.size() + " scores, got " + raw.length);
        }
        double peak = Double.NEGATIVE_INFINITY;
        for (double v : raw) {
            if (!Double.isFinite(v)) {
                throw new IllegalArgumentException("Model output contains non-finite scores.");
            }
            if (v > peak) peak = v;
        }
        double[] scores;
        if ("softmax".equals(activation)) {
            scores = new double[raw.length];
            double sum = 0.0;
            for (int i = 0; i < raw.length; i++) {
                scores[i] = Math.exp(raw[i] - peak);
                sum += scores[i];
            }
            for (int i = 0; i < raw.length; i++) {
                scores[i] /= sum;
            }
        } else if ("sigmoid".equals(activation)) {
            if (binaryOneLogit) {
                double p = sigmoid(raw[0]);
                scores = new double[] {1.0 - p, p};
            } else {
                scores = new double[raw.length];
                for (int i = 0; i < raw.length; i++) {
                    scores[i] = sigmoid(raw[i]);
                }
            }
        } else {
            scores = raw.clone();
        }
        String winner;
        if (binaryOneLogit) {
            winner = (String) labels.get(scores[1] >= threshold ? 1 : 0);
        } else if (multiLabel && "sigmoid".equals(activation)) {
            List<Integer> active = new ArrayList<>();
            for (int i = 0; i < scores.length; i++) {
                if (scores[i] >= threshold) active.add(i);
            }
            active.sort((a, b) -> {
                int cmp = Double.compare(scores[b], scores[a]);
                return cmp != 0 ? cmp : Integer.compare(a, b);
            });
            if (active.isEmpty()) {
                winner = "None";
            } else {
                StringBuilder sb = new StringBuilder();
                for (int i = 0; i < active.size(); i++) {
                    if (i > 0) sb.append(", ");
                    sb.append(labels.get(active.get(i)));
                }
                winner = sb.toString();
            }
        } else {
            int best = 0;
            for (int i = 1; i < scores.length; i++) {
                if (scores[i] > scores[best]) {
                    best = i;
                }
            }
            winner = (String) labels.get(best);
        }
        if (outputs.size() == 1) {
            return new Object[] {winner};
        }
        if (topK != null) {
            List<Integer> order = new ArrayList<>(scores.length);
            for (int i = 0; i < scores.length; i++) order.add(i);
            order.sort((a, b) -> {
                int cmp = Double.compare(scores[b], scores[a]);
                return cmp != 0 ? cmp : Integer.compare(a, b);
            });
            int k = Math.min(topK, order.size());
            List<Double> scoreList = new ArrayList<>(k);
            List<String> topLabels = new ArrayList<>(k);
            for (int i = 0; i < k; i++) {
                int idx = order.get(i);
                scoreList.add(scores[idx]);
                topLabels.add((String) labels.get(idx));
            }
            return new Object[] {winner, scoreList, topLabels};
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

        double[] metaVals = null;
        if (args.containsKey("image_meta") && args.get("image_meta") != null) {
            TensorValue metaTensor = (TensorValue) args.get("image_meta");
            metaVals = metaTensor.asDoubles();
            if (metaVals.length != 8 || metaVals[6] <= 0.0 || metaVals[7] <= 0.0) {
                throw new IllegalArgumentException("DetectBoxes image_meta must have 8 valid values.");
            }
        }
        boolean normalizedInput = Boolean.TRUE.equals(step.get("normalized_input"));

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
            if (metaVals != null) {
                double dstW = metaVals[2], dstH = metaVals[3];
                double padX = metaVals[4], padY = metaVals[5];
                double newW = metaVals[6], newH = metaVals[7];
                if (normalizedInput) {
                    x1 *= dstW; x2 *= dstW;
                    y1 *= dstH; y2 *= dstH;
                }
                x1 = Math.max(0.0, Math.min(1.0, (x1 - padX) / newW));
                y1 = Math.max(0.0, Math.min(1.0, (y1 - padY) / newH));
                x2 = Math.max(0.0, Math.min(1.0, (x2 - padX) / newW));
                y2 = Math.max(0.0, Math.min(1.0, (y2 - padY) / newH));
            }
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
    static Object[] segmentMask(Map<String, Object> step, Map<String, Object> args) {
        List<Object> labels = (List<Object>) step.get("labels");
        String layout = (String) step.get("layout");
        String activation = (String) step.get("activation");
        double threshold = ((Number) step.get("threshold")).doubleValue();
        TensorValue tensor = (TensorValue) args.get("value");
        double[] raw = tensor.asDoubles();
        for (double v : raw) {
            if (!Double.isFinite(v)) {
                throw new IllegalArgumentException("Segmentation tensor contains non-finite values.");
            }
        }
        int numClasses = labels.size();
        int height, width;
        int[] classIds;
        if ("sigmoid".equals(activation)) {
            if (numClasses != 2) {
                throw new IllegalArgumentException("SegmentMask sigmoid requires 2 labels.");
            }
            int[] sh = tensor.shape;
            if (sh.length == 4 && sh[0] == 1) {
                if ("NCHW".equals(layout) && sh[1] == 1) {
                    height = sh[2]; width = sh[3];
                } else if ("NHWC".equals(layout) && sh[3] == 1) {
                    height = sh[1]; width = sh[2];
                } else {
                    throw new IllegalArgumentException("SegmentMask sigmoid expects 1 channel.");
                }
            } else if (sh.length == 3 && sh[0] == 1) {
                height = sh[1]; width = sh[2];
            } else if (sh.length == 2) {
                height = sh[0]; width = sh[1];
            } else {
                throw new IllegalArgumentException("Invalid SegmentMask sigmoid shape.");
            }
            int total = height * width;
            if (total > MAX_MASK_PIXELS) {
                throw new IllegalArgumentException("SegmentMask spatial size exceeds limit.");
            }
            classIds = new int[total];
            for (int i = 0; i < total; i++) {
                classIds[i] = sigmoid(raw[i]) >= threshold ? 1 : 0;
            }
        } else {
            int[] sh = tensor.shape;
            int offset = sh.length == 4 && sh[0] == 1 ? 1 : (sh.length == 3 ? 0 : -1);
            if (offset < 0) {
                throw new IllegalArgumentException("Invalid SegmentMask argmax shape.");
            }
            if ("NCHW".equals(layout)) {
                int c = sh[offset];
                height = sh[offset + 1];
                width = sh[offset + 2];
                if (c != numClasses) throw new IllegalArgumentException("SegmentMask channel mismatch.");
                int hw = height * width;
                if (hw > MAX_MASK_PIXELS) throw new IllegalArgumentException("SegmentMask spatial size exceeds limit.");
                classIds = new int[hw];
                for (int p = 0; p < hw; p++) {
                    int bestC = 0;
                    double bestV = raw[p];
                    for (int k = 1; k < numClasses; k++) {
                        double v = raw[k * hw + p];
                        if (v > bestV) {
                            bestV = v;
                            bestC = k;
                        }
                    }
                    classIds[p] = bestC;
                }
            } else {
                height = sh[offset];
                width = sh[offset + 1];
                int c = sh[offset + 2];
                if (c != numClasses) throw new IllegalArgumentException("SegmentMask channel mismatch.");
                int hw = height * width;
                if (hw > MAX_MASK_PIXELS) throw new IllegalArgumentException("SegmentMask spatial size exceeds limit.");
                classIds = new int[hw];
                for (int p = 0; p < hw; p++) {
                    int base = p * numClasses;
                    int bestC = 0;
                    double bestV = raw[base];
                    for (int k = 1; k < numClasses; k++) {
                        double v = raw[base + k];
                        if (v > bestV) {
                            bestV = v;
                            bestC = k;
                        }
                    }
                    classIds[p] = bestC;
                }
            }
        }
        int total = height * width;
        int[] counts = new int[numClasses];
        List<Integer> rle = new ArrayList<>();
        int cur = classIds[0];
        int run = 1;
        counts[cur]++;
        for (int i = 1; i < total; i++) {
            int cid = classIds[i];
            counts[cid]++;
            if (cid == cur) {
                run++;
            } else {
                rle.add(cur);
                rle.add(run);
                cur = cid;
                run = 1;
            }
        }
        rle.add(cur);
        rle.add(run);
        Map<String, Object> coverage = new HashMap<>();
        for (int c = 0; c < numClasses; c++) {
            coverage.put((String) labels.get(c), counts[c] / (double) total);
        }
        Map<String, Object> mask = new HashMap<>();
        mask.put("width", width);
        mask.put("height", height);
        mask.put("labels", new ArrayList<>(labels));
        mask.put("rle", rle);
        mask.put("coverage", coverage);
        return new Object[] {mask};
    }

    @SuppressWarnings("unchecked")
    static Object[] detectKeypoints(Map<String, Object> step, Map<String, Object> args) {
        List<Object> labels = (List<Object>) step.get("labels");
        String format = (String) step.get("format");
        double threshold = ((Number) step.get("score_threshold")).doubleValue();
        List<Object> skeleton = step.containsKey("skeleton") && step.get("skeleton") != null
                ? (List<Object>) step.get("skeleton") : List.of();
        TensorValue tensor = (TensorValue) args.get("value");
        double[] raw = tensor.asDoubles();
        for (double v : raw) {
            if (!Double.isFinite(v)) {
                throw new IllegalArgumentException("Keypoint tensor contains non-finite values.");
            }
        }
        int numK = labels.size();
        int[] sh = tensor.shape;
        List<Map<String, Object>> points = new ArrayList<>(numK);
        if ("yx_score".equals(format) || "xy_score".equals(format)) {
            int offset;
            if (sh.length == 4 && sh[0] == 1 && sh[1] == 1) offset = 2;
            else if (sh.length == 3 && sh[0] == 1) offset = 1;
            else if (sh.length == 2) offset = 0;
            else throw new IllegalArgumentException("Invalid DetectKeypoints coordinate shape.");
            if (sh[offset] != numK || sh[offset + 1] != 3) {
                throw new IllegalArgumentException("DetectKeypoints coordinate shape mismatch.");
            }
            for (int k = 0; k < numK; k++) {
                double a = raw[k * 3];
                double b = raw[k * 3 + 1];
                double sc = raw[k * 3 + 2];
                double x = "yx_score".equals(format) ? b : a;
                double y = "yx_score".equals(format) ? a : b;
                Map<String, Object> pt = new HashMap<>();
                pt.put("label", labels.get(k));
                pt.put("x", x);
                pt.put("y", y);
                pt.put("score", sc);
                pt.put("visible", sc >= threshold);
                points.add(pt);
            }
        } else if ("heatmap_nchw".equals(format)) {
            int offset = sh.length == 4 && sh[0] == 1 ? 1 : (sh.length == 3 ? 0 : -1);
            if (offset < 0 || sh[offset] != numK) {
                throw new IllegalArgumentException("Invalid DetectKeypoints heatmap_nchw shape.");
            }
            int h = sh[offset + 1], w = sh[offset + 2];
            int hw = h * w;
            for (int k = 0; k < numK; k++) {
                int base = k * hw;
                int best = 0;
                double bestV = raw[base];
                for (int p = 1; p < hw; p++) {
                    if (raw[base + p] > bestV) {
                        bestV = raw[base + p];
                        best = p;
                    }
                }
                Map<String, Object> pt = new HashMap<>();
                pt.put("label", labels.get(k));
                pt.put("x", ((best % w) + 0.5) / (double) w);
                pt.put("y", ((best / w) + 0.5) / (double) h);
                pt.put("score", bestV);
                pt.put("visible", bestV >= threshold);
                points.add(pt);
            }
        } else {
            int offset = sh.length == 4 && sh[0] == 1 ? 1 : (sh.length == 3 ? 0 : -1);
            if (offset < 0 || sh[offset + 2] != numK) {
                throw new IllegalArgumentException("Invalid DetectKeypoints heatmap_nhwc shape.");
            }
            int h = sh[offset], w = sh[offset + 1];
            int hw = h * w;
            for (int k = 0; k < numK; k++) {
                int best = 0;
                double bestV = raw[k];
                for (int p = 1; p < hw; p++) {
                    double v = raw[p * numK + k];
                    if (v > bestV) {
                        bestV = v;
                        best = p;
                    }
                }
                Map<String, Object> pt = new HashMap<>();
                pt.put("label", labels.get(k));
                pt.put("x", ((best % w) + 0.5) / (double) w);
                pt.put("y", ((best / w) + 0.5) / (double) h);
                pt.put("score", bestV);
                pt.put("visible", bestV >= threshold);
                points.add(pt);
            }
        }
        Map<String, Object> result = new HashMap<>();
        result.put("points", points);
        result.put("skeleton", new ArrayList<>(skeleton));
        return new Object[] {result};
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

        List<Integer> tokenIds = new ArrayList<>();
        if ("bpe".equals(mode)) {
            List<Object> mergesList = (List<Object>) step.get("merges");
            Map<String, Integer> mergeRanks = new HashMap<>(mergesList.size() * 2);
            for (int m = 0; m < mergesList.size(); m++) {
                mergeRanks.put((String) mergesList.get(m), m);
            }
            for (String word : splitBasicTokens(text, true)) {
                for (String sym : bpeWordTokens(word, mergeRanks)) {
                    Integer id = vocab.get(sym);
                    tokenIds.add(id != null ? id : unkId);
                }
            }
        } else if ("whitespace".equals(mode)) {
            for (String tok : splitBasicTokens(text, true)) {
                Integer id = vocab.get(tok);
                tokenIds.add(id != null ? id : unkId);
            }
        } else {
            for (String basic : splitBasicTokens(text, false)) {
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

    private static List<String> bpeWordTokens(String word, Map<String, Integer> mergeRanks) {
        List<String> symbols = new ArrayList<>(word.length());
        for (int i = 0; i < word.length(); i++) {
            symbols.add(String.valueOf(word.charAt(i)));
        }
        while (symbols.size() >= 2) {
            int bestRank = Integer.MAX_VALUE;
            String bestA = null, bestB = null;
            for (int i = 0; i < symbols.size() - 1; i++) {
                String a = symbols.get(i), b = symbols.get(i + 1);
                Integer rank = mergeRanks.get(a + " " + b);
                if (rank != null && rank < bestRank) {
                    bestRank = rank;
                    bestA = a;
                    bestB = b;
                }
            }
            if (bestA == null) break;
            List<String> merged = new ArrayList<>(symbols.size());
            int i = 0;
            while (i < symbols.size()) {
                if (i + 1 < symbols.size() && bestA.equals(symbols.get(i)) && bestB.equals(symbols.get(i + 1))) {
                    merged.add(bestA + bestB);
                    i += 2;
                } else {
                    merged.add(symbols.get(i));
                    i++;
                }
            }
            symbols = merged;
        }
        return symbols;
    }

    @SuppressWarnings("unchecked")
    static Object[] tokenClassify(Map<String, Object> step, Map<String, Object> args) {
        Object rawText = args.get("text");
        if (!(rawText instanceof String)) {
            throw new IllegalArgumentException("TokenClassify text input must be text.");
        }
        List<Object> labels = (List<Object>) step.get("labels");
        boolean softmax = Boolean.TRUE.equals(step.get("softmax"));
        boolean lowercase = Boolean.TRUE.equals(step.get("lowercase"));
        boolean hasCls = Boolean.TRUE.equals(step.get("has_cls"));
        String mode = (String) step.get("mode");
        String ignoreLabel = step.containsKey("ignore_label") ? (String) step.get("ignore_label") : null;
        TensorValue tensor = (TensorValue) args.get("value");
        int[] sh = tensor.shape;
        int seqLen, numClasses;
        if (sh.length == 3 && sh[0] == 1) {
            seqLen = sh[1]; numClasses = sh[2];
        } else if (sh.length == 2) {
            seqLen = sh[0]; numClasses = sh[1];
        } else {
            throw new IllegalArgumentException("TokenClassify expects [T, C] or [1, T, C].");
        }
        if (numClasses != labels.size()) {
            throw new IllegalArgumentException("TokenClassify label count mismatch.");
        }
        double[] raw = tensor.asDoubles();
        for (double v : raw) {
            if (!Double.isFinite(v)) {
                throw new IllegalArgumentException("TokenClassify logits contain non-finite values.");
            }
        }
        String cleaned = lowercase ? ((String) rawText).toLowerCase(Locale.ROOT) : (String) rawText;
        List<String> tokens = splitBasicTokens(cleaned, "whitespace".equals(mode));
        int offset = hasCls ? 1 : 0;
        List<Map<String, Object>> results = new ArrayList<>();
        for (int idx = 0; idx < tokens.size(); idx++) {
            int t = idx + offset;
            if (t >= seqLen) break;
            int base = t * numClasses;
            double[] scores = new double[numClasses];
            if (softmax) {
                double peak = Double.NEGATIVE_INFINITY;
                for (int c = 0; c < numClasses; c++) if (raw[base + c] > peak) peak = raw[base + c];
                double sum = 0.0;
                for (int c = 0; c < numClasses; c++) {
                    scores[c] = Math.exp(raw[base + c] - peak);
                    sum += scores[c];
                }
                for (int c = 0; c < numClasses; c++) scores[c] /= sum;
            } else {
                System.arraycopy(raw, base, scores, 0, numClasses);
            }
            int best = 0;
            for (int c = 1; c < numClasses; c++) {
                if (scores[c] > scores[best]) best = c;
            }
            String lbl = (String) labels.get(best);
            if (ignoreLabel != null && ignoreLabel.equals(lbl)) continue;
            Map<String, Object> item = new HashMap<>();
            item.put("token", tokens.get(idx));
            item.put("label", lbl);
            item.put("score", scores[best]);
            item.put("index", idx);
            results.add(item);
        }
        return new Object[] {results};
    }

    @SuppressWarnings("unchecked")
    static Object[] ctcDecode(Map<String, Object> step, Map<String, Object> args) {
        List<Object> vocab = (List<Object>) step.get("vocab");
        int blankId = ((Number) step.get("blank_id")).intValue();
        boolean timeMajor = Boolean.TRUE.equals(step.get("time_major"));
        String joinToken = (String) step.get("join_token");
        TensorValue tensor = (TensorValue) args.get("value");
        int[] sh = tensor.shape;
        int steps, classes;
        if (sh.length == 3) {
            if (timeMajor) {
                if (sh[1] != 1) throw new IllegalArgumentException("CTCDecode time_major expects [T, 1, C].");
                steps = sh[0]; classes = sh[2];
            } else {
                if (sh[0] != 1) throw new IllegalArgumentException("CTCDecode expects [1, T, C].");
                steps = sh[1]; classes = sh[2];
            }
        } else if (sh.length == 2) {
            steps = sh[0]; classes = sh[1];
        } else {
            throw new IllegalArgumentException("CTCDecode expects [T, C], [1, T, C], or [T, 1, C].");
        }
        if (classes != vocab.size()) {
            throw new IllegalArgumentException("CTCDecode vocab size mismatch.");
        }
        double[] raw = tensor.asDoubles();
        for (double v : raw) {
            if (!Double.isFinite(v)) {
                throw new IllegalArgumentException("CTCDecode logits contain non-finite values.");
            }
        }
        StringBuilder sb = new StringBuilder();
        int prev = -1;
        int emitted = 0;
        for (int t = 0; t < steps; t++) {
            int base = t * classes;
            int best = 0;
            double bestV = raw[base];
            for (int c = 1; c < classes; c++) {
                if (raw[base + c] > bestV) {
                    bestV = raw[base + c];
                    best = c;
                }
            }
            if (best != prev && best != blankId) {
                if (emitted > 0 && !joinToken.isEmpty()) {
                    sb.append(joinToken);
                }
                sb.append(vocab.get(best));
                emitted++;
            }
            prev = best;
        }
        return new Object[] {sb.toString()};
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
        Integer nMfcc = step.containsKey("n_mfcc") && step.get("n_mfcc") != null
                ? ((Number) step.get("n_mfcc")).intValue() : null;
        String layout = (String) step.get("layout");

        float[] samples = decodeWavPcm16(wavBytes, sampleRate, maxSamples);
        int numFrames = 1 + (maxSamples - frameLength) / frameStep;
        int nBins = frameLength / 2 + 1;
        double[] window = new double[frameLength];
        for (int n = 0; n < frameLength; n++) {
            window[n] = 0.5 * (1.0 - Math.cos(2.0 * Math.PI * n / frameLength));
        }
        double[][] melFb = nMels != null ? melFilterbank(sampleRate, frameLength, nMels) : null;
        double[][] dct = (nMfcc != null && nMels != null) ? dct2Matrix(nMels, nMfcc) : null;
        int outCols = nMfcc != null ? nMfcc : (nMels != null ? nMels : nBins);
        float[] outData = new float[numFrames * outCols];

        double[] re = new double[frameLength];
        double[] im = new double[frameLength];
        double[] mag = new double[nBins];
        double[] melFrame = nMels != null ? new double[nMels] : null;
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
                    melFrame[m] = acc;
                }
                if (dct != null) {
                    for (int k = 0; k < nMfcc; k++) {
                        double acc = 0.0;
                        for (int m = 0; m < nMels; m++) {
                            acc += melFrame[m] * dct[m][k];
                        }
                        outData[rowBase + k] = (float) acc;
                    }
                } else {
                    for (int m = 0; m < nMels; m++) {
                        outData[rowBase + m] = (float) melFrame[m];
                    }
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

    private static double sigmoid(double x) {
        if (x >= 0.0) {
            double z = x < 709.0 ? Math.exp(-x) : 0.0;
            return 1.0 / (1.0 + z);
        }
        double z = x > -709.0 ? Math.exp(x) : 0.0;
        return z / (1.0 + z);
    }

    private static double[][] dct2Matrix(int nMels, int nMfcc) {
        double[][] mat = new double[nMels][nMfcc];
        double scale0 = Math.sqrt(1.0 / nMels);
        double scaleK = Math.sqrt(2.0 / nMels);
        for (int k = 0; k < nMfcc; k++) {
            double scale = k == 0 ? scale0 : scaleK;
            for (int m = 0; m < nMels; m++) {
                mat[m][k] = scale * Math.cos(Math.PI * (m + 0.5) * k / nMels);
            }
        }
        return mat;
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
