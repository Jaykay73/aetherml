package dev.aether.mobile;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** Pure-Java implementations of registered Aether 0.8 pre/postprocessing operations. */
final class NativeOps {
    private static final double MAX_NUMBER = 1e12;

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

        float[] src = new float[srcH * srcW * channels];
        if (grayscale) {
            for (int i = 0; i < srcH * srcW; i++) {
                int p = argb[i];
                src[i] = ((p >> 16) & 0xff) * 0.299f + ((p >> 8) & 0xff) * 0.587f + (p & 0xff) * 0.114f;
            }
        } else {
            for (int i = 0; i < srcH * srcW; i++) {
                int p = argb[i];
                int base = i * 3;
                src[base] = (p >> 16) & 0xff;
                src[base + 1] = (p >> 8) & 0xff;
                src[base + 2] = p & 0xff;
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
                    int sBase = (rowSrc + xs[x]) * channels;
                    int dBase = (rowDst + x) * channels;
                    for (int c = 0; c < channels; c++) {
                        resized[dBase + c] = src[sBase + c];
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
                    int s00 = (row0 + x0s[x]) * channels;
                    int s01 = (row0 + x1s[x]) * channels;
                    int s10 = (row1 + x0s[x]) * channels;
                    int s11 = (row1 + x1s[x]) * channels;
                    int dBase = (rowDst + x) * channels;
                    for (int c = 0; c < channels; c++) {
                        float top = src[s00 + c] * oneMinusFx + src[s01 + c] * fx;
                        float bot = src[s10 + c] * oneMinusFx + src[s11 + c] * fx;
                        resized[dBase + c] = top * oneMinusFy + bot * fy;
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
