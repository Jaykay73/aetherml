package dev.aether.mobile;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Typed multidimensional tensor container shared by NativeOps, LiteRtRunner, and OnnxRunner. */
final class TensorValue {
    enum DType {
        FLOAT32("float32"),
        INT32("int32"),
        INT64("int64"),
        UINT8("uint8"),
        INT8("int8"),
        STRING("string");

        final String wire;

        DType(String wire) {
            this.wire = wire;
        }

        static DType fromWire(String wire) {
            for (DType dtype : values()) {
                if (dtype.wire.equals(wire)) {
                    return dtype;
                }
            }
            throw new IllegalArgumentException("Unsupported tensor dtype: " + wire);
        }
    }

    final DType dtype;
    final int[] shape;
    final float[] floats;
    final int[] ints;
    final long[] longs;
    final byte[] bytes;
    final String[] strings;

    private TensorValue(DType dtype, int[] shape, float[] floats, int[] ints, long[] longs, byte[] bytes, String[] strings) {
        this.dtype = dtype;
        this.shape = shape.clone();
        this.floats = floats;
        this.ints = ints;
        this.longs = longs;
        this.bytes = bytes;
        this.strings = strings;
    }

    static TensorValue ofFloats(int[] shape, float[] data) {
        return new TensorValue(DType.FLOAT32, shape, data, null, null, null, null);
    }

    static TensorValue ofInts(int[] shape, int[] data) {
        return new TensorValue(DType.INT32, shape, null, data, null, null, null);
    }

    static TensorValue ofLongs(int[] shape, long[] data) {
        return new TensorValue(DType.INT64, shape, null, null, data, null, null);
    }

    static TensorValue ofBytes(DType dtype, int[] shape, byte[] data) {
        if (dtype != DType.UINT8 && dtype != DType.INT8) {
            throw new IllegalArgumentException("Expected byte tensor dtype.");
        }
        return new TensorValue(dtype, shape, null, null, null, data, null);
    }

    static TensorValue ofStrings(int[] shape, String[] data) {
        return new TensorValue(DType.STRING, shape, null, null, null, null, data);
    }

    static TensorValue coerceInput(Object raw, DType dtype, int[] expectedShape) {
        if (raw instanceof TensorValue) {
            TensorValue tensor = (TensorValue) raw;
            if (tensor.dtype != dtype) {
                throw new IllegalArgumentException("Tensor dtype mismatch: expected " + dtype.wire + ", got " + tensor.dtype.wire);
            }
            if (!shapeMatches(tensor.shape, expectedShape)) {
                throw new IllegalArgumentException("Tensor shape mismatch: expected "
                        + Arrays.toString(expectedShape) + ", got " + Arrays.toString(tensor.shape));
            }
            return tensor;
        }
        int[] concrete = concreteScalarShape(expectedShape);
        if (dtype == DType.STRING) {
            return ofStrings(concrete, new String[] {String.valueOf(raw)});
        }
        double val;
        if (raw instanceof Boolean) {
            val = ((Boolean) raw) ? 1.0 : 0.0;
        } else if (raw instanceof Number) {
            val = ((Number) raw).doubleValue();
        } else {
            throw new IllegalArgumentException("Expected numeric or tensor input.");
        }
        switch (dtype) {
            case FLOAT32: return ofFloats(concrete, new float[] {(float) val});
            case INT32: return ofInts(concrete, new int[] {(int) val});
            case INT64: return ofLongs(concrete, new long[] {(long) val});
            case UINT8:
            case INT8: return ofBytes(dtype, concrete, new byte[] {(byte) val});
            default: throw new IllegalStateException();
        }
    }

    private static int[] concreteScalarShape(int[] expectedShape) {
        int[] concrete = new int[expectedShape.length];
        for (int i = 0; i < expectedShape.length; i++) {
            concrete[i] = expectedShape[i] > 0 ? expectedShape[i] : 1;
        }
        return concrete;
    }

    private static boolean shapeMatches(int[] actual, int[] expected) {
        if (actual.length != expected.length) {
            return false;
        }
        for (int i = 0; i < actual.length; i++) {
            if (expected[i] > 0 && actual[i] != expected[i]) {
                return false;
            }
        }
        return true;
    }

    int elementCount() {
        int total = 1;
        for (int dim : shape) {
            total *= dim;
        }
        return total;
    }

    double[] asDoubles() {
        int n = elementCount();
        double[] out = new double[n];
        switch (dtype) {
            case FLOAT32:
                for (int i = 0; i < n; i++) out[i] = floats[i];
                break;
            case INT32:
                for (int i = 0; i < n; i++) out[i] = ints[i];
                break;
            case INT64:
                for (int i = 0; i < n; i++) out[i] = longs[i];
                break;
            case UINT8:
                for (int i = 0; i < n; i++) out[i] = bytes[i] & 0xff;
                break;
            case INT8:
                for (int i = 0; i < n; i++) out[i] = bytes[i];
                break;
            default:
                throw new IllegalArgumentException("String tensor cannot be converted to numbers.");
        }
        return out;
    }

    Object scalarAt(int index) {
        int n = elementCount();
        if (index < 0 || index >= n) {
            throw new IllegalArgumentException("Scalar index out of range: " + index);
        }
        switch (dtype) {
            case FLOAT32:
                double d = floats[index];
                if (!Double.isFinite(d)) throw new IllegalArgumentException("Model output is not finite.");
                return d;
            case INT32: return (long) ints[index];
            case INT64: return longs[index];
            case UINT8: return (long) (bytes[index] & 0xff);
            case INT8: return (long) bytes[index];
            case STRING: return strings[index];
            default: throw new IllegalStateException();
        }
    }

    Object toDisplayValue() {
        int n = elementCount();
        if (shape.length == 0 || n == 1) {
            return scalarAt(0);
        }
        List<Object> list = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            list.add(scalarAt(i));
        }
        return list;
    }
}
