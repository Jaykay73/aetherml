package dev.aether.mobile;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import androidx.exifinterface.media.ExifInterface;
import java.io.File;
import java.io.IOException;
import java.util.Map;
import org.json.JSONArray;

/** Decodes bounded JPEG/PNG images with explicit orientation handling and delegates pixel math to NativeOps. */
final class AndroidImageDecoder {
    private AndroidImageDecoder() {}

    static Object[] decodeAndPreprocess(File file, JSONArray allowedFormats, String orientation,
            Map<String, Object> step) throws IOException {
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        BitmapFactory.decodeFile(file.getPath(), bounds);
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0 || bounds.outMimeType == null) {
            throw new IOException("Choose a readable JPEG or PNG image.");
        }
        String format;
        if ("image/jpeg".equalsIgnoreCase(bounds.outMimeType)) {
            format = "jpeg";
        } else if ("image/png".equalsIgnoreCase(bounds.outMimeType)) {
            format = "png";
        } else {
            throw new IOException("Choose a JPEG or PNG supported by this project.");
        }
        if (!TabularInputs.containsSafe(allowedFormats, format)) {
            throw new IOException("Choose a JPEG or PNG supported by this project.");
        }
        if ((long) bounds.outWidth * bounds.outHeight > CompatibilityChecker.MAX_IMAGE_PIXELS) {
            throw new IOException("Choose an image of 12 megapixels or less.");
        }

        BitmapFactory.Options decodeOptions = new BitmapFactory.Options();
        decodeOptions.inPreferredConfig = Bitmap.Config.ARGB_8888;
        Bitmap decoded = BitmapFactory.decodeFile(file.getPath(), decodeOptions);
        if (decoded == null) {
            throw new IOException("Could not decode the selected image.");
        }
        Bitmap prepared = decoded;
        try {
            if ("exif".equals(orientation)) {
                Matrix matrix = exifMatrix(file);
                if (!matrix.isIdentity()) {
                    Bitmap rotated = Bitmap.createBitmap(decoded, 0, 0, decoded.getWidth(), decoded.getHeight(), matrix, true);
                    if (rotated != decoded) {
                        decoded.recycle();
                        prepared = rotated;
                    }
                }
            }
            int w = prepared.getWidth();
            int h = prepared.getHeight();
            if ((long) w * h > CompatibilityChecker.MAX_IMAGE_PIXELS) {
                throw new IOException("Choose an image of 12 megapixels or less.");
            }
            int[] argb = new int[w * h];
            prepared.getPixels(argb, 0, w, 0, 0, w, h);
            prepared.recycle();
            prepared = null;
            return NativeOps.preprocessPixelsWithMeta(argb, w, h, step);
        } finally {
            if (prepared != null) {
                prepared.recycle();
            }
        }
    }

    private static Matrix exifMatrix(File file) throws IOException {
        ExifInterface exif = new ExifInterface(file);
        int tag = exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL);
        Matrix matrix = new Matrix();
        switch (tag) {
            case ExifInterface.ORIENTATION_FLIP_HORIZONTAL:
                matrix.setScale(-1, 1);
                break;
            case ExifInterface.ORIENTATION_ROTATE_180:
                matrix.setRotate(180);
                break;
            case ExifInterface.ORIENTATION_FLIP_VERTICAL:
                matrix.setRotate(180);
                matrix.postScale(-1, 1);
                break;
            case ExifInterface.ORIENTATION_TRANSPOSE:
                matrix.setRotate(90);
                matrix.postScale(-1, 1);
                break;
            case ExifInterface.ORIENTATION_ROTATE_90:
                matrix.setRotate(90);
                break;
            case ExifInterface.ORIENTATION_TRANSVERSE:
                matrix.setRotate(-90);
                matrix.postScale(-1, 1);
                break;
            case ExifInterface.ORIENTATION_ROTATE_270:
                matrix.setRotate(-90);
                break;
            default:
                break;
        }
        return matrix;
    }
}
