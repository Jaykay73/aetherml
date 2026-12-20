package dev.aether.mobile;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.RectF;
import androidx.exifinterface.media.ExifInterface;
import java.io.File;
import java.io.IOException;
import java.util.Locale;
import org.json.JSONArray;
import org.json.JSONObject;

/** Renders object detection bounding boxes and class score tags onto a bitmap copy. */
final class DetectionOverlay {
    private static final int[] PALETTE = new int[] {
            0xffE0531F, 0xff0D5EA8, 0xff1D8F62, 0xffB86B00, 0xff7B3FA0, 0xff008080
    };

    private DetectionOverlay() {}

    static Bitmap render(File imageFile, String orientation, JSONArray boxes, int maxWidth) throws IOException {
        if (imageFile == null || !imageFile.isFile() || boxes == null) {
            return null;
        }
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        BitmapFactory.decodeFile(imageFile.getPath(), bounds);
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
            return null;
        }
        BitmapFactory.Options opts = new BitmapFactory.Options();
        opts.inSampleSize = 1;
        int largest = Math.max(bounds.outWidth, bounds.outHeight);
        while (largest / opts.inSampleSize > maxWidth) {
            opts.inSampleSize *= 2;
        }
        Bitmap raw = BitmapFactory.decodeFile(imageFile.getPath(), opts);
        if (raw == null) {
            return null;
        }
        Bitmap prepared = raw;
        boolean swapsAxes = false;
        try {
            if ("exif".equals(orientation)) {
                ExifInterface exif = new ExifInterface(imageFile);
                int tag = exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL);
                Matrix matrix = new Matrix();
                switch (tag) {
                    case ExifInterface.ORIENTATION_FLIP_HORIZONTAL:
                        matrix.setScale(-1f, 1f);
                        break;
                    case ExifInterface.ORIENTATION_ROTATE_180:
                        matrix.setRotate(180f);
                        break;
                    case ExifInterface.ORIENTATION_FLIP_VERTICAL:
                        matrix.setRotate(180f);
                        matrix.postScale(-1f, 1f);
                        break;
                    case ExifInterface.ORIENTATION_TRANSPOSE:
                        matrix.setRotate(90f);
                        matrix.postScale(-1f, 1f);
                        swapsAxes = true;
                        break;
                    case ExifInterface.ORIENTATION_ROTATE_90:
                        matrix.setRotate(90f);
                        swapsAxes = true;
                        break;
                    case ExifInterface.ORIENTATION_TRANSVERSE:
                        matrix.setRotate(-90f);
                        matrix.postScale(-1f, 1f);
                        swapsAxes = true;
                        break;
                    case ExifInterface.ORIENTATION_ROTATE_270:
                        matrix.setRotate(-90f);
                        swapsAxes = true;
                        break;
                    default:
                        break;
                }
                if (!matrix.isIdentity()) {
                    Bitmap rotated = Bitmap.createBitmap(raw, 0, 0, raw.getWidth(), raw.getHeight(), matrix, true);
                    if (rotated != raw) {
                        raw.recycle();
                        prepared = rotated;
                    }
                }
            }
            Bitmap canvasBmp = prepared.copy(Bitmap.Config.ARGB_8888, true);
            if (prepared != canvasBmp) {
                prepared.recycle();
            }
            prepared = null;
            if (canvasBmp == null) {
                return null;
            }
            return drawBoxes(canvasBmp, boxes, swapsAxes ? bounds.outHeight : bounds.outWidth,
                    swapsAxes ? bounds.outWidth : bounds.outHeight);
        } finally {
            if (prepared != null && !prepared.isRecycled()) {
                prepared.recycle();
            }
        }
    }

    private static Bitmap drawBoxes(Bitmap canvasBmp, JSONArray boxes, int origW, int origH) {
        int w = canvasBmp.getWidth();
        int h = canvasBmp.getHeight();
        boolean normalized = true;
        for (int i = 0; i < boxes.length(); i++) {
            JSONArray box = boxes.optJSONObject(i) == null ? null : boxes.optJSONObject(i).optJSONArray("box");
            if (box == null || box.length() != 4) continue;
            for (int j = 0; j < 4; j++) {
                if (Math.abs(box.optDouble(j, 0.0)) > 1.5) {
                    normalized = false;
                    break;
                }
            }
            if (!normalized) break;
        }

        Canvas canvas = new Canvas(canvasBmp);
        float stroke = Math.max(3f, Math.min(w, h) * 0.008f);
        float textSize = Math.max(20f, Math.min(w, h) * 0.042f);
        Paint boxPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        boxPaint.setStyle(Paint.Style.STROKE);
        boxPaint.setStrokeWidth(stroke);

        Paint bgPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        bgPaint.setStyle(Paint.Style.FILL);

        Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        textPaint.setColor(0xffffffff);
        textPaint.setTextSize(textSize);
        textPaint.setFakeBoldText(true);

        float scaleX = normalized ? w : (origW > 0 ? w / (float) origW : 1f);
        float scaleY = normalized ? h : (origH > 0 ? h / (float) origH : 1f);

        for (int i = 0; i < boxes.length(); i++) {
            JSONObject item = boxes.optJSONObject(i);
            if (item == null) continue;
            JSONArray coords = item.optJSONArray("box");
            if (coords == null || coords.length() != 4) continue;
            float x1 = Math.max(0f, Math.min(w, (float) coords.optDouble(0) * scaleX));
            float y1 = Math.max(0f, Math.min(h, (float) coords.optDouble(1) * scaleY));
            float x2 = Math.max(0f, Math.min(w, (float) coords.optDouble(2) * scaleX));
            float y2 = Math.max(0f, Math.min(h, (float) coords.optDouble(3) * scaleY));
            int color = PALETTE[i % PALETTE.length];
            boxPaint.setColor(color);
            bgPaint.setColor(color);
            canvas.drawRect(new RectF(x1, y1, x2, y2), boxPaint);

            String tagText = String.format(Locale.ROOT, "%s %.2f", item.optString("label"), item.optDouble("score"));
            float tw = textPaint.measureText(tagText);
            Paint.FontMetrics fm = textPaint.getFontMetrics();
            float th = fm.descent - fm.ascent;
            float pad = 8f;
            float top = Math.max(0f, y1 - th - pad * 1.5f);
            float right = Math.min(w, x1 + tw + pad * 2f);
            canvas.drawRect(new RectF(x1, top, right, top + th + pad * 1.5f), bgPaint);
            canvas.drawText(tagText, x1 + pad, top - fm.ascent + pad * 0.5f, textPaint);
        }
        return canvasBmp;
    }
}
