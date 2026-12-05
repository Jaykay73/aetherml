package dev.aether.mobile;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.hardware.Camera;
import android.graphics.ImageFormat;
import android.os.Bundle;
import android.os.SystemClock;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.widget.LinearLayout;
import android.widget.TextView;
import java.io.IOException;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

@SuppressWarnings("deprecation")
public final class ScanActivity extends Activity implements SurfaceHolder.Callback {
    private final ExecutorService decoder = Executors.newSingleThreadExecutor();
    private final AtomicBoolean decoding = new AtomicBoolean();
    private Camera camera;
    private SurfaceHolder surface;
    private TextView hint;
    private long lastFrame;
    private byte[] scanPixels;
    private boolean resumed;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        int padding = (int) (20 * getResources().getDisplayMetrics().density);
        layout.setPadding(padding, padding * 2, padding, padding);
        hint = new TextView(this);
        hint.setTextSize(20);
        hint.setText("Point the camera at the project QR code on your laptop.");
        layout.addView(hint);
        SurfaceView preview = new SurfaceView(this);
        preview.getHolder().addCallback(this);
        layout.addView(preview, new LinearLayout.LayoutParams(-1, 0, 1));
        setContentView(layout);
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[] {Manifest.permission.CAMERA}, 1);
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        resumed = true;
        startCamera();
    }

    @Override
    protected void onPause() {
        resumed = false;
        stopCamera();
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        decoder.shutdownNow();
        super.onDestroy();
    }

    @Override
    public void onRequestPermissionsResult(int request, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(request, permissions, results);
        if (results.length > 0 && results[0] == PackageManager.PERMISSION_GRANTED) {
            startCamera();
        } else {
            hint.setText("Allow camera access to scan. You can also open a saved QR image.");
        }
    }

    @Override
    public void surfaceCreated(SurfaceHolder holder) {
        surface = holder;
        startCamera();
    }

    @Override
    public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {}

    @Override
    public void surfaceDestroyed(SurfaceHolder holder) {
        stopCamera();
        surface = null;
    }

    private void startCamera() {
        if (!resumed || camera != null || surface == null
                || checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            return;
        }
        try {
            Camera.CameraInfo info = new Camera.CameraInfo();
            int id = 0;
            for (int i = 0; i < Camera.getNumberOfCameras(); i++) {
                Camera.getCameraInfo(i, info);
                if (info.facing == Camera.CameraInfo.CAMERA_FACING_BACK) {
                    id = i;
                    break;
                }
            }
            Camera.getCameraInfo(id, info);
            camera = Camera.open(id);
            Camera.Parameters parameters = camera.getParameters();
            parameters.setPreviewFormat(ImageFormat.NV21);
            List<String> focus = parameters.getSupportedFocusModes();
            if (focus != null && focus.contains(Camera.Parameters.FOCUS_MODE_CONTINUOUS_PICTURE)) {
                parameters.setFocusMode(Camera.Parameters.FOCUS_MODE_CONTINUOUS_PICTURE);
            }
            camera.setParameters(parameters);
            Camera.Size size = parameters.getPreviewSize();
            int rotation = getWindowManager().getDefaultDisplay().getRotation() * 90;
            camera.setDisplayOrientation(info.facing == Camera.CameraInfo.CAMERA_FACING_FRONT
                    ? (720 - info.orientation - rotation) % 360 : (info.orientation - rotation + 360) % 360);
            camera.setPreviewDisplay(surface);
            camera.addCallbackBuffer(new byte[(size.width * size.height * 3 + 1) / 2]);
            camera.setPreviewCallbackWithBuffer((frame, source) -> {
                if (source == camera && frame != null) {
                    checkFrame(frame, size.width, size.height, source);
                    source.addCallbackBuffer(frame);
                }
            });
            camera.startPreview();
        } catch (IOException | RuntimeException error) {
            stopCamera();
            hint.setText("The camera is unavailable. Go back and open a saved QR image.");
        }
    }

    private void checkFrame(byte[] frame, int width, int height, Camera source) {
        long now = SystemClock.elapsedRealtime();
        if (frame.length < width * height || now - lastFrame < 220 || !decoding.compareAndSet(false, true)) {
            return;
        }
        lastFrame = now;
        if (scanPixels == null || scanPixels.length != width * height) scanPixels = new byte[width * height];
        byte[] luminance = scanPixels;
        System.arraycopy(frame, 0, luminance, 0, luminance.length);
        decoder.submit(() -> {
            try {
                String value = Pairing.decode(luminance, width, height);
                Pairing.parse(value);
                runOnUiThread(() -> {
                    if (camera == source && !isFinishing()) {
                        stopCamera();
                        setResult(RESULT_OK, new Intent().putExtra("pairing", value));
                        finish();
                    }
                });
            } catch (Exception ignored) {
                // Keep scanning until the frame contains an Aether project QR.
            } finally {
                decoding.set(false);
            }
        });
    }

    private void stopCamera() {
        if (camera != null) {
            camera.setPreviewCallbackWithBuffer(null);
            camera.release();
            camera = null;
        }
    }
}
