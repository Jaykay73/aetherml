package dev.aether.mobile;

import android.Manifest;
import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.ImageFormat;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.SystemClock;
import android.util.Size;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.widget.LinearLayout;
import android.widget.TextView;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/** Camera2-backed project QR scanner streaming YUV_420_888 luminance frames to ZXing. */
public final class ScanActivity extends Activity implements SurfaceHolder.Callback {
    private final ExecutorService decoder = Executors.newSingleThreadExecutor();
    private final AtomicBoolean decoding = new AtomicBoolean();
    private CameraManager cameraManager;
    private CameraDevice cameraDevice;
    private CameraCaptureSession captureSession;
    private ImageReader imageReader;
    private HandlerThread cameraThread;
    private Handler cameraHandler;
    private SurfaceHolder surfaceHolder;
    private TextView hint;
    private long lastFrame;
    private boolean resumed;
    private Size previewSize = new Size(1280, 720);

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        cameraManager = (CameraManager) getSystemService(Context.CAMERA_SERVICE);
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
        startBackgroundThread();
        openCameraIfReady();
    }

    @Override
    protected void onPause() {
        resumed = false;
        closeCamera();
        stopBackgroundThread();
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        closeCamera();
        stopBackgroundThread();
        decoder.shutdownNow();
        super.onDestroy();
    }

    @Override
    public void onRequestPermissionsResult(int request, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(request, permissions, results);
        if (results.length > 0 && results[0] == PackageManager.PERMISSION_GRANTED) {
            openCameraIfReady();
        } else {
            hint.setText("Allow camera access to scan. You can also open a saved QR image.");
        }
    }

    @Override
    public void surfaceCreated(SurfaceHolder holder) {
        surfaceHolder = holder;
        openCameraIfReady();
    }

    @Override
    public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {}

    @Override
    public void surfaceDestroyed(SurfaceHolder holder) {
        closeCamera();
        surfaceHolder = null;
    }

    private void startBackgroundThread() {
        if (cameraThread == null) {
            cameraThread = new HandlerThread("AetherScanCamera");
            cameraThread.start();
            cameraHandler = new Handler(cameraThread.getLooper());
        }
    }

    private void stopBackgroundThread() {
        if (cameraThread != null) {
            cameraThread.quitSafely();
            try {
                cameraThread.join(1000);
            } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
            cameraThread = null;
            cameraHandler = null;
        }
    }

    private String chooseBackCameraId() throws CameraAccessException {
        if (cameraManager == null) return null;
        String[] ids = cameraManager.getCameraIdList();
        String fallback = ids.length > 0 ? ids[0] : null;
        for (String id : ids) {
            CameraCharacteristics chars = cameraManager.getCameraCharacteristics(id);
            Integer facing = chars.get(CameraCharacteristics.LENS_FACING);
            if (facing != null && facing == CameraCharacteristics.LENS_FACING_BACK) {
                return id;
            }
        }
        return fallback;
    }

    private static Size chooseStreamSize(CameraCharacteristics chars) {
        StreamConfigurationMap map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
        if (map == null) return new Size(1280, 720);
        Size[] sizes = map.getOutputSizes(ImageFormat.YUV_420_888);
        if (sizes == null || sizes.length == 0) return new Size(1280, 720);
        Size best = sizes[0];
        int targetArea = 1280 * 720;
        int bestDiff = Integer.MAX_VALUE;
        for (Size s : sizes) {
            if (s.getWidth() < 640 || s.getHeight() < 480 || s.getWidth() > 1920) continue;
            int diff = Math.abs(s.getWidth() * s.getHeight() - targetArea);
            if (diff < bestDiff) {
                bestDiff = diff;
                best = s;
            }
        }
        return best;
    }

    private void openCameraIfReady() {
        if (!resumed || cameraDevice != null || surfaceHolder == null || cameraHandler == null
                || checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            return;
        }
        try {
            String cameraId = chooseBackCameraId();
            if (cameraId == null) {
                hint.setText("No camera is available on this device.");
                return;
            }
            CameraCharacteristics chars = cameraManager.getCameraCharacteristics(cameraId);
            previewSize = chooseStreamSize(chars);
            imageReader = ImageReader.newInstance(previewSize.getWidth(), previewSize.getHeight(), ImageFormat.YUV_420_888, 2);
            imageReader.setOnImageAvailableListener(reader -> {
                try (Image image = reader.acquireLatestImage()) {
                    if (image != null) {
                        processImage(image);
                    }
                } catch (RuntimeException ignored) {
                    // Frame dropped during teardown.
                }
            }, cameraHandler);

            cameraManager.openCamera(cameraId, new CameraDevice.StateCallback() {
                @Override
                public void onOpened(CameraDevice device) {
                    if (!resumed) {
                        device.close();
                        return;
                    }
                    cameraDevice = device;
                    createPreviewSession();
                }

                @Override
                public void onDisconnected(CameraDevice device) {
                    device.close();
                    if (cameraDevice == device) cameraDevice = null;
                }

                @Override
                public void onError(CameraDevice device, int error) {
                    device.close();
                    if (cameraDevice == device) cameraDevice = null;
                    runOnUiThread(() -> hint.setText("The camera is unavailable. Go back and open a saved QR image."));
                }
            }, cameraHandler);
        } catch (CameraAccessException | RuntimeException error) {
            closeCamera();
            hint.setText("The camera is unavailable. Go back and open a saved QR image.");
        }
    }

    @SuppressWarnings("deprecation")
    private void createPreviewSession() {
        if (cameraDevice == null || surfaceHolder == null || imageReader == null) return;
        Surface previewSurface = surfaceHolder.getSurface();
        if (previewSurface == null || !previewSurface.isValid()) return;
        Surface readerSurface = imageReader.getSurface();
        try {
            cameraDevice.createCaptureSession(Arrays.asList(previewSurface, readerSurface),
                    new CameraCaptureSession.StateCallback() {
                        @Override
                        public void onConfigured(CameraCaptureSession session) {
                            if (cameraDevice == null || !resumed) {
                                session.close();
                                return;
                            }
                            captureSession = session;
                            try {
                                CaptureRequest.Builder req = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
                                req.addTarget(previewSurface);
                                req.addTarget(readerSurface);
                                req.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
                                session.setRepeatingRequest(req.build(), null, cameraHandler);
                            } catch (CameraAccessException | RuntimeException ignored) {
                                runOnUiThread(() -> hint.setText("Could not start camera preview."));
                            }
                        }

                        @Override
                        public void onConfigureFailed(CameraCaptureSession session) {
                            runOnUiThread(() -> hint.setText("The camera is unavailable. Go back and open a saved QR image."));
                        }
                    }, cameraHandler);
        } catch (CameraAccessException | RuntimeException error) {
            runOnUiThread(() -> hint.setText("The camera is unavailable. Go back and open a saved QR image."));
        }
    }

    private void processImage(Image image) {
        long now = SystemClock.elapsedRealtime();
        if (now - lastFrame < 200 || !decoding.compareAndSet(false, true)) {
            return;
        }
        lastFrame = now;
        int width = image.getWidth();
        int height = image.getHeight();
        Image.Plane yPlane = image.getPlanes()[0];
        ByteBuffer yBuf = yPlane.getBuffer();
        int rowStride = yPlane.getRowStride();
        int pixelStride = yPlane.getPixelStride();
        byte[] luminance = new byte[width * height];
        if (pixelStride == 1 && rowStride == width) {
            yBuf.get(luminance, 0, luminance.length);
        } else {
            byte[] rowData = new byte[rowStride];
            for (int y = 0; y < height; y++) {
                int remaining = Math.min(rowStride, yBuf.remaining());
                yBuf.get(rowData, 0, remaining);
                int dstRow = y * width;
                for (int x = 0; x < width; x++) {
                    luminance[dstRow + x] = rowData[x * pixelStride];
                }
            }
        }

        CameraDevice owner = cameraDevice;
        decoder.submit(() -> {
            try {
                String value = Pairing.decode(luminance, width, height);
                Pairing.parse(value);
                runOnUiThread(() -> {
                    if (cameraDevice == owner && !isFinishing()) {
                        closeCamera();
                        setResult(RESULT_OK, new Intent().putExtra("pairing", value));
                        finish();
                    }
                });
            } catch (Exception ignored) {
                // Keep scanning until a valid Aether pairing QR appears in frame.
            } finally {
                decoding.set(false);
            }
        });
    }

    private void closeCamera() {
        if (captureSession != null) {
            try {
                captureSession.close();
            } catch (RuntimeException ignored) {
                // Best-effort session cleanup.
            }
            captureSession = null;
        }
        if (cameraDevice != null) {
            cameraDevice.close();
            cameraDevice = null;
        }
        if (imageReader != null) {
            imageReader.close();
            imageReader = null;
        }
    }
}
