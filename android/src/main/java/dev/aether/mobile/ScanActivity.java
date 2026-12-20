package dev.aether.mobile;

import android.Manifest;
import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.ImageFormat;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.PorterDuff;
import android.graphics.PorterDuffXfermode;
import android.graphics.RectF;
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
import android.view.Gravity;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.View;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.core.view.WindowInsetsControllerCompat;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/** Camera2-backed project QR scanner with aspect-preserved preview, viewfinder, and torch toggle. */
public final class ScanActivity extends Activity implements SurfaceHolder.Callback {
    private final ExecutorService decoder = Executors.newSingleThreadExecutor();
    private final AtomicBoolean decoding = new AtomicBoolean();
    private final Object cameraLock = new Object();
    private CameraManager cameraManager;
    private CameraDevice cameraDevice;
    private CameraCaptureSession captureSession;
    private ImageReader imageReader;
    private HandlerThread cameraThread;
    private Handler cameraHandler;
    private FrameLayout previewStage;
    private SurfaceView preview;
    private SurfaceHolder surfaceHolder;
    private TextView hint;
    private Button torchBtn;
    private long lastFrame;
    private volatile boolean resumed;
    private volatile boolean flashAvailable;
    private volatile boolean torchOn;
    private boolean cameraOpening;
    private Size previewSize = new Size(1280, 720);

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        cameraManager = (CameraManager) getSystemService(Context.CAMERA_SERVICE);

        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(AppTheme.NAVY);

        previewStage = new FrameLayout(this);
        previewStage.setBackgroundColor(AppTheme.NAVY);
        preview = new SurfaceView(this);
        preview.getHolder().addCallback(this);
        FrameLayout.LayoutParams pvLp = new FrameLayout.LayoutParams(-1, -1, Gravity.CENTER);
        previewStage.addView(preview, pvLp);
        root.addView(previewStage, new FrameLayout.LayoutParams(-1, -1));

        root.addView(new ViewfinderOverlay(this), new FrameLayout.LayoutParams(-1, -1));

        LinearLayout overlay = new LinearLayout(this);
        overlay.setOrientation(LinearLayout.VERTICAL);
        ViewCompat.setOnApplyWindowInsetsListener(overlay, (view, insets) -> {
            Insets bars = insets.getInsets(
                    WindowInsetsCompat.Type.systemBars() | WindowInsetsCompat.Type.displayCutout());
            view.setPadding(
                    AppTheme.dp(this, 16) + bars.left,
                    AppTheme.dp(this, 12) + bars.top,
                    AppTheme.dp(this, 16) + bars.right,
                    AppTheme.dp(this, 20) + bars.bottom);
            return insets;
        });

        // Top controls bar
        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);

        Button closeBtn = overlayButton("Close", () -> finish());
        topBar.addView(closeBtn);

        View spacer = new View(this);
        topBar.addView(spacer, new LinearLayout.LayoutParams(0, 1, 1f));

        torchBtn = overlayButton("Flash", this::toggleTorch);
        torchBtn.setVisibility(View.GONE);
        topBar.addView(torchBtn);

        overlay.addView(topBar);
        overlay.addView(new View(this), new LinearLayout.LayoutParams(1, 0, 1f));

        hint = AppTheme.text(this, "Point at the AetherML QR code on your laptop.", 14, 0xFFF8FAFC, true);
        hint.setGravity(Gravity.CENTER);
        hint.setBackground(AppTheme.bordered(this, 0xCC051120, 0x55F8FAFC, 1, 12));
        hint.setPadding(AppTheme.dp(this, 16), AppTheme.dp(this, 12),
                AppTheme.dp(this, 16), AppTheme.dp(this, 12));
        overlay.addView(hint, new LinearLayout.LayoutParams(-1, -2));

        root.addView(overlay, new FrameLayout.LayoutParams(-1, -1));
        setContentView(root);
        configureDarkBars();
        ViewCompat.requestApplyInsets(overlay);

        previewStage.addOnLayoutChangeListener((v, l, t, r, b, ol, ot, or, ob) -> updatePreviewBounds());

        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[] {Manifest.permission.CAMERA}, 1);
        }
    }

    private Button overlayButton(String label, Runnable action) {
        Button b = new Button(this);
        b.setAllCaps(false);
        b.setText(label);
        b.setTextSize(14);
        b.setTextColor(0xFFF8FAFC);
        b.setBackground(AppTheme.bordered(this, 0xB3051120, 0x66F8FAFC, 1, 10));
        b.setMinHeight(AppTheme.dp(this, 48));
        b.setMinimumHeight(AppTheme.dp(this, 48));
        b.setMinimumWidth(AppTheme.dp(this, 76));
        b.setPadding(AppTheme.dp(this, 14), AppTheme.dp(this, 6), AppTheme.dp(this, 14), AppTheme.dp(this, 6));
        b.setOnClickListener(v -> action.run());
        return b;
    }

    private void configureDarkBars() {
        View decor = getWindow().getDecorView();
        if (decor == null) return;
        WindowInsetsControllerCompat controller = WindowCompat.getInsetsController(getWindow(), decor);
        controller.setAppearanceLightStatusBars(false);
        controller.setAppearanceLightNavigationBars(false);
    }

    private void updatePreviewBounds() {
        if (previewStage == null || preview == null) return;
        int vw = previewStage.getWidth();
        int vh = previewStage.getHeight();
        if (vw <= 0 || vh <= 0 || previewSize.getWidth() <= 0 || previewSize.getHeight() <= 0) return;

        // Camera sensor sizes are landscape (w > h); swap in portrait for center-crop fit.
        boolean portrait = vh >= vw;
        double streamW = portrait ? previewSize.getHeight() : previewSize.getWidth();
        double streamH = portrait ? previewSize.getWidth() : previewSize.getHeight();
        double viewRatio = (double) vw / vh;
        double streamRatio = streamW / streamH;

        int targetW;
        int targetH;
        if (viewRatio > streamRatio) {
            targetW = vw;
            targetH = (int) Math.round(vw / streamRatio);
        } else {
            targetH = vh;
            targetW = (int) Math.round(vh * streamRatio);
        }
        FrameLayout.LayoutParams lp = new FrameLayout.LayoutParams(targetW, targetH, Gravity.CENTER);
        if (preview.getLayoutParams() == null
                || preview.getLayoutParams().width != targetW
                || preview.getLayoutParams().height != targetH) {
            preview.setLayoutParams(lp);
        }
    }

    private void updateTorchButtonUi() {
        if (torchBtn == null) return;
        torchBtn.setText(torchOn ? "Flash on" : "Flash");
        torchBtn.setTextColor(torchOn ? AppTheme.VERMILION : 0xFFF8FAFC);
    }

    private void toggleTorch() {
        Handler handler;
        synchronized (cameraLock) {
            if (!flashAvailable || captureSession == null || cameraDevice == null
                    || surfaceHolder == null || cameraHandler == null) {
                return;
            }
            torchOn = !torchOn;
            handler = cameraHandler;
        }
        updateTorchButtonUi();
        handler.post(this::applyRepeatingRequest);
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
        torchOn = false;
        updateTorchButtonUi();
        closeCamera();
        stopBackgroundThread();
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        resumed = false;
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
            hint.setText("Allow camera access to scan, or go back and open a saved QR image.");
        }
    }

    @Override
    public void surfaceCreated(SurfaceHolder holder) {
        synchronized (cameraLock) {
            surfaceHolder = holder;
        }
        openCameraIfReady();
    }

    @Override
    public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {}

    @Override
    public void surfaceDestroyed(SurfaceHolder holder) {
        closeCamera();
        synchronized (cameraLock) {
            if (surfaceHolder == holder) {
                surfaceHolder = null;
            }
        }
    }

    private void startBackgroundThread() {
        synchronized (cameraLock) {
            if (cameraThread == null) {
                cameraThread = new HandlerThread("AetherScanCamera");
                cameraThread.start();
                cameraHandler = new Handler(cameraThread.getLooper());
            }
        }
    }

    private void stopBackgroundThread() {
        HandlerThread threadToStop;
        synchronized (cameraLock) {
            threadToStop = cameraThread;
            cameraThread = null;
            cameraHandler = null;
        }
        if (threadToStop != null) {
            threadToStop.quitSafely();
            try {
                threadToStop.join(1000);
            } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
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
        Handler handler;
        synchronized (cameraLock) {
            if (!resumed || cameraOpening || cameraDevice != null || surfaceHolder == null || cameraHandler == null
                    || checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
                return;
            }
            cameraOpening = true;
            handler = cameraHandler;
        }
        try {
            String cameraId = chooseBackCameraId();
            if (cameraId == null) {
                synchronized (cameraLock) {
                    cameraOpening = false;
                }
                runOnUiThread(() -> hint.setText("No camera is available on this device."));
                return;
            }
            CameraCharacteristics chars = cameraManager.getCameraCharacteristics(cameraId);
            previewSize = chooseStreamSize(chars);
            Boolean hasFlash = chars.get(CameraCharacteristics.FLASH_INFO_AVAILABLE);
            flashAvailable = Boolean.TRUE.equals(hasFlash);
            runOnUiThread(() -> {
                updatePreviewBounds();
                if (torchBtn != null) {
                    torchBtn.setVisibility(flashAvailable ? View.VISIBLE : View.GONE);
                    updateTorchButtonUi();
                }
            });

            ImageReader reader = ImageReader.newInstance(
                    previewSize.getWidth(), previewSize.getHeight(), ImageFormat.YUV_420_888, 2);
            reader.setOnImageAvailableListener(r -> {
                try (Image image = r.acquireLatestImage()) {
                    if (image != null) {
                        processImage(image);
                    }
                } catch (RuntimeException ignored) {
                    // Frame dropped during teardown.
                }
            }, handler);
            synchronized (cameraLock) {
                if (!resumed) {
                    cameraOpening = false;
                    reader.close();
                    return;
                }
                if (imageReader != null) {
                    imageReader.close();
                }
                imageReader = reader;
            }

            cameraManager.openCamera(cameraId, new CameraDevice.StateCallback() {
                @Override
                public void onOpened(CameraDevice device) {
                    synchronized (cameraLock) {
                        cameraOpening = false;
                        if (!resumed) {
                            device.close();
                            closeCamera();
                            return;
                        }
                        cameraDevice = device;
                    }
                    createPreviewSession();
                }

                @Override
                public void onDisconnected(CameraDevice device) {
                    synchronized (cameraLock) {
                        cameraOpening = false;
                        if (cameraDevice == device) {
                            closeCamera();
                        } else {
                            device.close();
                        }
                    }
                }

                @Override
                public void onError(CameraDevice device, int error) {
                    synchronized (cameraLock) {
                        cameraOpening = false;
                        if (cameraDevice == device || cameraDevice == null) {
                            if (cameraDevice != device) {
                                device.close();
                            }
                            closeCamera();
                        } else {
                            device.close();
                        }
                    }
                    runOnUiThread(() -> hint.setText("The camera is unavailable. Go back and open a saved QR image."));
                }
            }, handler);
        } catch (CameraAccessException | RuntimeException error) {
            closeCamera();
            runOnUiThread(() -> hint.setText("The camera is unavailable. Go back and open a saved QR image."));
        }
    }

    @SuppressWarnings("deprecation")
    private void createPreviewSession() {
        CameraDevice device;
        Surface previewSurface;
        Surface readerSurface;
        Handler handler;
        synchronized (cameraLock) {
            if (cameraDevice == null || surfaceHolder == null || imageReader == null || cameraHandler == null) return;
            previewSurface = surfaceHolder.getSurface();
            if (previewSurface == null || !previewSurface.isValid()) return;
            readerSurface = imageReader.getSurface();
            device = cameraDevice;
            handler = cameraHandler;
        }
        try {
            device.createCaptureSession(Arrays.asList(previewSurface, readerSurface),
                    new CameraCaptureSession.StateCallback() {
                        @Override
                        public void onConfigured(CameraCaptureSession session) {
                            synchronized (cameraLock) {
                                if (cameraDevice != device || !resumed) {
                                    session.close();
                                    return;
                                }
                                captureSession = session;
                            }
                            applyRepeatingRequest();
                        }

                        @Override
                        public void onConfigureFailed(CameraCaptureSession session) {
                            session.close();
                            closeCamera();
                            runOnUiThread(() -> hint.setText("The camera is unavailable. Go back and open a saved QR image."));
                        }
                    }, handler);
        } catch (CameraAccessException | RuntimeException error) {
            closeCamera();
            runOnUiThread(() -> hint.setText("The camera is unavailable. Go back and open a saved QR image."));
        }
    }

    private void applyRepeatingRequest() {
        synchronized (cameraLock) {
            if (cameraDevice == null || captureSession == null || surfaceHolder == null
                    || imageReader == null || cameraHandler == null) {
                return;
            }
            Surface previewSurface = surfaceHolder.getSurface();
            if (previewSurface == null || !previewSurface.isValid()) return;
            Surface readerSurface = imageReader.getSurface();
            try {
                CaptureRequest.Builder req = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
                req.addTarget(previewSurface);
                req.addTarget(readerSurface);
                req.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
                req.set(CaptureRequest.FLASH_MODE,
                        torchOn ? CaptureRequest.FLASH_MODE_TORCH : CaptureRequest.FLASH_MODE_OFF);
                captureSession.setRepeatingRequest(req.build(), null, cameraHandler);
            } catch (CameraAccessException | RuntimeException ignored) {
                runOnUiThread(() -> hint.setText("Could not start camera preview."));
            }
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

        final CameraDevice owner;
        synchronized (cameraLock) {
            owner = cameraDevice;
        }
        if (owner == null) {
            decoding.set(false);
            return;
        }
        decoder.submit(() -> {
            try {
                String value = Pairing.decode(luminance, width, height);
                Pairing.parse(value);
                runOnUiThread(() -> {
                    boolean active;
                    synchronized (cameraLock) {
                        active = (cameraDevice == owner);
                    }
                    if (active && !isFinishing()) {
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
        synchronized (cameraLock) {
            cameraOpening = false;
            if (captureSession != null) {
                try {
                    captureSession.close();
                } catch (RuntimeException ignored) {
                    // Best-effort session cleanup.
                }
                captureSession = null;
            }
            if (cameraDevice != null) {
                try {
                    cameraDevice.close();
                } catch (RuntimeException ignored) {
                    // Best-effort device cleanup.
                }
                cameraDevice = null;
            }
            if (imageReader != null) {
                try {
                    imageReader.close();
                } catch (RuntimeException ignored) {
                    // Best-effort reader cleanup.
                }
                imageReader = null;
            }
        }
    }

    /** Translucent scrim with Pinned Finder corner brackets (3 white + 1 vermilion). */
    private static final class ViewfinderOverlay extends View {
        private final Paint scrimPaint = new Paint();
        private final Paint clearPaint = new Paint();
        private final Paint cornerPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint pinPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final RectF box = new RectF();
        private final Path path = new Path();

        ViewfinderOverlay(Context context) {
            super(context);
            setLayerType(LAYER_TYPE_HARDWARE, null);
            scrimPaint.setColor(0x88051120);
            clearPaint.setXfermode(new PorterDuffXfermode(PorterDuff.Mode.CLEAR));

            float stroke = AppTheme.dp(context, 4);
            cornerPaint.setStyle(Paint.Style.STROKE);
            cornerPaint.setStrokeWidth(stroke);
            cornerPaint.setStrokeCap(Paint.Cap.SQUARE);
            cornerPaint.setColor(0xFFF8FAFC);

            pinPaint.setStyle(Paint.Style.FILL);
            pinPaint.setColor(AppTheme.VERMILION);
        }

        @Override
        protected void onDraw(Canvas canvas) {
            super.onDraw(canvas);
            int w = getWidth();
            int h = getHeight();
            float size = Math.min(w, h) * 0.66f;
            float left = (w - size) / 2f;
            float top = (h - size) * 0.45f;
            float right = left + size;
            float bottom = top + size;
            float r = AppTheme.dp(getContext(), 12);
            float arm = Math.min(AppTheme.dp(getContext(), 28), size * 0.22f);

            canvas.drawRect(0, 0, w, h, scrimPaint);
            box.set(left, top, right, bottom);
            canvas.drawRoundRect(box, r, r, clearPaint);

            // Top-left, top-right, bottom-left brackets in paper white
            path.reset();
            path.moveTo(left, top + arm);
            path.lineTo(left, top);
            path.lineTo(left + arm, top);

            path.moveTo(right - arm, top);
            path.lineTo(right, top);
            path.lineTo(right, top + arm);

            path.moveTo(left, bottom - arm);
            path.lineTo(left, bottom);
            path.lineTo(left + arm, bottom);
            canvas.drawPath(path, cornerPaint);

            // Bottom-right signal vermilion anchor square (Pinned Finder signature)
            float pin = AppTheme.dp(getContext(), 16);
            canvas.drawRect(right - pin, bottom - pin, right, bottom, pinPaint);
        }
    }
}
