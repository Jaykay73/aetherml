package dev.aether.mobile;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ActivityNotFoundException;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.res.ColorStateList;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Rect;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.SystemClock;
import android.provider.MediaStore;
import android.provider.OpenableColumns;
import android.text.TextUtils;
import android.view.Gravity;
import android.view.View;
import android.view.WindowInsetsController;
import android.view.inputmethod.InputMethodManager;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.RadioButton;
import android.widget.RadioGroup;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;
import androidx.core.content.FileProvider;
import org.json.JSONArray;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.text.DateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.json.JSONException;
import org.json.JSONObject;

public final class MainActivity extends Activity {
    private static final int SCAN = 1;
    private static final int QR_IMAGE = 2;
    private static final int TEST_IMAGE = 3;
    private static final int EXPORT_RUN = 4;
    private static final int CAMERA_IMAGE = 5;
    private static final int TEST_AUDIO = 6;
    private static final int EVAL_CSV = 7;
    private static final int CAMERA_PERMISSION = 10;
    private static final int BENCHMARK_WARM_RUNS = 20;
    private static final int HOME = 0;
    private static final int PROJECTS = 1;
    private static final int HISTORY = 2;
    private static final int RUN_DETAIL = 3;
    private static final long IMAGE_LIMIT = 32L * 1024 * 1024;
    private static final int INK = AppTheme.INK;
    private static final int MUTED = AppTheme.MUTED;
    private static final int ACCENT = AppTheme.COBALT;
    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final List<Button> actions = new ArrayList<>();
    private ProjectStore store;
    private RunStore runStore;
    private Project project;
    private PipelineRunner runner;
    private TabularForm form;
    private TextView status;
    private ProgressBar busySpinner;
    private LinearLayout resultBoxContainer;
    private LinearLayout timelineContainer;
    private String exportId;
    private boolean busy;
    private int screen;
    private enum TestState { EDITING, RUNNING, RESULT, FAILED }
    private static final class PickerResult {
        final int request, result;
        final Intent data;

        PickerResult(int request, int result, Intent data) {
            this.request = request;
            this.result = result;
            this.data = data;
        }
    }

    private static final class TestSession {
        // Attached only on the main thread, including when a run outlives a configuration change.
        MainActivity view;
        PickerResult pendingPicker;
        String pendingDeepLink;
        String projectFolder;
        JSONObject draft;
        JSONObject submitted;
        RunStore.Record record;
        Bitmap overlayBitmap;
        String outcome;
        TestState state = TestState.EDITING;

        MainActivity activeView() {
            return view != null && view.project != null && !view.openingLibrary
                    && !view.isFinishing() && !view.isDestroyed() ? view : null;
        }
    }
    private TestSession session = new TestSession();
    private LinearLayout resultActions;
    private TextView previousInputs;
    private ImageView detectionPreview;
    private boolean openingLibrary = true;
    private String pickerProject;
    private String pendingCameraPath;
    private int historyOffset;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        exportId = state == null ? null : state.getString("export_id");
        pickerProject = state == null ? null : state.getString("picker_project");
        pendingCameraPath = state == null ? null : state.getString("pending_camera_path");
        TestSession retained = (TestSession) getLastNonConfigurationInstance();
        if (retained != null) session = retained;
        session.view = this;
        runStore = new RunStore(this);
        File[] incomplete = getFilesDir().listFiles((directory, name) ->
                name.startsWith("test-image-") && name.endsWith(".input"));
        if (retained == null && incomplete != null) {
            for (File file : incomplete) {
                if (file.isFile()) {
                    file.delete();
                }
            }
        }
        render();
        handleDeepLinkIntent(getIntent());
        setBusy(true, "Opening saved projects");
        executor.submit(() -> {
            try {
                store = new ProjectStore(this);
                Project selected = store.current();
                changeRunner(selected);
                update(() -> {
                    PickerResult pending = session.pendingPicker;
                    session.pendingPicker = null;
                    String deepLink = session.pendingDeepLink;
                    session.pendingDeepLink = null;
                    showProject(selected, "");
                    openingLibrary = false;
                    if (pending != null) {
                        acceptPicker(pending.request, pending.result, pending.data);
                    } else if (deepLink != null && !busy) {
                        confirm(deepLink);
                    }
                });
            } catch (Exception error) {
                update(() -> {
                    openingLibrary = false;
                    session.pendingPicker = null;
                    setBusy(false, "The saved project library could not be opened.");
                });
            }
        });
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handleDeepLinkIntent(intent);
    }

    private void handleDeepLinkIntent(Intent intent) {
        if (intent == null || !Intent.ACTION_VIEW.equals(intent.getAction())) return;
        String data = intent.getDataString();
        intent.setData(null);
        if (data == null || data.isEmpty()) return;
        if (openingLibrary) {
            session.pendingDeepLink = data;
        } else if (!busy) {
            confirm(data);
        }
    }

    @Override
    protected void onSaveInstanceState(Bundle state) {
        state.putString("export_id", exportId);
        state.putString("picker_project", pickerProject);
        state.putString("pending_camera_path", pendingCameraPath);
        super.onSaveInstanceState(state);
    }

    @Override
    public Object onRetainNonConfigurationInstance() {
        saveDraft();
        return session;
    }

    private void saveDraft() {
        if (screen == HOME && form != null) session.draft = form.snapshot();
    }

    @SuppressWarnings("deprecation")
    private void configureSystemBars() {
        View decor = getWindow().getDecorView();
        if (decor == null) return;
        if (Build.VERSION.SDK_INT >= 30) {
            WindowInsetsController controller = getWindow().getInsetsController();
            if (controller != null) {
                controller.setSystemBarsAppearance(
                        WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS,
                        WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS);
            }
        } else {
            decor.setSystemUiVisibility(decor.getSystemUiVisibility() | View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR);
        }
    }

    private LinearLayout page(int destination) {
        saveDraft();
        form = null;
        screen = destination;
        actions.clear();
        LinearLayout root = column();
        root.setBackgroundColor(AppTheme.PAPER);
        root.setOnApplyWindowInsetsListener((view, insets) -> {
            view.setPadding(0, insets.getSystemWindowInsetTop(), 0, insets.getSystemWindowInsetBottom());
            return insets;
        });

        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setBackgroundColor(AppTheme.PAPER);
        LinearLayout page = column();
        page.setPadding(dp(20), dp(14), dp(20), dp(24));
        scroll.addView(page);
        root.addView(scroll, new LinearLayout.LayoutParams(-1, 0, 1f));
        setContentView(root);
        configureSystemBars();
        root.requestApplyInsets();
        return page;
    }

    private LinearLayout createStatusRow() {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams rowLp = new LinearLayout.LayoutParams(-1, -2);
        rowLp.setMargins(0, dp(10), 0, 0);
        row.setLayoutParams(rowLp);

        busySpinner = new ProgressBar(this, null, android.R.attr.progressBarStyleSmall);
        busySpinner.setIndeterminate(true);
        busySpinner.setIndeterminateTintList(ColorStateList.valueOf(AppTheme.COBALT));
        busySpinner.setVisibility(View.GONE);
        LinearLayout.LayoutParams spinLp = new LinearLayout.LayoutParams(dp(18), dp(18));
        spinLp.setMarginEnd(dp(8));
        row.addView(busySpinner, spinLp);

        status = text("", 14, MUTED, false);
        status.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        row.addView(status, new LinearLayout.LayoutParams(0, -2, 1f));
        return row;
    }

    private void render() {
        render("");
    }

    private void render(String message) {
        LinearLayout page = page(HOME);
        LinearLayout brandRow = new LinearLayout(this);
        brandRow.setOrientation(LinearLayout.HORIZONTAL);
        brandRow.setGravity(Gravity.CENTER_VERTICAL);
        ImageView brandMark = new ImageView(this);
        brandMark.setImageResource(R.drawable.ic_brand_mark);
        brandMark.setContentDescription(null);
        LinearLayout.LayoutParams markLp = new LinearLayout.LayoutParams(dp(32), dp(32));
        markLp.setMarginEnd(dp(10));
        brandRow.addView(brandMark, markLp);
        brandRow.addView(text("AetherML", 30, INK, true));
        page.addView(brandRow);
        String hardwareSpec = DeviceSpecs.homeSummary(this);
        if (!hardwareSpec.isEmpty()) {
            TextView specLine = AppTheme.mono(this, hardwareSpec, 12, MUTED, false);
            specLine.setPadding(0, dp(3), 0, dp(8));
            page.addView(specLine);
        }
        LinearLayout shortcuts = new LinearLayout(this);
        shortcuts.setOrientation(LinearLayout.HORIZONTAL);
        page.addView(shortcuts);
        compactNavButton(shortcuts, "Projects", this::showProjects);
        compactNavButton(shortcuts, "Run history", this::showHistory);
        compactNavButton(shortcuts, "Runtime", this::showRuntimeDialog);
        if (!message.isEmpty()) {
            TextView notice = text(message, 14, AppTheme.COBALT, true);
            notice.setBackground(AppTheme.bordered(this, AppTheme.COBALT_SOFT, AppTheme.BORDER, 1, 10));
            notice.setPadding(dp(12), dp(8), dp(12), dp(8));
            LinearLayout.LayoutParams noticeLp = new LinearLayout.LayoutParams(-1, -2);
            noticeLp.setMargins(0, dp(12), 0, 0);
            page.addView(notice, noticeLp);
        }
        form = null;
        LinearLayout statusRow = createStatusRow();
        if (project != null) {
            LinearLayout test = card(page);
            test.addView(text(project.name, 22, INK, true));
            RuntimeConfig rtCfg = RuntimeConfig.load(this);
            LinearLayout metaPills = new LinearLayout(this);
            metaPills.setOrientation(LinearLayout.HORIZONTAL);
            LinearLayout.LayoutParams mpLp = new LinearLayout.LayoutParams(-1, -2);
            mpLp.setMargins(0, dp(6), 0, dp(4));
            metaPills.addView(AppTheme.pill(this, "v" + project.version, AppTheme.SURFACE, AppTheme.MUTED));
            TextView rtPill = AppTheme.pill(this, rtCfg.acceleratorLabel() + " \u00b7 " + rtCfg.threadLabel() + "T",
                    AppTheme.COBALT_SOFT, AppTheme.COBALT);
            LinearLayout.LayoutParams rtLp = new LinearLayout.LayoutParams(-2, -2);
            rtLp.setMargins(dp(6), 0, 0, 0);
            metaPills.addView(rtPill, rtLp);
            test.addView(metaPills, mpLp);

            if (project.isImageOnly()) {
                button(test, "Choose " + project.imageLabel, true, () -> openImage(TEST_IMAGE));
                button(test, "Take photo", false, this::capturePhotoWithPermission);
            } else if (project.isAudioOnly()) {
                button(test, "Choose " + project.audioLabel, true, () -> openAudio(TEST_AUDIO));
            } else {
                try {
                    form = new TabularForm(this, test, project.tabularInputs, MUTED, dp(12), this::markPreviousInputs);
                    if (session.draft != null) form.populate(session.draft);
                    if (project.hasImageInput()) {
                        button(test, "Choose " + project.imageLabel, true, () -> openImage(TEST_IMAGE));
                        button(test, "Take photo", false, this::capturePhotoWithPermission);
                    } else if (project.hasAudioInput()) {
                        button(test, "Choose " + project.audioLabel, true, () -> openAudio(TEST_AUDIO));
                    } else {
                        button(test, "Run prediction", true, () -> run(null, null, -1));
                    }
                } catch (Exception error) {
                    status.setText("The saved input form could not be opened.");
                }
            }
            LinearLayout benchRow = new LinearLayout(this);
            benchRow.setOrientation(LinearLayout.HORIZONTAL);
            test.addView(benchRow);
            if (project.examples.length() > 0) {
                button(benchRow, "Try an example", false, this::chooseExample);
            }
            button(benchRow, "Benchmark (" + BENCHMARK_WARM_RUNS + "\u00d7)", false, this::startBenchmark);
            if (!project.hasMediaInput()) {
                button(test, "Evaluate test set", false, this::startEvaluation);
            }
            test.addView(statusRow);

            detectionPreview = new ImageView(this);
            detectionPreview.setAdjustViewBounds(true);
            detectionPreview.setScaleType(ImageView.ScaleType.FIT_CENTER);
            LinearLayout.LayoutParams imgParams = new LinearLayout.LayoutParams(-1, -2);
            imgParams.setMargins(0, dp(10), 0, dp(4));
            detectionPreview.setVisibility(View.GONE);
            test.addView(detectionPreview, imgParams);

            resultBoxContainer = column();
            test.addView(resultBoxContainer);

            previousInputs = text("Inputs changed since this result. Run again to test these values.",
                    13, AppTheme.VERMILION, true);
            previousInputs.setBackground(AppTheme.bordered(this, AppTheme.VERMILION_SOFT, AppTheme.VERMILION, 1, 10));
            previousInputs.setPadding(dp(12), dp(8), dp(12), dp(8));
            LinearLayout.LayoutParams prevLp = new LinearLayout.LayoutParams(-1, -2);
            prevLp.setMargins(0, dp(10), 0, 0);
            test.addView(previousInputs, prevLp);
            previousInputs.setVisibility(View.GONE);

            resultActions = column();
            test.addView(resultActions);
            LinearLayout primaryResultRow = new LinearLayout(this);
            primaryResultRow.setOrientation(LinearLayout.HORIZONTAL);
            resultActions.addView(primaryResultRow);
            if (!project.isImageOnly() && !project.isAudioOnly()) {
                button(primaryResultRow, "Edit inputs", false, () -> editTest(false));
            }
            button(primaryResultRow, "New test", true, () -> editTest(true));
            button(resultActions, "Export result as JSON", false, () -> chooseExportLocation(session.record));
            resultActions.setVisibility(View.GONE);

            timelineContainer = column();
            test.addView(timelineContainer);
            if (session.record != null) displayResult();
        } else {
            connectControls(page);
            page.addView(statusRow);
        }
    }

    private void markPreviousInputs() {
        if (form == null || previousInputs == null || session.record == null) return;
        if (session.submitted == null || session.record.json.has("evaluation")) {
            previousInputs.setVisibility(View.GONE);
            return;
        }
        boolean changed = !form.snapshot().toString().equals(session.submitted.toString());
        previousInputs.setVisibility(changed ? View.VISIBLE : View.GONE);
    }

    private void displayResult() {
        RunStore.Record record = session.record;
        if (record == null) return;
        status.setText(session.outcome);
        if (detectionPreview != null) {
            if (session.overlayBitmap != null) {
                detectionPreview.setImageBitmap(session.overlayBitmap);
                detectionPreview.setVisibility(View.VISIBLE);
            } else {
                detectionPreview.setImageBitmap(null);
                detectionPreview.setVisibility(View.GONE);
            }
        }
        ResultViewBuilder.renderResultAndPerformance(this, resultBoxContainer, record);
        ResultViewBuilder.renderTimelineBox(this, timelineContainer, record, false);
        resultActions.setVisibility(View.VISIBLE);
        markPreviousInputs();
    }

    private void editTest(boolean defaults) {
        saveDraft();
        form = null;
        if (defaults) session.draft = null;
        session.submitted = null;
        session.record = null;
        session.overlayBitmap = null;
        session.state = TestState.EDITING;
        render();
        if (form != null) form.focusFirst();
    }

    private void connectControls(LinearLayout page) {
        if (project == null) {
            LinearLayout guide = column();
            guide.setBackground(AppTheme.rounded(this, AppTheme.NAVY, 18));
            guide.setPadding(dp(18), dp(16), dp(18), dp(16));
            LinearLayout.LayoutParams gLp = new LinearLayout.LayoutParams(-1, -2);
            gLp.setMargins(0, dp(16), 0, dp(4));
            guide.addView(AppTheme.mono(this, "LAPTOP QUICKSTART", 11, 0xFF93A7C3, true));
            TextView heading = text("Package and serve a model offline", 18, 0xFFF8FAFC, true);
            heading.setPadding(0, dp(6), 0, dp(8));
            guide.addView(heading);
            TextView cmd = AppTheme.mono(this, "$ pip install aether-mobile\n$ aether serve app.py",
                    13, 0xFFFCEEE8, false);
            cmd.setBackground(AppTheme.bordered(this, 0xFF0B1C34, 0xFF1F3656, 1, 10));
            cmd.setPadding(dp(12), dp(10), dp(12), dp(10));
            guide.addView(cmd);
            page.addView(guide, gLp);
        }
        LinearLayout connect = card(page);
        connect.addView(text("Import a project", 19, INK, true));
        TextView sub = text("Scan the QR code printed by aether serve or select a saved QR PNG.",
                13, MUTED, false);
        sub.setPadding(0, dp(4), 0, dp(4));
        connect.addView(sub);
        button(connect, "Scan project QR", project == null,
                () -> startActivityForResult(new Intent(this, ScanActivity.class), SCAN));
        button(connect, "Open QR image", false, () -> openImage(QR_IMAGE));
    }

    private void changeRunner(Project selected) {
        if (runner != null) {
            runner.close();
        }
        runner = selected == null ? null : PipelineRunner.create(this, selected);
    }

    private void showProject(Project selected, String message) {
        String folder = selected == null ? null : selected.folder.getName();
        if (!java.util.Objects.equals(session.projectFolder, folder)) {
            form = null;
            session.view = null;
            session = new TestSession();
            session.view = this;
            session.projectFolder = folder;
        }
        project = selected;
        busy = false;
        render(message);
        if (session.state == TestState.RUNNING) setBusy(true, "Running on this phone");
    }

    @Override
    protected void onDestroy() {
        if (session.view == this) session.view = null;
        executor.submit(() -> {
            if (runner != null) {
                runner.close();
            }
            runStore.close();
        });
        executor.shutdown();
        super.onDestroy();
    }

    private void openImage(int request) {
        Intent picker = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        picker.setType("image/*");
        picker.addCategory(Intent.CATEGORY_OPENABLE);
        if (request == TEST_IMAGE) {
            pickerProject = project.folder.getName();
            String[] formats = new String[project.formats.length()];
            for (int i = 0; i < formats.length; i++) {
                formats[i] = "image/" + project.formats.optString(i);
            }
            picker.putExtra(Intent.EXTRA_MIME_TYPES, formats);
        }
        startActivityForResult(picker, request);
    }

    private void openAudio(int request) {
        Intent picker = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        picker.setType("audio/*");
        picker.addCategory(Intent.CATEGORY_OPENABLE);
        picker.putExtra(Intent.EXTRA_MIME_TYPES, new String[] {"audio/wav", "audio/x-wav", "audio/*"});
        pickerProject = project.folder.getName();
        startActivityForResult(picker, request);
    }

    private void capturePhotoWithPermission() {
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[] {Manifest.permission.CAMERA}, CAMERA_PERMISSION);
            return;
        }
        launchCameraCapture();
    }

    private void launchCameraCapture() {
        if (project == null) return;
        try {
            File dir = new File(getCacheDir(), "camera");
            if (!dir.exists() && !dir.mkdirs()) {
                throw new IOException("Could not prepare camera directory.");
            }
            File photo = File.createTempFile("capture-", ".jpg", dir);
            pendingCameraPath = photo.getPath();
            pickerProject = project.folder.getName();
            Uri uri = FileProvider.getUriForFile(this, getPackageName() + ".fileprovider", photo);
            Intent intent = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
            intent.putExtra(MediaStore.EXTRA_OUTPUT, uri);
            intent.addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION | Intent.FLAG_GRANT_READ_URI_PERMISSION);
            startActivityForResult(intent, CAMERA_IMAGE);
        } catch (IOException | ActivityNotFoundException | SecurityException error) {
            pendingCameraPath = null;
            status.setText("Camera capture is unavailable on this phone.");
        }
    }

    @Override
    public void onRequestPermissionsResult(int request, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(request, permissions, results);
        if (request == CAMERA_PERMISSION) {
            if (results.length > 0 && results[0] == PackageManager.PERMISSION_GRANTED) {
                launchCameraCapture();
            } else {
                status.setText("Allow camera access to take a test photo.");
            }
        }
    }

    private void showRuntimeDialog() {
        if (busy) return;
        RuntimeConfig current = RuntimeConfig.load(this);
        LinearLayout box = column();
        int pad = dp(20);
        box.setPadding(pad, dp(12), pad, dp(4));

        box.addView(text("Threads", 15, INK, true));
        RadioGroup threadGroup = new RadioGroup(this);
        int[] threadValues = new int[] {1, 2, 4, 0};
        String[] threadLabels = new String[] {"1 thread (reproducible baseline)", "2 threads", "4 threads", "Auto"};
        for (int i = 0; i < threadValues.length; i++) {
            RadioButton rb = new RadioButton(this);
            rb.setId(View.generateViewId());
            rb.setText(threadLabels[i]);
            rb.setTag(threadValues[i]);
            threadGroup.addView(rb);
            if (current.threads == threadValues[i]) {
                rb.setChecked(true);
            }
        }
        box.addView(threadGroup);

        TextView accTitle = text("Hardware accelerator", 15, INK, true);
        accTitle.setPadding(0, dp(14), 0, 0);
        box.addView(accTitle);
        RadioGroup accGroup = new RadioGroup(this);
        String[] accValues = new String[] {"cpu", "nnapi"};
        String[] accLabels = new String[] {"CPU only", "NNAPI delegate (with CPU fallback)"};
        for (int i = 0; i < accValues.length; i++) {
            RadioButton rb = new RadioButton(this);
            rb.setId(View.generateViewId());
            rb.setText(accLabels[i]);
            rb.setTag(accValues[i]);
            accGroup.addView(rb);
            if (current.accelerator.equals(accValues[i])) {
                rb.setChecked(true);
            }
        }
        box.addView(accGroup);

        new AlertDialog.Builder(this)
                .setTitle("Runtime settings")
                .setView(box)
                .setNegativeButton("Cancel", null)
                .setPositiveButton("Apply", (dialog, which) -> {
                    int checkedThreadId = threadGroup.getCheckedRadioButtonId();
                    View tView = threadGroup.findViewById(checkedThreadId);
                    int nextThreads = tView != null ? (Integer) tView.getTag() : 1;

                    int checkedAccId = accGroup.getCheckedRadioButtonId();
                    View aView = accGroup.findViewById(checkedAccId);
                    String nextAcc = aView != null ? (String) aView.getTag() : "cpu";

                    RuntimeConfig updated = new RuntimeConfig(nextThreads, nextAcc);
                    updated.save(this);
                    if (project == null) {
                        status.setText("Saved: " + updated.acceleratorLabel() + ", " + updated.threadLabel() + " threads.");
                        return;
                    }
                    setBusy(true, "Reloading runtime (" + updated.acceleratorLabel() + ")");
                    Project selected = project;
                    executor.submit(() -> {
                        changeRunner(selected);
                        update(() -> showProject(selected, "Runtime: " + updated.acceleratorLabel()
                                + " \u00b7 " + updated.threadLabel() + " threads."));
                    });
                })
                .show();
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (openingLibrary) {
            session.pendingPicker = new PickerResult(request, result, data);
        } else {
            acceptPicker(request, result, data);
        }
    }

    private void acceptPicker(int request, int result, Intent data) {
        if (request == EXPORT_RUN) {
            if (result == RESULT_OK && data != null && data.getData() != null) {
                writeExport(data.getData());
            } else {
                exportId = null;
            }
            return;
        }
        if (request == CAMERA_IMAGE) {
            String path = pendingCameraPath;
            String expectedProj = pickerProject;
            pendingCameraPath = null;
            pickerProject = null;
            if (busy || result != RESULT_OK || path == null) {
                if (path != null) new File(path).delete();
                return;
            }
            File captured = new File(path);
            if (project != null && project.folder.getName().equals(expectedProj) && captured.isFile()) {
                run(Uri.fromFile(captured), null, -1, true, captured);
            } else {
                captured.delete();
                status.setText("The project changed. Capture a photo for the current project.");
            }
            return;
        }
        if (busy || result != RESULT_OK || data == null) {
            return;
        }
        if (request == SCAN) {
            confirm(data.getStringExtra("pairing"));
        } else if (request == QR_IMAGE && data.getData() != null) {
            readQr(data.getData());
        } else if (request == TEST_IMAGE && data.getData() != null) {
            if (project != null && project.folder.getName().equals(pickerProject)) {
                run(data.getData(), null, -1);
            } else {
                status.setText("The project changed. Choose an image for the current project.");
            }
            pickerProject = null;
        } else if (request == TEST_AUDIO && data.getData() != null) {
            if (project != null && project.folder.getName().equals(pickerProject)) {
                run(null, data.getData(), -1);
            } else {
                status.setText("The project changed. Choose audio for the current project.");
            }
            pickerProject = null;
        } else if (request == EVAL_CSV && data.getData() != null) {
            if (project != null && project.folder.getName().equals(pickerProject)) {
                Uri csvUri = data.getData();
                String label = resolveDisplayName(csvUri, "test.csv");
                runEvaluation(null, csvUri, label);
            } else {
                status.setText("The project changed. Choose a CSV file for the current project.");
            }
            pickerProject = null;
        }
    }

    private void readQr(Uri uri) {
        setBusy(true, "Reading project QR");
        executor.submit(() -> {
            File snapshot = null;
            try {
                snapshot = File.createTempFile("test-image-", ".input", getFilesDir());
                copyImage(uri, snapshot);
                BitmapFactory.Options bounds = new BitmapFactory.Options();
                bounds.inJustDecodeBounds = true;
                BitmapFactory.decodeFile(snapshot.getPath(), bounds);
                int largest = Math.max(bounds.outWidth, bounds.outHeight);
                if (largest <= 0) {
                    throw new IOException("Invalid QR image.");
                }
                BitmapFactory.Options options = new BitmapFactory.Options();
                options.inSampleSize = 1;
                while (largest / options.inSampleSize > 1600) {
                    options.inSampleSize *= 2;
                }
                Bitmap image = BitmapFactory.decodeFile(snapshot.getPath(), options);
                if (image == null) {
                    throw new IOException("Invalid QR image.");
                }
                String code;
                try {
                    code = Pairing.decode(image);
                } finally {
                    image.recycle();
                }
                update(() -> {
                    setBusy(false, "");
                    confirm(code);
                });
            } catch (Exception error) {
                update(() -> setBusy(false, "Could not read an Aether project QR from this image."));
            } finally {
                if (snapshot != null) snapshot.delete();
            }
        });
    }

    private void confirm(String code) {
        try {
            Pairing pairing = Pairing.parse(code);
            new AlertDialog.Builder(this)
                    .setTitle(pairing.projectName)
                    .setMessage("Download version " + pairing.projectVersion + " from " + pairing.computer() + "?\n\n"
                            + (pairing.requiredRuntime == null ? "Runtime will be checked after download."
                            : "Required runtime " + pairing.requiredRuntime.replace('@', ' '))
                            + "\n\nOnly continue if this is your computer.")
                    .setNegativeButton("Cancel", null)
                    .setPositiveButton("Download", (dialog, which) -> download(pairing))
                    .show();
        } catch (IOException error) {
            status.setText(error.getMessage());
        }
    }

    private void download(Pairing pairing) {
        if (store == null) {
            status.setText("Local project storage is unavailable.");
            return;
        }
        setBusy(true, "Downloading and checking the project");
        executor.submit(() -> {
            try {
                ProjectStore.ImportResult imported = store.importFrom(pairing);
                changeRunner(imported.project);
                String message = "Project ready for offline testing.";
                if (imported.reusedVersion) {
                    message += " This version was replaced with different content. Run history keeps each bundle fingerprint.";
                }
                String notice = message;
                update(() -> showProject(imported.project, notice));
            } catch (Exception | LinkageError error) {
                update(() -> setBusy(false, importError(error)));
            }
        });
    }

    private static String importError(Throwable error) {
        if (error instanceof javax.net.ssl.SSLException) {
            return "Could not verify the computer. Generate a fresh project QR.";
        }
        if (error instanceof java.net.SocketException || error instanceof java.net.SocketTimeoutException) {
            return "Could not reach the computer. Use the same network and a fresh QR.";
        }
        if (error.getClass() == IOException.class) {
            return error.getMessage();
        }
        return "Could not import this bundle. Check its format and try again.";
    }

    private void chooseExample() {
        try {
            String[] labels = new String[project.examples.length()];
            for (int index = 0; index < labels.length; index++) {
                labels[index] = project.examples.getJSONObject(index).getString("name");
            }
            new AlertDialog.Builder(this).setTitle("Examples")
                    .setItems(labels, (dialog, index) -> run(null, null, index)).show();
        } catch (Exception error) {
            status.setText("The saved examples could not be opened.");
        }
    }

    private void startEvaluation() {
        if (busy || session.state == TestState.RUNNING || project == null || project.hasMediaInput()) return;
        if (project.hasBundledEvalSet()) {
            String assetName = new File(project.evalSetAsset).getName();
            String[] choices = new String[] {"Run bundled test set (" + assetName + ")", "Choose CSV file..."};
            new AlertDialog.Builder(this).setTitle("Evaluate test set")
                    .setItems(choices, (dialog, which) -> {
                        if (which == 0) {
                            runEvaluation(project.assetFile(project.evalSetAsset), null, "Bundled " + assetName);
                        } else {
                            openEvalCsv();
                        }
                    }).show();
        } else {
            openEvalCsv();
        }
    }

    private void openEvalCsv() {
        if (project == null) return;
        try {
            pickerProject = project.folder.getName();
            Intent picker = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            picker.addCategory(Intent.CATEGORY_OPENABLE);
            picker.setType("*/*");
            picker.putExtra(Intent.EXTRA_MIME_TYPES, new String[] {
                    "text/csv", "text/comma-separated-values", "application/csv",
                    "text/plain", "application/vnd.ms-excel"
            });
            startActivityForResult(picker, EVAL_CSV);
        } catch (ActivityNotFoundException error) {
            pickerProject = null;
            status.setText("No file picker is available on this phone.");
        }
    }

    private String resolveDisplayName(Uri uri, String fallback) {
        try (Cursor cursor = getContentResolver().query(uri, new String[] {OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (cursor != null && cursor.moveToFirst()) {
                String name = cursor.getString(0);
                if (name != null && !name.trim().isEmpty()) {
                    return name.trim();
                }
            }
        } catch (Exception ignored) {
            // Fall back to default filename below.
        }
        return fallback;
    }

    private static String sampleCsvValue(CsvTable table, String column) {
        int limit = Math.min(10, table.rows.size());
        for (int i = 0; i < limit; i++) {
            String cell = table.rows.get(i).cell(column).trim();
            if (!cell.isEmpty()) {
                return cell.length() > 24 ? cell.substring(0, 21) + "..." : cell;
            }
        }
        return null;
    }

    private void runEvaluation(File bundledFile, Uri pickedUri, String sourceLabel) {
        if (busy || session.state == TestState.RUNNING || project == null) return;
        session.record = null;
        session.overlayBitmap = null;
        session.submitted = null;
        session.state = TestState.RUNNING;
        previousInputs.setVisibility(View.GONE);
        resultActions.setVisibility(View.GONE);
        if (detectionPreview != null) detectionPreview.setVisibility(View.GONE);
        TestSession attempt = session;
        Project selected = project;
        hideKeyboard();
        setBusy(true, "Loading test set");
        if (resultBoxContainer != null) resultBoxContainer.removeAllViews();
        if (timelineContainer != null) timelineContainer.removeAllViews();

        executor.submit(() -> {
            try {
                CsvTable table;
                if (bundledFile != null) {
                    try (InputStream in = new FileInputStream(bundledFile)) {
                        table = CsvTable.parse(in, CsvTable.DEFAULT_MAX_BYTES, CsvTable.DEFAULT_MAX_ROWS);
                    }
                } else {
                    try (InputStream in = getContentResolver().openInputStream(pickedUri)) {
                        table = CsvTable.parse(in, CsvTable.DEFAULT_MAX_BYTES, CsvTable.DEFAULT_MAX_ROWS);
                    }
                }

                Map<String, String> inputColMap = new LinkedHashMap<>();
                for (int i = 0; i < selected.tabularInputs.length(); i++) {
                    JSONObject field = selected.tabularInputs.getJSONObject(i);
                    String name = field.getString("name");
                    String resolved = table.resolveHeader(name);
                    if (resolved != null) {
                        inputColMap.put(name, resolved);
                    } else if (field.optBoolean("required", true) && !field.has("default")) {
                        throw new IOException("Evaluation CSV is missing required column '" + name
                                + "'. Found columns: " + TextUtils.join(", ", table.headers) + ".");
                    }
                }

                List<JSONObject> evaluableOutputs = new ArrayList<>();
                List<JSONObject> matchedOutputs = new ArrayList<>();
                Map<String, String> outputColMap = new LinkedHashMap<>();
                for (int i = 0; i < selected.outputs.length(); i++) {
                    JSONObject out = selected.outputs.getJSONObject(i);
                    String name = out.getString("name");
                    String view = out.optString("view");
                    if ("score".equals(view) || "label".equals(view)) {
                        evaluableOutputs.add(out);
                        String resolved = table.resolveHeader(name);
                        if (resolved != null) {
                            matchedOutputs.add(out);
                            outputColMap.put(name, resolved);
                        }
                    }
                }
                if (evaluableOutputs.isEmpty()) {
                    throw new IOException("Evaluation requires at least one 'score' or 'label' output.");
                }

                if (matchedOutputs.isEmpty()) {
                    Set<String> matchedInputCols = new HashSet<>(inputColMap.values());
                    List<String> extraCols = new ArrayList<>();
                    for (String col : table.headers) {
                        if (!matchedInputCols.contains(col)) {
                            extraCols.add(col);
                        }
                    }
                    List<String> candidates = EvalMetrics.rankTargetCandidates(
                            extraCols.isEmpty() ? table.headers : extraCols);
                    JSONObject primaryOut = evaluableOutputs.get(0);
                    String primaryName = primaryOut.getString("name");
                    String primaryLabel = primaryOut.optString("label", primaryName);

                    runOnUiThread(() -> {
                        attempt.state = TestState.EDITING;
                        MainActivity view = attempt.activeView();
                        if (view == null) return;
                        view.setBusy(false, "Choose the target column in " + sourceLabel);

                        LinearLayout box = view.column();
                        box.setPadding(view.dp(20), view.dp(12), view.dp(20), view.dp(4));

                        TextView subtitle = view.text(
                                sourceLabel + " has no '" + primaryName + "' column. Choose the column with expected "
                                        + primaryLabel + " values:",
                                13, MUTED, false);
                        subtitle.setPadding(0, 0, 0, view.dp(10));
                        box.addView(subtitle);

                        ScrollView scroll = new ScrollView(view);
                        RadioGroup group = new RadioGroup(view);
                        for (int i = 0; i < candidates.size(); i++) {
                            String col = candidates.get(i);
                            String sample = sampleCsvValue(table, col);
                            RadioButton rb = new RadioButton(view);
                            rb.setId(View.generateViewId());
                            rb.setTag(col);
                            rb.setText(sample != null ? col + "  (e.g. " + sample + ")" : col);
                            rb.setTextColor(INK);
                            rb.setTextSize(15);
                            rb.setPadding(view.dp(6), view.dp(8), view.dp(4), view.dp(8));
                            group.addView(rb);
                            if (i == 0) {
                                rb.setChecked(true);
                            }
                        }
                        scroll.addView(group);
                        box.addView(scroll);

                        new AlertDialog.Builder(view)
                                .setTitle("Select expected column")
                                .setView(box)
                                .setNegativeButton("Cancel", (dialog, which) -> view.status.setText("Evaluation canceled."))
                                .setPositiveButton("Evaluate", (dialog, which) -> {
                                    int checkedId = group.getCheckedRadioButtonId();
                                    View checked = group.findViewById(checkedId);
                                    String chosenCol = checked != null && checked.getTag() instanceof String
                                            ? (String) checked.getTag()
                                            : candidates.get(0);
                                    List<JSONObject> chosenOuts = new ArrayList<>();
                                    chosenOuts.add(primaryOut);
                                    Map<String, String> chosenMap = new LinkedHashMap<>();
                                    chosenMap.put(primaryName, chosenCol);
                                    attempt.state = TestState.RUNNING;
                                    view.setBusy(true, "Evaluating target '" + chosenCol + "'");
                                    executor.submit(() -> executeEvaluationTable(
                                            selected, table, sourceLabel, inputColMap, chosenOuts, chosenMap, attempt));
                                })
                                .setOnCancelListener(dialog -> view.status.setText("Evaluation canceled."))
                                .show();
                    });
                    return;
                }

                executeEvaluationTable(selected, table, sourceLabel, inputColMap, matchedOutputs, outputColMap, attempt);
            } catch (Exception | LinkageError error) {
                String failure = error instanceof IOException && error.getMessage() != null
                        ? error.getMessage()
                        : runError("Reading CSV test set", error);
                finishFailedEvaluation(selected, sourceLabel, failure, attempt);
            }
        });
    }

    private void finishFailedEvaluation(Project selected, String sourceLabel, String failure, TestSession attempt) {
        RunStore.Trace trace = new RunStore.Trace(msg -> {});
        trace.begin(runner.modelLoaded());
        trace.accept("Preparing CSV test set");
        trace.stop(failure);
        try {
            JSONObject evaluation = new JSONObject()
                    .put("source", sourceLabel)
                    .put("rows_total", 0)
                    .put("rows_evaluated", 0)
                    .put("rows_failed", 0)
                    .put("errors", new JSONArray())
                    .put("primary_output", "");
            RunStore.Record record = trace.finishEvaluation(this, selected, evaluation, failure, runner);
            String message = "Evaluation failed";
            try {
                runStore.save(record);
            } catch (RuntimeException ignored) {
                message += ". Could not save this evaluation to history.";
            }
            String outcome = message;
            runOnUiThread(() -> {
                attempt.record = record;
                attempt.overlayBitmap = null;
                attempt.outcome = outcome;
                attempt.state = TestState.FAILED;
                MainActivity view = attempt.activeView();
                if (view != null) {
                    view.setBusy(false, outcome);
                    view.displayResult();
                    view.revealResult();
                }
            });
        } catch (Exception error) {
            runOnUiThread(() -> {
                attempt.state = TestState.EDITING;
                MainActivity view = attempt.activeView();
                if (view != null) view.setBusy(false, failure);
            });
        }
    }

    private void executeEvaluationTable(
            Project selected,
            CsvTable table,
            String sourceLabel,
            Map<String, String> inputColMap,
            List<JSONObject> evalOutputs,
            Map<String, String> outputColMap,
            TestSession attempt) {
        RunStore.Trace trace = new RunStore.Trace(message -> runOnUiThread(() -> {
            MainActivity view = attempt.activeView();
            if (view != null) view.status.setText(message);
        }));
        JSONObject evaluation = null;
        String failure = null;
        try {
            trace.begin(runner.modelLoaded());
            runner.ensureLoaded();
            Map<String, String> scoreLinks = classifyScoreLinks(selected);
            Map<String, EvalMetrics.RegressionAccumulator> regAccs = new LinkedHashMap<>();
            Map<String, EvalMetrics.ClassificationAccumulator> clfAccs = new LinkedHashMap<>();
            for (JSONObject out : evalOutputs) {
                String name = out.getString("name");
                if ("score".equals(out.optString("view"))) {
                    regAccs.put(name, new EvalMetrics.RegressionAccumulator());
                } else {
                    clfAccs.put(name, new EvalMetrics.ClassificationAccumulator());
                }
            }

            int totalRows = table.rows.size();
            int stepNotify = totalRows <= 25 ? 1 : Math.max(1, totalRows / 50);
            double[] rawDurations = new double[totalRows];
            int evaluatedCount = 0;
            int failedCount = 0;
            JSONArray rowErrors = new JSONArray();

            for (int idx = 0; idx < totalRows; idx++) {
                if (idx % stepNotify == 0 || idx == totalRows - 1) {
                    int displayIdx = idx + 1;
                    runOnUiThread(() -> {
                        MainActivity view = attempt.activeView();
                        if (view != null) view.status.setText("Evaluating " + displayIdx + "/" + totalRows);
                    });
                }
                CsvTable.Row row = table.rows.get(idx);
                try {
                    JSONObject rawInputs = buildCsvInputs(selected.tabularInputs, row, inputColMap);
                    Map<String, Object> inputs = TabularInputs.validate(selected.tabularInputs, rawInputs);

                    Map<String, Double> expectedScores = new HashMap<>();
                    Map<String, String> expectedLabels = new HashMap<>();
                    for (JSONObject out : evalOutputs) {
                        String outName = out.getString("name");
                        String csvCol = outputColMap.get(outName);
                        String cellVal = row.cell(csvCol);
                        if ("score".equals(out.optString("view"))) {
                            String trimmed = cellVal.trim();
                            if (trimmed.isEmpty()) {
                                throw new IOException("Missing expected score for '" + outName + "'.");
                            }
                            double parsed = Double.parseDouble(trimmed);
                            if (!Double.isFinite(parsed)) {
                                throw new IOException("Expected value for '" + outName + "' must be finite.");
                            }
                            expectedScores.put(outName, parsed);
                        } else {
                            String trimmed = cellVal.trim();
                            if (trimmed.isEmpty()) {
                                throw new IOException("Missing expected label for '" + outName + "'.");
                            }
                            expectedLabels.put(outName, trimmed);
                        }
                    }

                    long tStart = SystemClock.elapsedRealtimeNanos();
                    JSONObject outJson = runner.result(inputs, msg -> {});
                    double rowMs = (SystemClock.elapsedRealtimeNanos() - tStart) / 1e6;

                    for (JSONObject out : evalOutputs) {
                        String outName = out.getString("name");
                        if ("score".equals(out.optString("view"))) {
                            double pred = outJson.getDouble(outName);
                            if (!Double.isFinite(pred)) {
                                throw new IOException("Predicted value for '" + outName + "' is not finite.");
                            }
                            regAccs.get(outName).add(row.rowNumber, expectedScores.get(outName), pred);
                        } else {
                            String pred = outJson.getString(outName);
                            Double conf = null;
                            String scoresKey = scoreLinks.get(outName);
                            if (scoresKey != null) {
                                JSONArray scoresArr = outJson.optJSONArray(scoresKey);
                                if (scoresArr != null && scoresArr.length() > 0) {
                                    double best = Double.NEGATIVE_INFINITY;
                                    for (int s = 0; s < scoresArr.length(); s++) {
                                        best = Math.max(best, scoresArr.optDouble(s, Double.NEGATIVE_INFINITY));
                                    }
                                    if (Double.isFinite(best)) conf = best;
                                }
                            }
                            clfAccs.get(outName).add(row.rowNumber, expectedLabels.get(outName), pred, conf);
                        }
                    }
                    rawDurations[evaluatedCount++] = rowMs;
                } catch (Exception | LinkageError rowErr) {
                    failedCount++;
                    if (rowErrors.length() < EvalMetrics.WORST_LIMIT) {
                        String msg = rowErr.getMessage();
                        if (msg == null || msg.trim().isEmpty()) {
                            msg = rowErr.getClass().getSimpleName();
                        }
                        rowErrors.put(new JSONObject().put("row", row.rowNumber).put("message", msg));
                    }
                }
            }

            double[] durations = new double[evaluatedCount];
            System.arraycopy(rawDurations, 0, durations, 0, evaluatedCount);
            EvalMetrics.LatencySummary latency = EvalMetrics.LatencySummary.compute(durations);

            JSONObject metricsJson = new JSONObject();
            for (JSONObject out : evalOutputs) {
                String outName = out.getString("name");
                if (evaluatedCount == 0) continue;
                if ("score".equals(out.optString("view"))) {
                    metricsJson.put(outName, regressionToJson(regAccs.get(outName).finish()));
                } else {
                    metricsJson.put(outName, classificationToJson(clfAccs.get(outName).finish()));
                }
            }

            evaluation = new JSONObject()
                    .put("source", sourceLabel)
                    .put("rows_total", totalRows)
                    .put("rows_evaluated", evaluatedCount)
                    .put("rows_failed", failedCount)
                    .put("errors", rowErrors)
                    .put("primary_output", evalOutputs.get(0).getString("name"))
                    .put("latency", latencyToJson(latency))
                    .put("metrics", metricsJson);
            if (evaluatedCount == 0) {
                failure = "No rows could be evaluated. Check column values in the CSV.";
            }
        } catch (Exception | LinkageError error) {
            failure = error instanceof IOException && error.getMessage() != null
                    ? error.getMessage()
                    : runError(trace.stage(), error);
        } finally {
            trace.stop(failure);
        }

        try {
            RunStore.Record record = trace.finishEvaluation(this, selected, evaluation, failure, runner);
            String message = failure == null ? "Evaluation complete" : "Evaluation failed";
            try {
                runStore.save(record);
            } catch (RuntimeException error) {
                message += ". Could not save this evaluation to history.";
            }
            String outcome = message;
            runOnUiThread(() -> {
                attempt.record = record;
                attempt.overlayBitmap = null;
                attempt.outcome = outcome;
                attempt.state = "success".equals(record.json.optString("status")) ? TestState.RESULT : TestState.FAILED;
                MainActivity view = attempt.activeView();
                if (view != null) {
                    view.setBusy(false, outcome);
                    view.displayResult();
                    view.revealResult();
                }
            });
        } catch (Exception error) {
            runOnUiThread(() -> {
                attempt.state = TestState.EDITING;
                MainActivity view = attempt.activeView();
                if (view != null) view.setBusy(false, "Could not prepare evaluation result.");
            });
        }
    }

    private static JSONObject buildCsvInputs(JSONArray fields, CsvTable.Row row, Map<String, String> inputColMap)
            throws JSONException, IOException {
        JSONObject raw = new JSONObject();
        for (int i = 0; i < fields.length(); i++) {
            JSONObject field = fields.getJSONObject(i);
            String name = field.getString("name");
            String kind = field.getString("type");
            String csvCol = inputColMap.get(name);
            if (csvCol == null) {
                if (field.has("default")) {
                    raw.put(name, field.get("default"));
                }
                continue;
            }
            String cell = row.cell(csvCol);
            boolean blank = "text".equals(kind) ? cell.isEmpty() : cell.trim().isEmpty();
            if (blank) {
                if (field.has("default")) {
                    raw.put(name, field.get("default"));
                } else if (!field.optBoolean("required", true)) {
                    raw.put(name, JSONObject.NULL);
                } else if ("text".equals(kind)) {
                    raw.put(name, cell);
                } else {
                    throw new IOException("Missing required value for '" + name + "'.");
                }
                continue;
            }
            if ("toggle".equals(kind)) {
                raw.put(name, EvalMetrics.parseBool(cell));
            } else if ("integer".equals(kind)) {
                raw.put(name, EvalMetrics.parseIntegralInt(cell));
            } else if ("number".equals(kind)) {
                raw.put(name, Double.parseDouble(cell.trim()));
            } else if ("choice".equals(kind)) {
                JSONArray choices = field.optJSONArray("choices");
                raw.put(name, TabularInputs.containsSafe(choices, cell) ? cell : cell.trim());
            } else {
                raw.put(name, cell);
            }
        }
        return raw;
    }

    private static Map<String, String> classifyScoreLinks(Project selected) {
        Map<String, String> links = new HashMap<>();
        for (int i = 0; i < selected.steps.length(); i++) {
            JSONObject step = selected.steps.optJSONObject(i);
            if (step != null && "classify".equals(step.optString("kind"))) {
                JSONArray outputs = step.optJSONArray("outputs");
                if (outputs != null && outputs.length() == 2) {
                    links.put(outputs.optString(0), outputs.optString(1));
                }
            }
        }
        return links;
    }

    private static JSONObject latencyToJson(EvalMetrics.LatencySummary latency) throws JSONException {
        return new JSONObject()
                .put("min_ms", latency.minMs)
                .put("median_ms", latency.medianMs)
                .put("p95_ms", latency.p95Ms)
                .put("max_ms", latency.maxMs)
                .put("mean_ms", latency.meanMs)
                .put("total_ms", latency.totalMs)
                .put("throughput_rps", latency.throughputRps);
    }

    private static JSONObject regressionToJson(EvalMetrics.RegressionSummary r) throws JSONException {
        JSONArray worst = new JSONArray();
        for (EvalMetrics.RegressionMiss m : r.worst) {
            worst.put(new JSONObject()
                    .put("row", m.row)
                    .put("expected", m.expected)
                    .put("predicted", m.predicted)
                    .put("error", m.error)
                    .put("abs_error", m.absError));
        }
        return new JSONObject()
                .put("task", "regression")
                .put("count", r.count)
                .put("mae", r.mae)
                .put("rmse", r.rmse)
                .put("r2", r.r2 == null ? JSONObject.NULL : r.r2)
                .put("max_error", r.maxError)
                .put("mean_bias", r.meanBias)
                .put("worst", worst);
    }

    private static JSONObject classificationToJson(EvalMetrics.ClassificationSummary c) throws JSONException {
        JSONObject perClass = new JSONObject();
        for (Map.Entry<String, EvalMetrics.ClassStats> entry : c.perClass.entrySet()) {
            EvalMetrics.ClassStats cs = entry.getValue();
            perClass.put(entry.getKey(), new JSONObject()
                    .put("support", cs.support)
                    .put("precision", cs.precision)
                    .put("recall", cs.recall)
                    .put("f1", cs.f1));
        }
        JSONArray worst = new JSONArray();
        for (EvalMetrics.ClassificationMiss m : c.worst) {
            JSONObject obj = new JSONObject()
                    .put("row", m.row)
                    .put("expected", m.expected)
                    .put("predicted", m.predicted);
            if (m.confidence != null) {
                obj.put("confidence", m.confidence);
            }
            worst.put(obj);
        }
        JSONObject out = new JSONObject()
                .put("task", "classification")
                .put("count", c.count)
                .put("correct", c.correct)
                .put("accuracy", c.accuracy)
                .put("macro_f1", c.macroF1)
                .put("classes", new JSONArray(c.classes))
                .put("per_class", perClass)
                .put("worst", worst);
        if (c.confusion != null) {
            JSONArray mat = new JSONArray();
            for (int[] row : c.confusion) {
                JSONArray rArr = new JSONArray();
                for (int val : row) rArr.put(val);
                mat.put(rArr);
            }
            out.put("confusion", mat);
        } else {
            out.put("confusion", JSONObject.NULL);
        }
        return out;
    }

    private void startBenchmark() {
        if (busy || session.state == TestState.RUNNING || project == null) return;
        if (!project.hasMediaInput()) {
            runBenchmark(-1);
            return;
        }
        if (project.examples.length() == 0) {
            status.setText("Add a reference example to benchmark image or audio pipelines.");
            return;
        }
        if (project.examples.length() == 1) {
            runBenchmark(0);
            return;
        }
        try {
            String[] labels = new String[project.examples.length()];
            for (int index = 0; index < labels.length; index++) {
                labels[index] = project.examples.getJSONObject(index).getString("name");
            }
            new AlertDialog.Builder(this).setTitle("Benchmark example")
                    .setItems(labels, (dialog, index) -> runBenchmark(index)).show();
        } catch (Exception error) {
            status.setText("The saved examples could not be opened.");
        }
    }

    private void runBenchmark(int example) {
        if (busy || session.state == TestState.RUNNING) return;
        if (!project.isImageOnly() && !project.isAudioOnly() && form == null) {
            status.setText("The saved input form could not be opened.");
            return;
        }
        if (example >= 0 && form != null) {
            form.populate(project.examples.optJSONObject(example).optJSONObject("inputs"));
        }
        session.record = null;
        session.overlayBitmap = null;
        JSONObject submitted = form == null ? null : form.snapshot();
        session.submitted = submitted;
        session.state = TestState.RUNNING;
        previousInputs.setVisibility(View.GONE);
        resultActions.setVisibility(View.GONE);
        if (detectionPreview != null) detectionPreview.setVisibility(View.GONE);
        TestSession attempt = session;
        RunStore.Trace trace = new RunStore.Trace(message -> runOnUiThread(() -> {
            MainActivity view = attempt.activeView();
            if (view != null) view.status.setText(message);
        }));
        Project selected = project;
        hideKeyboard();
        setBusy(true, "Benchmarking (1st + " + BENCHMARK_WARM_RUNS + " warm runs)");
        if (resultBoxContainer != null) resultBoxContainer.removeAllViews();
        if (timelineContainer != null) timelineContainer.removeAllViews();
        executor.submit(() -> {
            JSONObject output = null;
            String failure = null;
            BenchmarkStats stats = null;
            Bitmap overlay = null;
            File imageSource = null;
            boolean traceStopped = false;
            try {
                Map<String, Object> inputs = new HashMap<>();
                if (selected.tabularInputs.length() > 0) {
                    inputs.putAll(runner.tabularInputs(submitted, trace));
                }
                if (selected.hasImageInput()) {
                    String assetPath = selected.examples.getJSONObject(example)
                            .getJSONObject("inputs").getJSONObject(selected.imageName).getString("asset");
                    imageSource = selected.assetFile(assetPath);
                    inputs.put(selected.imageName, imageSource);
                }
                if (selected.hasAudioInput()) {
                    String assetPath = selected.examples.getJSONObject(example)
                            .getJSONObject("inputs").getJSONObject(selected.audioName).getString("asset");
                    inputs.put(selected.audioName, selected.assetFile(assetPath));
                }

                trace.begin(runner.modelLoaded());
                long coldStart = SystemClock.elapsedRealtimeNanos();
                JSONObject values = runner.result(inputs, trace);
                double coldMs = (SystemClock.elapsedRealtimeNanos() - coldStart) / 1e6;
                trace.stop(null);
                traceStopped = true;

                double[] warmSamples = new double[BENCHMARK_WARM_RUNS];
                for (int i = 0; i < BENCHMARK_WARM_RUNS; i++) {
                    int iter = i + 1;
                    runOnUiThread(() -> {
                        MainActivity view = attempt.activeView();
                        if (view != null) view.status.setText("Benchmarking " + iter + "/" + BENCHMARK_WARM_RUNS);
                    });
                    long wStart = SystemClock.elapsedRealtimeNanos();
                    values = runner.result(inputs, msg -> {});
                    warmSamples[i] = (SystemClock.elapsedRealtimeNanos() - wStart) / 1e6;
                }
                stats = BenchmarkStats.compute(coldMs, warmSamples);
                output = values;
                overlay = maybeRenderDetectionOverlay(selected, imageSource, values);
            } catch (Exception | LinkageError error) {
                failure = runError(trace.stage(), error);
            } finally {
                if (!traceStopped) trace.stop(failure);
            }
            try {
                RunStore.Record record = trace.finish(this, selected, output, failure, runner, stats);
                if (example >= 0) record.json.put("example_name", selected.examples.getJSONObject(example).getString("name"));
                String message = failure == null ? "Benchmark complete" : "Benchmark failed";
                try {
                    runStore.save(record);
                } catch (RuntimeException error) {
                    message += ". Could not save this run to history.";
                }
                String outcome = message;
                Bitmap finalOverlay = overlay;
                runOnUiThread(() -> {
                    attempt.record = record;
                    attempt.overlayBitmap = finalOverlay;
                    attempt.outcome = outcome;
                    attempt.state = "success".equals(record.json.optString("status")) ? TestState.RESULT : TestState.FAILED;
                    MainActivity view = attempt.activeView();
                    if (view != null) {
                        view.setBusy(false, outcome);
                        view.displayResult();
                        view.revealResult();
                    }
                });
            } catch (Exception error) {
                runOnUiThread(() -> {
                    attempt.state = TestState.EDITING;
                    MainActivity view = attempt.activeView();
                    if (view != null) view.setBusy(false, "Could not prepare benchmark result.");
                });
            }
        });
    }

    private void run(Uri image, Uri audio, int example) {
        run(image, audio, example, false, null);
    }

    private void run(Uri image, Uri audio, int example, boolean deleteSourceOnFinish, File tempSourceFile) {
        if (busy || session.state == TestState.RUNNING) return;
        if (!project.isImageOnly() && !project.isAudioOnly() && form == null) {
            status.setText("The saved input form could not be opened.");
            return;
        }
        if (example >= 0 && form != null) {
            form.populate(project.examples.optJSONObject(example).optJSONObject("inputs"));
        }
        session.record = null;
        session.overlayBitmap = null;
        JSONObject submitted = form == null ? null : form.snapshot();
        session.submitted = submitted;
        session.state = TestState.RUNNING;
        previousInputs.setVisibility(View.GONE);
        resultActions.setVisibility(View.GONE);
        if (detectionPreview != null) detectionPreview.setVisibility(View.GONE);
        TestSession attempt = session;
        RunStore.Trace trace = new RunStore.Trace(message -> runOnUiThread(() -> {
            MainActivity view = attempt.activeView();
            if (view != null) view.status.setText(message);
        }));
        Project selected = project;
        hideKeyboard();
        setBusy(true, "Running on this phone");
        if (resultBoxContainer != null) resultBoxContainer.removeAllViews();
        if (timelineContainer != null) timelineContainer.removeAllViews();
        executor.submit(() -> {
            File temporaryImage = null;
            File temporaryAudio = null;
            JSONObject output = null;
            String failure = null;
            Bitmap overlay = null;
            try {
                Map<String, Object> inputs = new HashMap<>();
                if (selected.tabularInputs.length() > 0) {
                    inputs.putAll(runner.tabularInputs(submitted, trace));
                }
                trace.begin(runner.modelLoaded());
                File imageSource = null;
                if (selected.hasImageInput()) {
                    trace.accept("Validating image input");
                    if (tempSourceFile != null && deleteSourceOnFinish) {
                        imageSource = tempSourceFile;
                    } else if (image == null) {
                        String assetPath = selected.examples.getJSONObject(example)
                                .getJSONObject("inputs").getJSONObject(selected.imageName).getString("asset");
                        imageSource = selected.assetFile(assetPath);
                    } else {
                        trace.accept("Reading image");
                        temporaryImage = File.createTempFile("test-image-", ".input", getFilesDir());
                        copyImage(image, temporaryImage);
                        imageSource = temporaryImage;
                    }
                    inputs.put(selected.imageName, imageSource);
                }
                if (selected.hasAudioInput()) {
                    trace.accept("Validating audio input");
                    File audioSource;
                    if (audio == null) {
                        String assetPath = selected.examples.getJSONObject(example)
                                .getJSONObject("inputs").getJSONObject(selected.audioName).getString("asset");
                        audioSource = selected.assetFile(assetPath);
                    } else {
                        trace.accept("Reading audio");
                        temporaryAudio = File.createTempFile("test-audio-", ".wav", getFilesDir());
                        copyImage(audio, temporaryAudio);
                        audioSource = temporaryAudio;
                    }
                    inputs.put(selected.audioName, audioSource);
                }
                JSONObject values = runner.result(inputs, trace);
                trace.accept("Preparing output for display");
                RunPresentation.outputs(selected.outputs, values);
                output = values;
                overlay = maybeRenderDetectionOverlay(selected, imageSource, values);
            } catch (Exception | LinkageError error) {
                failure = runError(trace.stage(), error);
            } finally {
                trace.stop(failure);
                if (temporaryImage != null) temporaryImage.delete();
                if (temporaryAudio != null) temporaryAudio.delete();
                if (deleteSourceOnFinish && tempSourceFile != null) tempSourceFile.delete();
            }
            try {
                RunStore.Record record = trace.finish(this, selected, output, failure, runner, null);
                if (example >= 0) record.json.put("example_name", selected.examples.getJSONObject(example).getString("name"));
                String message = failure == null ? "Prediction complete" : "Run failed";
                try {
                    runStore.save(record);
                } catch (RuntimeException error) {
                    message += ". Could not save this run to history.";
                }
                String outcome = message;
                Bitmap finalOverlay = overlay;
                runOnUiThread(() -> {
                    attempt.record = record;
                    attempt.overlayBitmap = finalOverlay;
                    attempt.outcome = outcome;
                    attempt.state = "success".equals(record.json.optString("status")) ? TestState.RESULT : TestState.FAILED;
                    MainActivity view = attempt.activeView();
                    if (view != null) {
                        view.setBusy(false, outcome);
                        view.displayResult();
                        view.revealResult();
                    }
                });
            } catch (Exception error) {
                runOnUiThread(() -> {
                    attempt.state = TestState.EDITING;
                    MainActivity view = attempt.activeView();
                    if (view != null) view.setBusy(false, "Could not prepare this run result.");
                });
            }
        });
    }

    private void hideKeyboard() {
        if (getCurrentFocus() != null) {
            InputMethodManager imm = getSystemService(InputMethodManager.class);
            if (imm != null) {
                imm.hideSoftInputFromWindow(getCurrentFocus().getWindowToken(), 0);
            }
            getCurrentFocus().clearFocus();
        }
    }

    private static Bitmap maybeRenderDetectionOverlay(Project selected, File imageFile, JSONObject values) {
        if (imageFile == null || values == null || selected == null) return null;
        for (int i = 0; i < selected.outputs.length(); i++) {
            JSONObject out = selected.outputs.optJSONObject(i);
            if (out != null && "boxes".equals(out.optString("view"))) {
                JSONArray boxes = values.optJSONArray(out.optString("name"));
                if (boxes != null) {
                    try {
                        return DetectionOverlay.render(imageFile, selected.orientation, boxes, 1080);
                    } catch (IOException ignored) {
                        return null;
                    }
                }
            }
        }
        return null;
    }

    private void copyImage(Uri image, File destination) throws IOException {
        try (InputStream source = getContentResolver().openInputStream(image);
                FileOutputStream output = new FileOutputStream(destination)) {
            if (source == null) {
                throw new IOException("The image could not be read.");
            }
            Pairing.copy(source, output, null, IMAGE_LIMIT);
        }
    }

    private void revealResult() {
        View latest = resultBoxContainer;
        if (latest == null) return;
        latest.post(() -> {
            Rect bounds = new Rect();
            latest.getDrawingRect(bounds);
            bounds.top -= dp(24);
            latest.requestRectangleOnScreen(bounds, true);
        });
    }

    private static String runError(String stage, Throwable error) {
        switch (stage) {
            case "Validating input fields":
                return error instanceof IOException ? error.getMessage() : "Check the required input fields.";
            case "Preparing numeric features":
                return "Enter finite numeric features between -1e12 and 1e12.";
            case "Reading image":
            case "Preparing image":
                return "Could not run this image. Choose a readable JPEG or PNG within 32 MB and 12 megapixels.";
            case "Reading audio":
            case "Preparing audio":
                return "Could not run this audio file. Choose a readable PCM 16-bit WAV file within 32 MB.";
            case "Starting Python":
            case "Loading model":
            case "Loading scaler":
                return "Could not start the project runtime. Try reopening or importing the project again.";
            default:
                return "The pipeline stopped during " + stage.toLowerCase(Locale.ROOT) + ". Check the run log.";
        }
    }

    private void showProjects() {
        LinearLayout page = secondaryPage(PROJECTS, "Projects", this::render);
        if (store == null) {
            connectControls(page);
            return;
        }
        setBusy(true, "Opening project list");
        executor.submit(() -> {
            try {
                List<ProjectStore.Entry> saved = store.projects();
                update(() -> {
                    setBusy(false, "");
                    if (saved.isEmpty()) {
                        LinearLayout empty = card(page);
                        empty.addView(text("No projects saved on this phone.", 16, MUTED, false));
                    } else {
                        for (ProjectStore.Entry candidate : saved) {
                            String id = candidate.id;
                            boolean active = project != null && project.id.equals(id);
                            LinearLayout item = column();
                            item.setBackground(AppTheme.bordered(this,
                                    active ? AppTheme.COBALT_SOFT : AppTheme.CARD,
                                    active ? AppTheme.COBALT : AppTheme.BORDER, 1, 14));
                            item.setPadding(dp(16), dp(14), dp(16), dp(14));
                            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
                            lp.setMargins(0, dp(8), 0, 0);

                            LinearLayout row = new LinearLayout(this);
                            row.setOrientation(LinearLayout.HORIZONTAL);
                            row.setGravity(Gravity.CENTER_VERTICAL);
                            TextView nameView = text(candidate.name, 16, active ? AppTheme.COBALT : INK, true);
                            nameView.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1f));
                            row.addView(nameView);
                            if (active) {
                                row.addView(AppTheme.pill(this, "ACTIVE", AppTheme.COBALT, 0xFFFFFFFF));
                            }
                            item.addView(row);
                            item.setOnClickListener(v -> selectProject(id));
                            page.addView(item, lp);
                        }
                    }
                    if (project != null) destructiveButton(page, "Delete current project", this::confirmDeleteProject);
                    connectControls(page);
                });
            } catch (Exception error) {
                update(() -> {
                    setBusy(false, "The saved projects could not be listed.");
                    connectControls(page);
                });
            }
        });
    }

    private void selectProject(String id) {
        if (project != null && project.id.equals(id)) {
            render();
            return;
        }
        setBusy(true, "Opening project");
        executor.submit(() -> {
            try {
                Project selected = store.select(id);
                changeRunner(selected);
                update(() -> showProject(selected, ""));
            } catch (Exception error) {
                update(() -> setBusy(false, "Could not open that project."));
            }
        });
    }

    private void confirmDeleteProject() {
        Project selected = project;
        new AlertDialog.Builder(this).setTitle("Delete " + selected.name + "?")
                .setMessage("This removes the installed project from this phone. You can manage its saved runs in Run history.")
                .setNegativeButton("Cancel", null).setPositiveButton("Delete", (dialog, which) -> {
                    setBusy(true, "Deleting project");
                    executor.submit(() -> {
                        try {
                            Project next = store.delete(selected.id);
                            changeRunner(next);
                            update(() -> showProject(next, "Project deleted."));
                        } catch (Exception error) {
                            update(() -> setBusy(false, "Could not delete that project."));
                        }
                    });
                }).show();
    }

    private void showHistory() {
        showHistory(0);
    }

    private void showHistory(int offset) {
        showHistory(offset, "");
    }

    private void showHistory(int offset, String notice) {
        historyOffset = offset;
        LinearLayout page = secondaryPage(HISTORY, "Run history", this::render);
        setBusy(true, "Loading run history");
        executor.submit(() -> {
            try {
                List<RunStore.Summary> records = runStore.recent(offset);
                update(() -> {
                    if (offset > 0 && records.isEmpty()) {
                        showHistory(offset - RunStore.PAGE_SIZE, notice);
                        return;
                    }
                    renderHistoryPage(page, offset, records);
                    status.setText(notice);
                });
            } catch (Exception error) {
                update(() -> setBusy(false, "The run history could not be opened."));
            }
        });
    }

    private void renderHistoryPage(LinearLayout page, int offset, List<RunStore.Summary> records) {
        setBusy(false, "");
        if (records.isEmpty()) page.addView(text("No runs saved on this phone.", 16, MUTED, false));
        if (offset > 0) button(page, "Newer runs", false, () -> showHistory(offset - RunStore.PAGE_SIZE));
        DateFormat dateFormat = DateFormat.getDateTimeInstance();
        for (int i = 0; i < Math.min(records.size(), RunStore.PAGE_SIZE); i++) {
            RunStore.Summary record = records.get(i);
            LinearLayout entry = card(page);
            TextView captionView = text(record.caption, 16, INK, true);
            entry.addView(captionView);
            TextView dateView = AppTheme.mono(this, dateFormat.format(new Date(record.started)), 12, MUTED, false);
            dateView.setPadding(0, dp(4), 0, 0);
            entry.addView(dateView);
            entry.setOnClickListener(v -> openRun(record.id));
        }
        if (records.size() > RunStore.PAGE_SIZE) button(page, "Older runs", false, () -> showHistory(offset + RunStore.PAGE_SIZE));
    }

    private void openRun(String id) {
        setBusy(true, "Opening run");
        executor.submit(() -> {
            try {
                RunStore.Record record = runStore.find(id);
                update(() -> {
                    setBusy(false, "");
                    if (record != null) showRun(record);
                    else showHistory();
                });
            } catch (Exception error) {
                update(() -> setBusy(false, "The saved run could not be opened."));
            }
        });
    }

    private void showRun(RunStore.Record record) {
        LinearLayout page = secondaryPage(RUN_DETAIL, "Run details", () -> showHistory(historyOffset));
        LinearLayout metaCard = card(page);
        metaCard.addView(text(record.projectLine(), 19, INK, true));
        TextView dateView = AppTheme.mono(this, record.date(), 12, MUTED, false);
        dateView.setPadding(0, dp(4), 0, 0);
        metaCard.addView(dateView);

        String deviceLine = record.deviceLine();
        if (!deviceLine.isEmpty()) {
            TextView devView = text(deviceLine, 13, MUTED, false);
            devView.setPadding(0, dp(4), 0, 0);
            metaCard.addView(devView);
        }

        JSONObject identity = record.json.optJSONObject("project");
        String fingerprint = identity == null ? "" : identity.optString("content_sha256");
        if (!fingerprint.isEmpty()) {
            String shortSha = fingerprint.length() > 12
                    ? fingerprint.substring(0, 6) + "\u2026" + fingerprint.substring(fingerprint.length() - 4)
                    : fingerprint;
            TextView shaChip = AppTheme.mono(this, "Bundle SHA-256  " + shortSha + " \u00b7 Copy",
                    11, AppTheme.MUTED, false);
            shaChip.setSingleLine(true);
            shaChip.setEllipsize(TextUtils.TruncateAt.MIDDLE);
            shaChip.setBackground(AppTheme.bordered(this, AppTheme.SURFACE, AppTheme.BORDER, 1, 8));
            shaChip.setPadding(dp(10), dp(6), dp(10), dp(6));
            LinearLayout.LayoutParams shaLp = new LinearLayout.LayoutParams(-1, -2);
            shaLp.setMargins(0, dp(8), 0, 0);
            shaChip.setOnClickListener(v -> {
                ClipboardManager cm = (ClipboardManager) getSystemService(CLIPBOARD_SERVICE);
                if (cm != null) {
                    cm.setPrimaryClip(ClipData.newPlainText("Bundle SHA-256", fingerprint));
                    Toast.makeText(this, "Copied Bundle SHA-256", Toast.LENGTH_SHORT).show();
                }
            });
            metaCard.addView(shaChip, shaLp);
        }

        LinearLayout boxes = column();
        ResultViewBuilder.renderResultAndPerformance(this, boxes, record);
        page.addView(boxes);

        button(page, "Save result as JSON", true, () -> chooseExportLocation(record));
        destructiveButton(page, "Delete run", () -> confirmDeleteRun(record));

        LinearLayout timeline = column();
        ResultViewBuilder.renderTimelineBox(this, timeline, record, true);
        page.addView(timeline);
    }

    private LinearLayout secondaryPage(int destination, String title, Runnable back) {
        LinearLayout page = page(destination);
        LinearLayout topRow = new LinearLayout(this);
        topRow.setOrientation(LinearLayout.HORIZONTAL);
        topRow.setGravity(Gravity.CENTER_VERTICAL);
        compactNavButton(topRow, "Back", false, back);
        TextView heading = text(title, 26, INK, true);
        heading.setPadding(dp(12), 0, 0, 0);
        topRow.addView(heading);
        page.addView(topRow);
        page.addView(createStatusRow());
        return page;
    }

    private void chooseExportLocation(RunStore.Record record) {
        if (busy || record == null) {
            return;
        }
        try {
            exportId = record.id();
            String prefix = record.json.has("evaluation")
                    ? "aether-eval-"
                    : (record.json.has("benchmark") ? "aether-benchmark-" : "aether-run-");
            String shortId = exportId.length() >= 8 ? exportId.substring(0, 8) : exportId;
            Intent picker = new Intent(Intent.ACTION_CREATE_DOCUMENT);
            picker.addCategory(Intent.CATEGORY_OPENABLE);
            picker.setType("application/json");
            picker.putExtra(Intent.EXTRA_TITLE, prefix + shortId + ".json");
            startActivityForResult(picker, EXPORT_RUN);
        } catch (ActivityNotFoundException error) {
            exportId = null;
            status.setText("No file picker is available on this phone.");
        }
    }

    private void writeExport(Uri uri) {
        String id = exportId;
        exportId = null;
        if (id == null) {
            return;
        }
        RunStore.Record fallbackRecord = (session.record != null && id.equals(session.record.id()))
                ? session.record
                : null;
        setBusy(true, "Saving result");
        executor.submit(() -> {
            try {
                RunStore.Record record = runStore.find(id);
                if (record == null) {
                    record = fallbackRecord;
                }
                if (record == null) {
                    update(() -> setBusy(false, "This run has already been deleted."));
                    return;
                }
                byte[] data = (record.json.toString(2) + "\n").getBytes(StandardCharsets.UTF_8);
                try (OutputStream output = getContentResolver().openOutputStream(uri, "wt")) {
                    if (output == null) {
                        throw new IOException("Could not open the selected location.");
                    }
                    output.write(data);
                }
                update(() -> {
                    setBusy(false, "Run result saved.");
                    Toast.makeText(this, "Exported JSON", Toast.LENGTH_SHORT).show();
                });
            } catch (Exception error) {
                update(() -> setBusy(false, "Could not save the run result to that location."));
            }
        });
    }

    private void confirmDeleteRun(RunStore.Record record) {
        new AlertDialog.Builder(this).setTitle("Delete this run?")
                .setMessage("This removes the result and its log from this phone.")
                .setNegativeButton("Cancel", null).setPositiveButton("Delete", (dialog, which) -> {
                    setBusy(true, "Deleting run");
                    executor.submit(() -> {
                        try {
                            runStore.delete(record.id());
                            update(() -> {
                                busy = false;
                                if (session.record != null && record.id().equals(session.record.id())) {
                                    session.record = null;
                                    session.submitted = null;
                                    session.state = TestState.EDITING;
                                }
                                showHistory(historyOffset, "Run deleted.");
                            });
                        } catch (Exception error) {
                            update(() -> setBusy(false, "Could not delete that run."));
                        }
                    });
                }).show();
    }

    @Override
    public void onBackPressed() {
        if (busy) {
            return;
        }
        if (screen == RUN_DETAIL) {
            showHistory(historyOffset);
        } else if (screen != HOME) {
            render();
        } else if (session.state == TestState.RESULT || session.state == TestState.FAILED) {
            editTest(false);
        } else {
            super.onBackPressed();
        }
    }

    private void update(Runnable action) {
        runOnUiThread(() -> {
            if (!isFinishing() && !isDestroyed()) {
                action.run();
            }
        });
    }

    private void setBusy(boolean running, String message) {
        busy = running;
        if (form != null) form.setEnabled(!running);
        if (busySpinner != null) busySpinner.setVisibility(running ? View.VISIBLE : View.GONE);
        for (Button action : actions) {
            action.setEnabled(!running);
            action.setAlpha(running ? 0.45f : 1.0f);
        }
        status.setText(message);
    }

    private LinearLayout column() {
        LinearLayout column = new LinearLayout(this);
        column.setOrientation(LinearLayout.VERTICAL);
        return column;
    }

    private LinearLayout card(LinearLayout parent) {
        LinearLayout card = column();
        card.setBackground(AppTheme.bordered(this, AppTheme.CARD, AppTheme.BORDER, 1, 16));
        card.setPadding(dp(16), dp(16), dp(16), dp(16));
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(-1, -2);
        params.setMargins(0, dp(12), 0, dp(4));
        parent.addView(card, params);
        return card;
    }

    private TextView text(String value, int size, int color, boolean bold) {
        return AppTheme.text(this, value, size, color, bold);
    }

    private void compactNavButton(LinearLayout layout, String label, Runnable action) {
        compactNavButton(layout, label, true, action);
    }

    private void compactNavButton(LinearLayout layout, String label, boolean fillWidth, Runnable action) {
        Button button = new Button(this);
        button.setAllCaps(false);
        button.setText(label);
        button.setTextSize(13);
        button.setSingleLine(true);
        button.setEllipsize(TextUtils.TruncateAt.END);
        button.setMinHeight(dp(40));
        button.setTextColor(ACCENT);
        button.setBackground(background(AppTheme.COBALT_SOFT, 10));
        int hPad = dp(fillWidth ? 8 : 14);
        button.setPadding(hPad, dp(6), hPad, dp(6));
        button.setOnClickListener(view -> action.run());
        boolean row = layout.getOrientation() == LinearLayout.HORIZONTAL;
        LinearLayout.LayoutParams params = (row && fillWidth) ? new LinearLayout.LayoutParams(0, -2, 1)
                : new LinearLayout.LayoutParams(-2, -2);
        params.setMargins(row && layout.getChildCount() > 0 ? dp(6) : 0, dp(fillWidth ? 6 : 0), 0, 0);
        layout.addView(button, params);
        actions.add(button);
    }

    private void button(LinearLayout layout, String label, boolean primary, Runnable action) {
        styledButton(layout, label, primary ? 0xFFFFFFFF : ACCENT,
                primary ? ACCENT : AppTheme.COBALT_SOFT, action);
    }

    private void destructiveButton(LinearLayout layout, String label, Runnable action) {
        styledButton(layout, label, AppTheme.DANGER, AppTheme.DANGER_SOFT, action);
    }

    private void styledButton(LinearLayout layout, String label, int textColor, int bgColor, Runnable action) {
        Button button = new Button(this);
        button.setAllCaps(false);
        button.setText(label);
        button.setTextSize(15);
        button.setMaxLines(1);
        button.setEllipsize(TextUtils.TruncateAt.END);
        button.setMinHeight(dp(48));
        button.setTextColor(textColor);
        button.setBackground(background(bgColor, 12));
        button.setPadding(dp(12), dp(8), dp(12), dp(8));
        button.setOnClickListener(view -> action.run());
        boolean row = layout.getOrientation() == LinearLayout.HORIZONTAL;
        LinearLayout.LayoutParams params = row ? new LinearLayout.LayoutParams(0, -2, 1)
                : new LinearLayout.LayoutParams(-1, -2);
        params.setMargins(row && layout.getChildCount() > 0 ? dp(8) : 0, dp(10), 0, 0);
        layout.addView(button, params);
        actions.add(button);
    }

    private GradientDrawable background(int color, int radius) {
        return AppTheme.rounded(this, color, radius);
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }
}
