package dev.aether.mobile;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.res.ColorStateList;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Rect;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.SystemClock;
import android.window.OnBackInvokedCallback;
import android.window.OnBackInvokedDispatcher;
import android.provider.MediaStore;
import android.text.Editable;
import android.text.TextUtils;
import android.text.TextWatcher;
import android.view.Gravity;
import android.view.View;
import android.view.inputmethod.InputMethodManager;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;
import androidx.core.content.FileProvider;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.core.view.WindowInsetsControllerCompat;
import org.json.JSONArray;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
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
    static final int EVAL_CSV = 7;
    private static final int EXPORT_APK = 8;
    private static final int EXPORT_APK_ICON = 9;
    private static final int CAMERA_PERMISSION = 10;
    private static final int IMPORT_BUNDLE = 11;
    private static final int BENCHMARK_WARM_RUNS = 20;
    static final int HOME = 0;
    static final int PROJECTS = 1;
    static final int HISTORY = 2;
    static final int RUN_DETAIL = 3;
    private static final long IMAGE_LIMIT = 32L * 1024 * 1024;
    private static final int INK = AppTheme.INK;
    private static final int MUTED = AppTheme.MUTED;
    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final List<Button> actions = new ArrayList<>();
    private AlertDialog activeDialog;
    private Object backInvokedCallback;
    private int restoredScreen = HOME;
    private ProjectStore store;
    private RunStore runStore;
    private Project project;
    private PipelineRunner runner;
    private TabularForm form;
    private TextView status;
    private ProgressBar busySpinner;
    private Button cancelEvalButton;
    private Runnable cancelEvalAction;
    private LinearLayout resultBoxContainer;
    private LinearLayout timelineContainer;
    private String exportId;
    private boolean busy;
    private int screen;
    enum TestState { EDITING, RUNNING, RESULT, FAILED }
    private static final class PickerResult {
        final int request, result;
        final Intent data;

        PickerResult(int request, int result, Intent data) {
            this.request = request;
            this.result = result;
            this.data = data;
        }
    }

    static final class TestSession {
        // Attached only on the main thread, including when a run outlives a configuration change.
        MainActivity view;
        final EvaluationController evaluationController = new EvaluationController();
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
    private String pendingApkName;
    private boolean pendingApkDevTools;
    private String pendingApkAccentHex;
    private String pendingApkIconPath;
    private Bitmap pendingApkIconBitmap;
    private StandaloneConfig standaloneConfig = StandaloneConfig.normal();
    private Bitmap standaloneIconBitmap;
    private int historyOffset;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        exportId = state == null ? null : state.getString("export_id");
        pickerProject = state == null ? null : state.getString("picker_project");
        pendingCameraPath = state == null ? null : state.getString("pending_camera_path");
        pendingApkName = state == null ? null : state.getString("pending_apk_name");
        pendingApkDevTools = state != null && state.getBoolean("pending_apk_devtools", false);
        pendingApkAccentHex = state == null ? null : state.getString("pending_apk_accent");
        pendingApkIconPath = state == null ? null : state.getString("pending_apk_icon_path");
        historyOffset = state == null ? 0 : Math.max(0, state.getInt("history_offset", 0));
        restoredScreen = state == null ? HOME : state.getInt("screen", HOME);
        standaloneConfig = StandaloneConfig.load(this);
        AppTheme.applyAccent(standaloneConfig.accentColor);
        standaloneIconBitmap = loadStandaloneIcon(standaloneConfig);
        TestSession retained = (TestSession) getLastNonConfigurationInstance();
        if (retained != null) {
            session = retained;
        } else if (state != null) {
            session.projectFolder = state.getString("session_project_folder");
            String savedDraft = state.getString("session_draft");
            if (savedDraft != null && !savedDraft.isEmpty()) {
                try {
                    session.draft = new JSONObject(savedDraft);
                } catch (JSONException ignored) {
                    session.draft = null;
                }
            }
        }
        session.view = this;
        registerBackNavigation();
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
        setBusy(true, standaloneConfig.standalone ? "Loading bundled model" : "Opening saved projects");
        executor.submit(() -> {
            try {
                DeviceSpecs.homeSummary(this);
                store = new ProjectStore(this);
                Project selected = standaloneConfig.standalone
                        ? store.installBundled(standaloneConfig)
                        : store.current();
                changeRunner(selected);
                update(() -> {
                    PickerResult pending = session.pendingPicker;
                    session.pendingPicker = null;
                    String deepLink = session.pendingDeepLink;
                    session.pendingDeepLink = null;
                    showProject(selected, "");
                    openingLibrary = false;
                    int targetScreen = restoredScreen;
                    restoredScreen = HOME;
                    if (pending != null) {
                        acceptPicker(pending.request, pending.result, pending.data);
                    } else if (deepLink != null && !busy) {
                        confirm(deepLink);
                    } else if (!busy && targetScreen == PROJECTS && !standaloneConfig.standalone) {
                        LibraryScreens.showProjects(this, store, project);
                    } else if (!busy && (targetScreen == HISTORY || targetScreen == RUN_DETAIL)) {
                        LibraryScreens.showHistory(this, runStore, historyOffset, "");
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
        if (standaloneConfig != null && standaloneConfig.standalone) return;
        if (intent == null || !Intent.ACTION_VIEW.equals(intent.getAction())) return;
        Uri uri = intent.getData();
        String data = intent.getDataString();
        intent.setData(null);
        if (uri == null || data == null || data.isEmpty()) return;
        String scheme = uri.getScheme();
        if ("content".equalsIgnoreCase(scheme) || "file".equalsIgnoreCase(scheme)) {
            if (!openingLibrary && !busy) {
                importBundleFromUri(uri);
            }
            return;
        }
        if (openingLibrary) {
            session.pendingDeepLink = data;
        } else if (!busy) {
            confirm(data);
        }
    }

    @Override
    protected void onSaveInstanceState(Bundle state) {
        saveDraft();
        state.putString("export_id", exportId);
        state.putString("picker_project", pickerProject);
        state.putString("pending_camera_path", pendingCameraPath);
        state.putString("pending_apk_name", pendingApkName);
        state.putBoolean("pending_apk_devtools", pendingApkDevTools);
        state.putString("pending_apk_accent", pendingApkAccentHex);
        state.putString("pending_apk_icon_path", pendingApkIconPath);
        state.putString("session_project_folder", session.projectFolder);
        if (session.draft != null) {
            state.putString("session_draft", session.draft.toString());
        }
        state.putInt("screen", screen);
        state.putInt("history_offset", historyOffset);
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

    private void configureSystemBars() {
        View decor = getWindow().getDecorView();
        if (decor == null) return;
        WindowInsetsControllerCompat controller = WindowCompat.getInsetsController(getWindow(), decor);
        controller.setAppearanceLightStatusBars(true);
        controller.setAppearanceLightNavigationBars(true);
    }

    private LinearLayout page(int destination) {
        saveDraft();
        form = null;
        screen = destination;
        actions.clear();
        LinearLayout root = column();
        root.setBackgroundColor(AppTheme.PAPER);
        ViewCompat.setOnApplyWindowInsetsListener(root, (view, insets) -> {
            Insets bars = insets.getInsets(
                    WindowInsetsCompat.Type.systemBars()
                            | WindowInsetsCompat.Type.displayCutout()
                            | WindowInsetsCompat.Type.ime());
            view.setPadding(bars.left, bars.top, bars.right, bars.bottom);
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
        ViewCompat.requestApplyInsets(root);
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
        busySpinner.setIndeterminateTintList(ColorStateList.valueOf(AppTheme.activeAccent));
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
        boolean isStandalone = standaloneConfig != null && standaloneConfig.standalone;
        boolean showDevTools = !isStandalone || standaloneConfig.showDevTools;
        LinearLayout page = page(HOME);
        LinearLayout brandRow = new LinearLayout(this);
        brandRow.setOrientation(LinearLayout.HORIZONTAL);
        brandRow.setGravity(Gravity.CENTER_VERTICAL);
        ImageView brandMark = new ImageView(this);
        if (standaloneIconBitmap != null) {
            brandMark.setImageBitmap(standaloneIconBitmap);
            brandMark.setScaleType(ImageView.ScaleType.FIT_CENTER);
        } else {
            brandMark.setImageResource(R.drawable.ic_brand_mark);
        }
        brandMark.setContentDescription(null);
        LinearLayout.LayoutParams markLp = new LinearLayout.LayoutParams(dp(32), dp(32));
        markLp.setMarginEnd(dp(10));
        brandRow.addView(brandMark, markLp);
        String headerTitle = isStandalone ? standaloneConfig.appName : "AetherML";
        TextView brandTitle = text(headerTitle, isStandalone ? 24 : 30, INK, true);
        brandTitle.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1f));
        brandRow.addView(brandTitle);
        String headerBadge = isStandalone
                ? (project != null ? "v" + project.version : "Offline")
                : ("v" + BuildConfig.VERSION_NAME);
        brandRow.addView(AppTheme.pill(this, headerBadge, AppTheme.SURFACE, MUTED));
        page.addView(brandRow);
        if (showDevTools) {
            String hardwareSpec = DeviceSpecs.homeSummary(this);
            if (!hardwareSpec.isEmpty()) {
                TextView specLine = AppTheme.mono(this, hardwareSpec, 12, MUTED, false);
                specLine.setPadding(0, dp(3), 0, dp(8));
                page.addView(specLine);
            }
        }
        LinearLayout shortcuts = new LinearLayout(this);
        shortcuts.setOrientation(LinearLayout.HORIZONTAL);
        page.addView(shortcuts);
        if (!isStandalone) {
            compactNavButton(shortcuts, "Projects", () -> LibraryScreens.showProjects(this, store, project));
        }
        compactNavButton(shortcuts, "Run history", () -> LibraryScreens.showHistory(this, runStore, 0, ""));
        if (showDevTools) {
            compactNavButton(shortcuts, "Runtime", () -> LibraryScreens.showRuntimeDialog(this));
        }
        if (!message.isEmpty()) {
            TextView notice = text(message, 14, AppTheme.activeAccentText, true);
            notice.setBackground(AppTheme.bordered(this, AppTheme.activeAccentSoft, AppTheme.BORDER, 1, 10));
            notice.setPadding(dp(12), dp(8), dp(12), dp(8));
            LinearLayout.LayoutParams noticeLp = new LinearLayout.LayoutParams(-1, -2);
            noticeLp.setMargins(0, dp(12), 0, 0);
            page.addView(notice, noticeLp);
        }
        form = null;
        LinearLayout statusRow = createStatusRow();
        if (project != null) {
            LinearLayout test = card(page);
            if (!isStandalone || !project.name.equals(headerTitle)) {
                test.addView(text(project.name, 22, INK, true));
            }
            if (!isStandalone || showDevTools) {
                RuntimeConfig rtCfg = RuntimeConfig.load(this);
                LinearLayout metaPills = new LinearLayout(this);
                metaPills.setOrientation(LinearLayout.HORIZONTAL);
                LinearLayout.LayoutParams mpLp = new LinearLayout.LayoutParams(-1, -2);
                mpLp.setMargins(0, dp(6), 0, dp(4));
                metaPills.addView(AppTheme.pill(this, "v" + project.version, AppTheme.SURFACE, AppTheme.MUTED));
                TextView rtPill = AppTheme.pill(this, rtCfg.acceleratorLabel() + " \u00b7 " + rtCfg.threadLabel() + "T",
                        AppTheme.activeAccentSoft, AppTheme.activeAccentText);
                LinearLayout.LayoutParams rtLp = new LinearLayout.LayoutParams(-2, -2);
                rtLp.setMargins(dp(6), 0, 0, 0);
                metaPills.addView(rtPill, rtLp);
                test.addView(metaPills, mpLp);
            }

            if (project.isImageOnly()) {
                button(test, "Choose " + project.imageLabel, true, () -> openImage(TEST_IMAGE));
                button(test, "Take photo", false, this::capturePhotoWithPermission);
            } else if (project.isAudioOnly()) {
                button(test, "Choose " + project.audioLabel, true, () -> openAudio(TEST_AUDIO));
            } else {
                try {
                    Runnable imeDone = (!project.hasImageInput() && !project.hasAudioInput())
                            ? () -> run(null, null, -1)
                            : this::hideKeyboard;
                    form = new TabularForm(this, test, project.tabularInputs, MUTED, dp(12),
                            this::markPreviousInputs, imeDone);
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
            if (project.examples.length() > 0) {
                button(test, "Try an example", false, this::chooseExample);
            }
            if (showDevTools || !isStandalone) {
                View divider = new View(this);
                divider.setBackgroundColor(AppTheme.BORDER);
                LinearLayout.LayoutParams divLp = new LinearLayout.LayoutParams(-1, dp(1));
                divLp.setMargins(0, dp(14), 0, dp(6));
                test.addView(divider, divLp);
                test.addView(AppTheme.mono(this, "BENCHMARK & EXPORT", 11, MUTED, true));
            }
            if (showDevTools) {
                LinearLayout toolsRow = new LinearLayout(this);
                toolsRow.setOrientation(LinearLayout.HORIZONTAL);
                button(toolsRow, "Benchmark (" + BENCHMARK_WARM_RUNS + "\u00d7)", false, this::startBenchmark);
                button(toolsRow, "Evaluate test set", false, () -> session.evaluationController.start(this, project));
                test.addView(toolsRow);
            }
            if (!isStandalone) {
                button(test, "Export standalone APK", false, () -> showExportApkDialog(project));
            }
            test.addView(statusRow);

            cancelEvalButton = new Button(this);
            cancelEvalButton.setAllCaps(false);
            cancelEvalButton.setText("Cancel evaluation");
            cancelEvalButton.setTextSize(14);
            cancelEvalButton.setMinHeight(dp(48));
            cancelEvalButton.setMinimumHeight(dp(48));
            cancelEvalButton.setTextColor(AppTheme.DANGER);
            cancelEvalButton.setBackground(background(AppTheme.DANGER_SOFT, 10));
            cancelEvalButton.setPadding(dp(12), dp(6), dp(12), dp(6));
            LinearLayout.LayoutParams cancelLp = new LinearLayout.LayoutParams(-1, -2);
            cancelLp.setMargins(0, dp(8), 0, 0);
            cancelEvalButton.setVisibility(session.evaluationController.isRunning() ? View.VISIBLE : View.GONE);
            cancelEvalButton.setOnClickListener(v -> {
                if (cancelEvalAction != null) {
                    cancelEvalAction.run();
                } else {
                    session.evaluationController.cancelActive(this);
                }
            });
            test.addView(cancelEvalButton, cancelLp);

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
                    13, AppTheme.VERMILION_TEXT, true);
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
            if (showDevTools) {
                button(resultActions, "Export result as JSON", false, () -> chooseExportLocation(session.record));
            }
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

    boolean isConsumerMode() {
        return standaloneConfig != null && standaloneConfig.standalone && !standaloneConfig.showDevTools;
    }

    void displayResult() {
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
        boolean consumerMode = isConsumerMode();
        ResultViewBuilder.renderResultAndPerformance(this, resultBoxContainer, record, consumerMode);
        if (consumerMode && !record.json.has("evaluation")) {
            ResultViewBuilder.renderConsumerTechnicalDrawer(this, timelineContainer, record);
        } else {
            ResultViewBuilder.renderTimelineBox(this, timelineContainer, record, false);
        }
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

    void connectControls(LinearLayout page) {
        if (project == null) {
            LinearLayout demoCard = card(page);
            demoCard.addView(text("Try AetherML right now", 19, INK, true));
            TextView demoSub = text(
                    "Load the built-in House Price ONNX demo model offline — no laptop or QR needed.",
                    13, MUTED, false);
            demoSub.setPadding(0, dp(4), 0, dp(4));
            demoCard.addView(demoSub);
            button(demoCard, "Try built-in demo model", true, this::loadDemoProject);
        }
        LinearLayout connect = card(page);
        connect.addView(text(project == null ? "Import your own model" : "Import a project", 19, INK, true));
        TextView sub = text("Scan the QR code from aether serve, import a .aether file, or open a saved QR image.",
                13, MUTED, false);
        sub.setPadding(0, dp(4), 0, dp(4));
        connect.addView(sub);
        button(connect, "Scan project QR", false,
                () -> startActivityForResult(new Intent(this, ScanActivity.class), SCAN));
        button(connect, "Import .aether file", false, this::openBundleFile);
        button(connect, "Open QR image", false, () -> openImage(QR_IMAGE));
        if (project != null) {
            button(connect, "Load built-in demo model", false, this::loadDemoProject);
        }
        if (project == null) {
            LinearLayout guide = column();
            guide.setBackground(AppTheme.rounded(this, AppTheme.NAVY, 18));
            guide.setPadding(dp(18), dp(16), dp(18), dp(16));
            LinearLayout.LayoutParams gLp = new LinearLayout.LayoutParams(-1, -2);
            gLp.setMargins(0, dp(12), 0, dp(4));
            guide.addView(AppTheme.mono(this, "LAPTOP QUICKSTART", 11, 0xFF93A7C3, true));
            TextView heading = text("Try the demo from your terminal in 15s", 16, 0xFFF8FAFC, true);
            heading.setPadding(0, dp(6), 0, dp(8));
            guide.addView(heading);
            TextView cmd = AppTheme.mono(this, "$ pip install aether-mobile\n$ aether demo",
                    13, 0xFFFCEEE8, false);
            cmd.setBackground(AppTheme.bordered(this, 0xFF0B1C34, 0xFF1F3656, 1, 10));
            cmd.setPadding(dp(12), dp(10), dp(12), dp(10));
            guide.addView(cmd);
            page.addView(guide, gLp);
        }
    }

    private void loadDemoProject() {
        if (busy || store == null) return;
        setBusy(true, "Loading built-in demo model");
        executor.submit(() -> {
            try {
                ProjectStore.ImportResult imported = store.importFromAsset(ProjectStore.DEMO_ASSET);
                changeRunner(imported.project);
                update(() -> showProject(
                        imported.project,
                        "Demo model ready \u2014 tap Run prediction or Try an example."));
            } catch (Exception | LinkageError error) {
                update(() -> setBusy(false, "Could not load the built-in demo model."));
            }
        });
    }

    private void openBundleFile() {
        if (busy) return;
        Intent picker = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        picker.setType("*/*");
        picker.addCategory(Intent.CATEGORY_OPENABLE);
        startActivityForResult(picker, IMPORT_BUNDLE);
    }

    private void importBundleFromUri(Uri uri) {
        if (busy || store == null || uri == null) return;
        setBusy(true, "Checking and importing .aether bundle");
        executor.submit(() -> {
            try (InputStream stream = getContentResolver().openInputStream(uri)) {
                if (stream == null) {
                    throw new IOException("Could not read the selected file.");
                }
                ProjectStore.ImportResult imported = store.importFromStream(stream);
                changeRunner(imported.project);
                update(() -> showProject(imported.project, "Project ready for offline testing."));
            } catch (Exception | LinkageError error) {
                update(() -> setBusy(false, importError(error)));
            }
        });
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
        if (session.evaluationController.isRunning()) {
            setBusy(true, "Evaluating test set");
            setEvaluationUiRunning(true, () -> session.evaluationController.cancelActive(this));
        } else if (session.state == TestState.RUNNING) {
            setBusy(true, "Running on this phone");
        }
    }

    void showTrackedDialog(AlertDialog dialog) {
        if (isFinishing() || isDestroyed()) {
            return;
        }
        dismissActiveDialog();
        activeDialog = dialog;
        dialog.show();
    }

    private void dismissActiveDialog() {
        if (activeDialog != null) {
            try {
                if (activeDialog.isShowing()) {
                    activeDialog.dismiss();
                }
            } catch (IllegalArgumentException ignored) {
                // Window may already be detached during activity teardown.
            }
            activeDialog = null;
        }
    }

    private void registerBackNavigation() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            OnBackInvokedCallback cb = () -> handleBackNavigation(false);
            backInvokedCallback = cb;
            getOnBackInvokedDispatcher().registerOnBackInvokedCallback(
                    OnBackInvokedDispatcher.PRIORITY_DEFAULT, cb);
        }
    }

    @Override
    protected void onDestroy() {
        dismissActiveDialog();
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && backInvokedCallback != null) {
            getOnBackInvokedDispatcher().unregisterOnBackInvokedCallback(
                    (OnBackInvokedCallback) backInvokedCallback);
            backInvokedCallback = null;
        }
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

    void renderHome() {
        render("");
    }

    boolean isBusy() {
        return busy;
    }

    boolean isSessionRunning() {
        return session.state == TestState.RUNNING;
    }

    void markPickerProject(String folderName) {
        pickerProject = folderName;
    }

    Project currentProject() {
        return project;
    }

    PipelineRunner currentRunner() {
        return runner;
    }

    RunStore currentRunStore() {
        return runStore;
    }

    ExecutorService executor() {
        return executor;
    }

    int historyOffset() {
        return historyOffset;
    }

    void setHistoryOffset(int offset) {
        historyOffset = offset;
    }

    void setStatusText(String textValue) {
        if (status != null) {
            status.setText(textValue);
        }
    }

    TestSession prepareSessionForEvaluation() {
        session.record = null;
        session.overlayBitmap = null;
        session.submitted = null;
        session.state = TestState.RUNNING;
        previousInputs.setVisibility(View.GONE);
        resultActions.setVisibility(View.GONE);
        if (detectionPreview != null) detectionPreview.setVisibility(View.GONE);
        hideKeyboard();
        setBusy(true, "Loading test set");
        if (resultBoxContainer != null) resultBoxContainer.removeAllViews();
        if (timelineContainer != null) timelineContainer.removeAllViews();
        return session;
    }

    void setEvaluationUiRunning(boolean running, Runnable cancelAction) {
        cancelEvalAction = cancelAction;
        if (cancelEvalButton != null) {
            cancelEvalButton.setVisibility(running ? View.VISIBLE : View.GONE);
            cancelEvalButton.setEnabled(running);
        }
    }

    void applyRuntimeConfig(RuntimeConfig updated) {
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
        if (request == EXPORT_APK) {
            if (result == RESULT_OK && data != null && data.getData() != null) {
                writeApkExport(data.getData());
            } else {
                clearPendingApkDraft();
            }
            return;
        }
        if (request == EXPORT_APK_ICON) {
            if (!busy && result == RESULT_OK && data != null && data.getData() != null) {
                handleExportApkIconPicked(data.getData());
            } else if (!busy && project != null) {
                showExportApkDialog(project);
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
        } else if (request == IMPORT_BUNDLE && data.getData() != null) {
            importBundleFromUri(data.getData());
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
                String fallbackName = project.hasMediaInput() ? "test.zip" : "test.csv";
                String label = EvaluationController.resolveDisplayName(this, csvUri, fallbackName);
                session.evaluationController.runEvaluation(this, null, csvUri, label);
            } else {
                status.setText("The project changed. Choose a dataset file for the current project.");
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
            showTrackedDialog(new AlertDialog.Builder(this)
                    .setTitle(pairing.projectName)
                    .setMessage("Download version " + pairing.projectVersion + " from " + pairing.computer() + "?\n\n"
                            + (pairing.requiredRuntime == null ? "Runtime will be checked after download."
                            : "Required runtime " + pairing.requiredRuntime.replace('@', ' '))
                            + "\n\nOnly continue if this is your computer.")
                    .setNegativeButton("Cancel", null)
                    .setPositiveButton("Download", (dialog, which) -> download(pairing))
                    .create());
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
            return "Could not reach the computer. Check same Wi-Fi and firewall (port 8765), or tap Import .aether file.";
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
            showTrackedDialog(new AlertDialog.Builder(this).setTitle("Examples")
                    .setItems(labels, (dialog, index) -> run(null, null, index)).create());
        } catch (Exception error) {
            status.setText("The saved examples could not be opened.");
        }
    }

    static JSONObject latencyToJson(EvalMetrics.LatencySummary latency) throws JSONException {
        return new JSONObject()
                .put("min_ms", latency.minMs)
                .put("median_ms", latency.medianMs)
                .put("p95_ms", latency.p95Ms)
                .put("max_ms", latency.maxMs)
                .put("mean_ms", latency.meanMs)
                .put("total_ms", latency.totalMs)
                .put("throughput_rps", latency.throughputRps);
    }

    static JSONObject regressionToJson(EvalMetrics.RegressionSummary r) throws JSONException {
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

    static JSONObject classificationToJson(EvalMetrics.ClassificationSummary c) throws JSONException {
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
            showTrackedDialog(new AlertDialog.Builder(this).setTitle("Benchmark example")
                    .setItems(labels, (dialog, index) -> runBenchmark(index)).create());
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
        if (form != null && project.tabularInputs.length() > 0) {
            String validationError = form.validate(project.tabularInputs);
            if (validationError != null) {
                status.setText(validationError);
                return;
            }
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
        if (form != null && project.tabularInputs.length() > 0) {
            String validationError = form.validate(project.tabularInputs);
            if (validationError != null) {
                if (deleteSourceOnFinish && tempSourceFile != null && !executor.isShutdown()) {
                    executor.submit(tempSourceFile::delete);
                }
                status.setText(validationError);
                return;
            }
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
            if (out == null) continue;
            String view = out.optString("view");
            String name = out.optString("name");
            try {
                if ("boxes".equals(view)) {
                    JSONArray boxes = values.optJSONArray(name);
                    if (boxes != null) {
                        return DetectionOverlay.render(imageFile, selected.orientation, boxes, 1080);
                    }
                } else if ("mask".equals(view)) {
                    JSONObject mask = values.optJSONObject(name);
                    if (mask != null) {
                        return DetectionOverlay.renderMask(imageFile, selected.orientation, mask, 1080);
                    }
                } else if ("keypoints".equals(view)) {
                    JSONObject kp = values.optJSONObject(name);
                    if (kp != null) {
                        return DetectionOverlay.renderKeypoints(imageFile, selected.orientation, kp, 1080);
                    }
                }
            } catch (IOException ignored) {
                return null;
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

    void revealResult() {
        View latest = resultBoxContainer;
        if (latest == null) return;
        latest.post(() -> {
            Rect bounds = new Rect();
            latest.getDrawingRect(bounds);
            bounds.top -= dp(24);
            latest.requestRectangleOnScreen(bounds, true);
        });
    }

    static String runError(String stage, Throwable error) {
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

    void selectProjectFromLibrary(String id) {
        if (busy) return;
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

    void deleteProjectFromLibrary(String id) {
        if (busy) return;
        setBusy(true, "Deleting project");
        executor.submit(() -> {
            try {
                Project next = store.delete(id);
                changeRunner(next);
                update(() -> showProject(next, "Project deleted."));
            } catch (Exception error) {
                update(() -> setBusy(false, "Could not delete that project."));
            }
        });
    }

    void deleteRunFromLibrary(String id) {
        if (busy) return;
        setBusy(true, "Deleting run");
        executor.submit(() -> {
            try {
                runStore.delete(id);
                update(() -> {
                    busy = false;
                    if (session.record != null && id.equals(session.record.id())) {
                        session.record = null;
                        session.submitted = null;
                        session.state = TestState.EDITING;
                    }
                    LibraryScreens.showHistory(this, runStore, historyOffset, "Run deleted.");
                });
            } catch (Exception error) {
                update(() -> setBusy(false, "Could not delete that run."));
            }
        });
    }

    LinearLayout secondaryPage(int destination, String title, Runnable back) {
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

    void chooseExportLocation(RunStore.Record record) {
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

    private Bitmap loadStandaloneIcon(StandaloneConfig cfg) {
        if (cfg == null || !cfg.standalone || cfg.iconAsset == null || cfg.iconAsset.isEmpty()) {
            return null;
        }
        try (InputStream stream = getAssets().open(cfg.iconAsset)) {
            return BitmapFactory.decodeStream(stream);
        } catch (IOException ignored) {
            return null;
        }
    }

    private void clearPendingApkDraft() {
        if (pendingApkIconPath != null) {
            final File stale = new File(pendingApkIconPath);
            if (!executor.isShutdown()) {
                executor.submit(stale::delete);
            }
        }
        pendingApkName = null;
        pendingApkDevTools = false;
        pendingApkAccentHex = null;
        pendingApkIconPath = null;
        pendingApkIconBitmap = null;
    }

    private void handleExportApkIconPicked(Uri uri) {
        if (busy) {
            return;
        }
        setBusy(true, "Loading app icon");
        executor.submit(() -> {
            File dest = null;
            try {
                File workDir = new File(getCacheDir(), "apk-export-work");
                if (!workDir.isDirectory() && !workDir.mkdirs()) {
                    throw new IOException("Could not prepare icon workspace.");
                }
                dest = new File(workDir, "pending-export-icon.img");
                copyImage(uri, dest);
                BitmapFactory.Options bounds = new BitmapFactory.Options();
                bounds.inJustDecodeBounds = true;
                BitmapFactory.decodeFile(dest.getPath(), bounds);
                if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
                    dest.delete();
                    throw new IOException("Selected file is not a supported image.");
                }
                Bitmap previewBmp = ApkExporter.decodeSquareBitmap(dest, 192);
                final String iconPath = dest.getPath();
                update(() -> {
                    pendingApkIconPath = iconPath;
                    pendingApkIconBitmap = previewBmp;
                    setBusy(false, "");
                    if (project != null) {
                        showExportApkDialog(project);
                    }
                });
            } catch (Exception error) {
                if (dest != null) {
                    dest.delete();
                }
                update(() -> {
                    setBusy(false, "");
                    Toast.makeText(this, "Could not use that image: " + error.getMessage(), Toast.LENGTH_SHORT).show();
                    if (project != null) {
                        showExportApkDialog(project);
                    }
                });
            }
        });
    }

    private void launchApkIconPicker() {
        try {
            Intent picker = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            picker.setType("image/*");
            picker.addCategory(Intent.CATEGORY_OPENABLE);
            picker.putExtra(Intent.EXTRA_MIME_TYPES, new String[] {"image/png", "image/jpeg", "image/webp"});
            startActivityForResult(picker, EXPORT_APK_ICON);
        } catch (ActivityNotFoundException error) {
            status.setText("No image picker is available on this phone.");
        }
    }

    private void bindExportIconPreview(ImageView preview, Button resetBtn) {
        if (pendingApkIconBitmap != null && !pendingApkIconBitmap.isRecycled()) {
            preview.setImageBitmap(pendingApkIconBitmap);
            preview.setScaleType(ImageView.ScaleType.CENTER_CROP);
            resetBtn.setVisibility(View.VISIBLE);
            return;
        }
        preview.setImageResource(R.drawable.ic_brand_mark);
        preview.setScaleType(ImageView.ScaleType.FIT_CENTER);
        resetBtn.setVisibility(View.GONE);
        final String path = pendingApkIconPath;
        if (path == null) {
            return;
        }
        executor.submit(() -> {
            Bitmap decoded = null;
            File f = new File(path);
            if (f.isFile()) {
                try {
                    decoded = ApkExporter.decodeSquareBitmap(f, 192);
                } catch (IOException ignored) {
                    decoded = null;
                }
            }
            final Bitmap finalBmp = decoded;
            update(() -> {
                if (path.equals(pendingApkIconPath) && finalBmp != null) {
                    pendingApkIconBitmap = finalBmp;
                    preview.setImageBitmap(finalBmp);
                    preview.setScaleType(ImageView.ScaleType.CENTER_CROP);
                    resetBtn.setVisibility(View.VISIBLE);
                }
            });
        });
    }

    void showExportApkDialog(Project target) {
        if (busy || target == null || store == null) {
            return;
        }
        ScrollView scroll = new ScrollView(this);
        LinearLayout box = column();
        int pad = dp(20);
        box.setPadding(pad, dp(12), pad, dp(4));
        scroll.addView(box);

        box.addView(text("App name", 14, INK, true));
        EditText nameInput = new EditText(this);
        String initialName = (pendingApkName != null && !pendingApkName.trim().isEmpty())
                ? pendingApkName
                : target.name;
        nameInput.setText(initialName);
        nameInput.setSingleLine(true);
        nameInput.setSelection(nameInput.getText().length());
        box.addView(nameInput);

        // Accent color picker (8 presets)
        String initialAccent = StandaloneTheme.normalizeHex(pendingApkAccentHex);
        if (initialAccent == null) {
            initialAccent = StandaloneTheme.PRESET_HEX[0];
        }
        final String[] selectedAccent = new String[] {initialAccent};

        LinearLayout accentHdr = new LinearLayout(this);
        accentHdr.setOrientation(LinearLayout.HORIZONTAL);
        accentHdr.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams ahLp = new LinearLayout.LayoutParams(-1, -2);
        ahLp.setMargins(0, dp(12), 0, dp(6));
        TextView accentLbl = text("Accent color", 14, INK, true);
        accentLbl.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1f));
        accentHdr.addView(accentLbl);
        TextView accentHexView = AppTheme.mono(this, selectedAccent[0], 12, MUTED, true);
        accentHdr.addView(accentHexView);
        box.addView(accentHdr, ahLp);

        LinearLayout swatchGrid = column();
        final FrameLayout[] swatchCells = new FrameLayout[StandaloneTheme.PRESET_HEX.length];
        final View[] swatchDots = new View[StandaloneTheme.PRESET_HEX.length];
        final boolean[] syncingHex = new boolean[] {false};

        EditText customHexInput = new EditText(this);
        customHexInput.setSingleLine(true);
        customHexInput.setTextSize(14);
        customHexInput.setTextColor(INK);
        customHexInput.setHint("Custom hex (e.g. #0F766E)");
        customHexInput.setHintTextColor(MUTED);
        customHexInput.setBackground(AppTheme.bordered(this, AppTheme.PAPER, AppTheme.BORDER, 1, 10));
        customHexInput.setPadding(dp(12), dp(10), dp(12), dp(10));
        customHexInput.setMinimumHeight(dp(48));
        customHexInput.setText(selectedAccent[0]);

        Runnable refreshSwatches = () -> {
            accentHexView.setText(selectedAccent[0]);
            for (int i = 0; i < swatchDots.length; i++) {
                String hex = StandaloneTheme.PRESET_HEX[i];
                int fill = StandaloneTheme.parseColor(hex, AppTheme.COBALT);
                boolean isSel = hex.equalsIgnoreCase(selectedAccent[0]);
                GradientDrawable oval = new GradientDrawable();
                oval.setShape(GradientDrawable.OVAL);
                oval.setColor(fill);
                oval.setStroke(isSel ? Math.max(3, dp(3)) : Math.max(1, dp(1)),
                        isSel ? AppTheme.INK : AppTheme.BORDER);
                swatchDots[i].setBackground(oval);
                swatchCells[i].setSelected(isSel);
                ViewCompat.setStateDescription(swatchCells[i], isSel ? "Selected" : "Not selected");
            }
        };

        int cols = 4;
        for (int rowIdx = 0; rowIdx < (StandaloneTheme.PRESET_HEX.length + cols - 1) / cols; rowIdx++) {
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setGravity(Gravity.CENTER_VERTICAL);
            for (int c = 0; c < cols; c++) {
                int i = rowIdx * cols + c;
                if (i >= StandaloneTheme.PRESET_HEX.length) {
                    row.addView(new View(this), new LinearLayout.LayoutParams(0, dp(48), 1f));
                    continue;
                }
                final String hex = StandaloneTheme.PRESET_HEX[i];
                FrameLayout cell = new FrameLayout(this);
                cell.setMinimumWidth(dp(48));
                cell.setMinimumHeight(dp(48));
                cell.setClickable(true);
                cell.setFocusable(true);
                cell.setContentDescription(StandaloneTheme.PRESET_NAMES[i] + " (" + hex + ")");
                GradientDrawable mask = new GradientDrawable();
                mask.setShape(GradientDrawable.OVAL);
                mask.setColor(0xFFFFFFFF);
                cell.setBackground(new RippleDrawable(
                        ColorStateList.valueOf(0x220B1626), null, mask));

                View dot = new View(this);
                dot.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO);
                FrameLayout.LayoutParams dotLp = new FrameLayout.LayoutParams(dp(32), dp(32), Gravity.CENTER);
                cell.addView(dot, dotLp);

                cell.setOnClickListener(v -> {
                    selectedAccent[0] = hex;
                    syncingHex[0] = true;
                    customHexInput.setText(hex);
                    customHexInput.setError(null);
                    syncingHex[0] = false;
                    refreshSwatches.run();
                });
                swatchCells[i] = cell;
                swatchDots[i] = dot;
                row.addView(cell, new LinearLayout.LayoutParams(0, dp(48), 1f));
            }
            swatchGrid.addView(row, new LinearLayout.LayoutParams(-1, -2));
        }
        refreshSwatches.run();
        box.addView(swatchGrid);

        customHexInput.addTextChangedListener(new TextWatcher() {
            public void beforeTextChanged(CharSequence s, int start, int count, int after) {}
            public void onTextChanged(CharSequence s, int start, int before, int count) {}
            public void afterTextChanged(Editable s) {
                if (syncingHex[0]) return;
                String raw = s == null ? "" : s.toString().trim();
                if (raw.isEmpty()) {
                    customHexInput.setError(null);
                    return;
                }
                String norm = StandaloneTheme.normalizeHex(raw);
                if (norm != null) {
                    selectedAccent[0] = norm;
                    customHexInput.setError(null);
                    refreshSwatches.run();
                } else {
                    customHexInput.setError("Use 6-digit hex like #0F766E");
                }
            }
        });
        LinearLayout.LayoutParams hexLp = new LinearLayout.LayoutParams(-1, -2);
        hexLp.setMargins(0, dp(8), 0, 0);
        box.addView(customHexInput, hexLp);

        // App icon picker row
        TextView iconLbl = text("App icon (optional)", 14, INK, true);
        iconLbl.setPadding(0, dp(14), 0, dp(6));
        box.addView(iconLbl);

        LinearLayout iconRow = new LinearLayout(this);
        iconRow.setOrientation(LinearLayout.HORIZONTAL);
        iconRow.setGravity(Gravity.CENTER_VERTICAL);

        ImageView iconPreview = new ImageView(this);
        iconPreview.setBackground(AppTheme.bordered(this, AppTheme.SURFACE, AppTheme.BORDER, 1, 10));
        iconPreview.setPadding(dp(4), dp(4), dp(4), dp(4));
        iconPreview.setContentDescription("Selected app icon preview");
        LinearLayout.LayoutParams prevLp = new LinearLayout.LayoutParams(dp(44), dp(44));
        prevLp.setMarginEnd(dp(10));
        iconRow.addView(iconPreview, prevLp);

        Button pickIconBtn = new Button(this);
        pickIconBtn.setAllCaps(false);
        pickIconBtn.setText("Choose icon");
        pickIconBtn.setTextSize(13);
        pickIconBtn.setMinHeight(dp(48));
        pickIconBtn.setMinimumHeight(dp(48));
        pickIconBtn.setTextColor(AppTheme.activeAccentText);
        pickIconBtn.setBackground(background(AppTheme.activeAccentSoft, 10));
        pickIconBtn.setPadding(dp(12), dp(8), dp(12), dp(8));
        LinearLayout.LayoutParams pickLp = new LinearLayout.LayoutParams(-2, -2);
        pickLp.setMarginEnd(dp(8));
        iconRow.addView(pickIconBtn, pickLp);

        Button resetIconBtn = new Button(this);
        resetIconBtn.setAllCaps(false);
        resetIconBtn.setText("Reset");
        resetIconBtn.setTextSize(13);
        resetIconBtn.setMinHeight(dp(48));
        resetIconBtn.setMinimumHeight(dp(48));
        resetIconBtn.setTextColor(MUTED);
        resetIconBtn.setBackground(background(AppTheme.SURFACE, 10));
        resetIconBtn.setPadding(dp(12), dp(8), dp(12), dp(8));
        iconRow.addView(resetIconBtn, new LinearLayout.LayoutParams(-2, -2));
        box.addView(iconRow);

        bindExportIconPreview(iconPreview, resetIconBtn);

        String pkgId = AxmlPatcher.sanitizePackageId(target.id);
        String stripHint = "onnx".equals(target.adapter.id)
                ? "Strips unused LiteRT runtime (~4.5 MB saved)."
                : ("litert".equals(target.adapter.id)
                        ? "Strips unused ONNX Runtime (~18.5 MB saved)."
                        : "");
        TextView info = text("Package ID: " + pkgId + "\n"
                + "Installs side-by-side as its own offline app without QR setup.\n"
                + stripHint, 12, MUTED, false);
        info.setPadding(0, dp(10), 0, dp(8));
        box.addView(info);

        CheckBox devToolsBox = new CheckBox(this);
        devToolsBox.setText("Include Benchmark & Evaluation tools");
        devToolsBox.setChecked(pendingApkDevTools);
        box.addView(devToolsBox);

        AlertDialog dialog = new AlertDialog.Builder(this)
                .setTitle("Export standalone APK")
                .setView(scroll)
                .setOnCancelListener(d -> clearPendingApkDraft())
                .setNeutralButton("Cancel", (d, which) -> clearPendingApkDraft())
                .setNegativeButton("Share APK", (d, which) -> {
                    String name = nameInput.getText().toString().trim();
                    if (name.isEmpty()) name = target.name;
                    String accentHex = selectedAccent[0];
                    File iconFile = pendingApkIconPath == null ? null : new File(pendingApkIconPath);
                    pendingApkName = null;
                    pendingApkDevTools = false;
                    pendingApkAccentHex = null;
                    pendingApkIconPath = null;
                    shareStandaloneApk(target, name, devToolsBox.isChecked(), accentHex, iconFile);
                })
                .setPositiveButton("Save APK", (d, which) -> {
                    String name = nameInput.getText().toString().trim();
                    if (name.isEmpty()) name = target.name;
                    launchApkSavePicker(target, name, devToolsBox.isChecked(), selectedAccent[0]);
                })
                .create();

        pickIconBtn.setOnClickListener(v -> {
            String curName = nameInput.getText().toString().trim();
            pendingApkName = curName.isEmpty() ? target.name : curName;
            pendingApkDevTools = devToolsBox.isChecked();
            pendingApkAccentHex = selectedAccent[0];
            dialog.dismiss();
            launchApkIconPicker();
        });
        resetIconBtn.setOnClickListener(v -> {
            if (pendingApkIconPath != null) {
                final File stale = new File(pendingApkIconPath);
                executor.submit(stale::delete);
                pendingApkIconPath = null;
            }
            pendingApkIconBitmap = null;
            bindExportIconPreview(iconPreview, resetIconBtn);
        });

        showTrackedDialog(dialog);
    }

    private void launchApkSavePicker(Project target, String appName, boolean showDevTools, String accentHex) {
        try {
            pendingApkName = appName;
            pendingApkDevTools = showDevTools;
            pendingApkAccentHex = accentHex;
            Intent picker = new Intent(Intent.ACTION_CREATE_DOCUMENT);
            picker.addCategory(Intent.CATEGORY_OPENABLE);
            picker.setType("application/vnd.android.package-archive");
            picker.putExtra(Intent.EXTRA_TITLE, ApkExporter.suggestedFilename(appName));
            startActivityForResult(picker, EXPORT_APK);
        } catch (ActivityNotFoundException error) {
            clearPendingApkDraft();
            status.setText("No file picker is available on this phone.");
        }
    }

    private File prepareExportsDir() throws IOException {
        File exportsDir = new File(getCacheDir(), "exports");
        if (!exportsDir.isDirectory() && !exportsDir.mkdirs()) {
            throw new IOException("Could not prepare export folder.");
        }
        File[] stale = exportsDir.listFiles();
        if (stale != null) {
            for (File f : stale) {
                if (f.isFile()) f.delete();
            }
        }
        return exportsDir;
    }

    private void shareStandaloneApk(
            Project target, String appName, boolean showDevTools, String accentHex, File customIconFile) {
        pendingApkIconBitmap = null;
        if (busy || target == null || store == null) {
            if (customIconFile != null && !executor.isShutdown()) {
                executor.submit(customIconFile::delete);
            }
            return;
        }
        setBusy(true, "Building standalone APK");
        executor.submit(() -> {
            try {
                File exportsDir = prepareExportsDir();
                File outFile = new File(exportsDir, ApkExporter.suggestedFilename(appName));
                ApkExporter.ExportSummary summary = ApkExporter.export(
                        this, store, target, appName, showDevTools, accentHex, customIconFile, outFile);
                double mb = summary.sizeBytes / (1024.0 * 1024.0);
                update(() -> {
                    setBusy(false, String.format(Locale.US,
                            "Built standalone APK (%.1f MB \u00b7 %s)", mb, summary.appId));
                    try {
                        Uri uri = FileProvider.getUriForFile(this, getPackageName() + ".fileprovider", outFile);
                        Intent share = new Intent(Intent.ACTION_SEND);
                        share.setType("application/vnd.android.package-archive");
                        share.putExtra(Intent.EXTRA_STREAM, uri);
                        share.putExtra(Intent.EXTRA_SUBJECT, summary.appName + " Android APK");
                        share.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                        startActivity(Intent.createChooser(share, "Share " + summary.appName + " APK"));
                    } catch (ActivityNotFoundException | SecurityException shareErr) {
                        Toast.makeText(this, "No share target available; try Save APK.", Toast.LENGTH_SHORT).show();
                    }
                });
            } catch (Exception error) {
                update(() -> setBusy(false, "Could not build standalone APK: " + error.getMessage()));
            } finally {
                if (customIconFile != null) customIconFile.delete();
            }
        });
    }

    private void writeApkExport(Uri uri) {
        String appName = pendingApkName;
        boolean devTools = pendingApkDevTools;
        String accentHex = pendingApkAccentHex;
        File customIconFile = pendingApkIconPath == null ? null : new File(pendingApkIconPath);
        pendingApkName = null;
        pendingApkDevTools = false;
        pendingApkAccentHex = null;
        pendingApkIconPath = null;
        pendingApkIconBitmap = null;
        Project target = project;
        if (target == null || store == null) {
            if (customIconFile != null && !executor.isShutdown()) {
                executor.submit(customIconFile::delete);
            }
            status.setText("Open a project before exporting a standalone APK.");
            return;
        }
        setBusy(true, "Building standalone APK");
        executor.submit(() -> {
            File tempApk = null;
            try {
                File exportsDir = prepareExportsDir();
                tempApk = File.createTempFile("standalone-", ".apk", exportsDir);
                ApkExporter.ExportSummary summary = ApkExporter.export(
                        this, store, target, appName, devTools, accentHex, customIconFile, tempApk);
                try (java.io.FileInputStream src = new java.io.FileInputStream(tempApk);
                        OutputStream dst = getContentResolver().openOutputStream(uri, "w")) {
                    if (dst == null) {
                        throw new IOException("Could not open the selected location.");
                    }
                    byte[] buf = new byte[65536];
                    int n;
                    while ((n = src.read(buf)) != -1) {
                        dst.write(buf, 0, n);
                    }
                }
                double mb = summary.sizeBytes / (1024.0 * 1024.0);
                update(() -> {
                    setBusy(false, String.format(Locale.US,
                            "Standalone APK saved (%.1f MB \u00b7 %s)", mb, summary.appId));
                    Toast.makeText(this, "Exported standalone APK", Toast.LENGTH_SHORT).show();
                });
            } catch (Exception error) {
                update(() -> setBusy(false, "Could not export standalone APK: " + error.getMessage()));
            } finally {
                if (tempApk != null) tempApk.delete();
                if (customIconFile != null) customIconFile.delete();
            }
        });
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

    @SuppressWarnings("deprecation")
    @Override
    public void onBackPressed() {
        handleBackNavigation(true);
    }

    @SuppressWarnings("deprecation")
    private void handleBackNavigation(boolean fromLegacyBack) {
        if (session.evaluationController.isRunning()) {
            session.evaluationController.cancelActive(this);
            return;
        }
        if (busy) {
            Toast.makeText(this, "Wait for the current task to finish.", Toast.LENGTH_SHORT).show();
            return;
        }
        if (screen == RUN_DETAIL) {
            LibraryScreens.showHistory(this, runStore, historyOffset, "");
        } else if (screen != HOME) {
            render();
        } else if (session.state == TestState.RESULT || session.state == TestState.FAILED) {
            editTest(false);
        } else if (fromLegacyBack) {
            super.onBackPressed();
        } else {
            finish();
        }
    }

    void update(Runnable action) {
        runOnUiThread(() -> {
            if (!isFinishing() && !isDestroyed()) {
                action.run();
            }
        });
    }

    void setBusy(boolean running, String message) {
        busy = running;
        if (form != null) form.setEnabled(!running);
        if (busySpinner != null) busySpinner.setVisibility(running ? View.VISIBLE : View.GONE);
        for (Button action : actions) {
            action.setEnabled(!running);
            action.setAlpha(running ? 0.45f : 1.0f);
        }
        status.setText(message);
    }

    LinearLayout column() {
        LinearLayout column = new LinearLayout(this);
        column.setOrientation(LinearLayout.VERTICAL);
        return column;
    }

    LinearLayout card(LinearLayout parent) {
        LinearLayout card = column();
        card.setBackground(AppTheme.bordered(this, AppTheme.CARD, AppTheme.BORDER, 1, 16));
        card.setPadding(dp(16), dp(16), dp(16), dp(16));
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(-1, -2);
        params.setMargins(0, dp(12), 0, dp(4));
        parent.addView(card, params);
        return card;
    }

    TextView text(String value, int size, int color, boolean bold) {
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
        button.setMinHeight(dp(48));
        button.setMinimumHeight(dp(48));
        button.setTextColor(AppTheme.activeAccentText);
        button.setBackground(background(AppTheme.activeAccentSoft, 10));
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

    void button(LinearLayout layout, String label, boolean primary, Runnable action) {
        styledButton(layout, label,
                primary ? AppTheme.activeAccentOnPrimary : AppTheme.activeAccentText,
                primary ? AppTheme.activeAccent : AppTheme.activeAccentSoft,
                action);
    }

    void destructiveButton(LinearLayout layout, String label, Runnable action) {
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

    int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }
}
