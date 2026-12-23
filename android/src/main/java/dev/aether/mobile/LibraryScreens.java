package dev.aether.mobile;

import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.text.TextUtils;
import android.view.Gravity;
import android.view.View;
import android.widget.LinearLayout;
import android.widget.RadioButton;
import android.widget.RadioGroup;
import android.widget.TextView;
import android.widget.Toast;
import java.text.DateFormat;
import java.util.Date;
import java.util.List;
import org.json.JSONObject;

/** Secondary library, history, run-detail, and runtime-tuning screens extracted from MainActivity. */
final class LibraryScreens {
    private LibraryScreens() {}

    static void showRuntimeDialog(MainActivity activity) {
        if (activity.isBusy()) return;
        RuntimeConfig current = RuntimeConfig.load(activity);
        LinearLayout box = activity.column();
        int pad = activity.dp(20);
        box.setPadding(pad, activity.dp(12), pad, activity.dp(4));

        box.addView(activity.text("Threads", 15, AppTheme.INK, true));
        RadioGroup threadGroup = new RadioGroup(activity);
        int[] threadValues = new int[] {1, 2, 4, 0};
        String[] threadLabels = new String[] {"1 thread (reproducible baseline)", "2 threads", "4 threads", "Auto"};
        for (int i = 0; i < threadValues.length; i++) {
            RadioButton rb = new RadioButton(activity);
            rb.setId(View.generateViewId());
            rb.setText(threadLabels[i]);
            rb.setTag(threadValues[i]);
            threadGroup.addView(rb);
            if (current.threads == threadValues[i]) {
                rb.setChecked(true);
            }
        }
        box.addView(threadGroup);

        TextView accTitle = activity.text("Hardware accelerator", 15, AppTheme.INK, true);
        accTitle.setPadding(0, activity.dp(14), 0, 0);
        box.addView(accTitle);
        RadioGroup accGroup = new RadioGroup(activity);
        String[] accValues = new String[] {"cpu", "nnapi"};
        String[] accLabels = new String[] {"CPU only", "NNAPI delegate (with CPU fallback)"};
        for (int i = 0; i < accValues.length; i++) {
            RadioButton rb = new RadioButton(activity);
            rb.setId(View.generateViewId());
            rb.setText(accLabels[i]);
            rb.setTag(accValues[i]);
            accGroup.addView(rb);
            if (current.accelerator.equals(accValues[i])) {
                rb.setChecked(true);
            }
        }
        box.addView(accGroup);

        activity.showTrackedDialog(new AlertDialog.Builder(activity)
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
                    updated.save(activity);
                    activity.applyRuntimeConfig(updated);
                })
                .create());
    }

    static void showProjects(MainActivity activity, ProjectStore store, Project activeProject) {
        LinearLayout page = activity.secondaryPage(MainActivity.PROJECTS, "Projects", activity::renderHome);
        if (store == null) {
            activity.connectControls(page);
            return;
        }
        activity.setBusy(true, "Opening project list");
        activity.executor().submit(() -> {
            try {
                List<ProjectStore.Entry> saved = store.projects();
                activity.update(() -> {
                    activity.setBusy(false, "");
                    if (saved.isEmpty()) {
                        LinearLayout empty = activity.card(page);
                        empty.addView(activity.text(
                                "No projects saved yet. Load the built-in demo or import a project below.",
                                15, AppTheme.MUTED, false));
                    } else {
                        for (ProjectStore.Entry candidate : saved) {
                            String id = candidate.id;
                            boolean active = activeProject != null && activeProject.id.equals(id);
                            LinearLayout item = activity.column();
                            item.setBackground(AppTheme.bordered(activity,
                                    active ? AppTheme.activeAccentSoft : AppTheme.CARD,
                                    active ? AppTheme.activeAccent : AppTheme.BORDER, 1, 14));
                            item.setPadding(activity.dp(16), activity.dp(14), activity.dp(16), activity.dp(14));
                            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
                            lp.setMargins(0, activity.dp(8), 0, 0);

                            LinearLayout row = new LinearLayout(activity);
                            row.setOrientation(LinearLayout.HORIZONTAL);
                            row.setGravity(Gravity.CENTER_VERTICAL);
                            TextView nameView = activity.text(candidate.name, 16,
                                    active ? AppTheme.activeAccentText : AppTheme.INK, true);
                            nameView.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1f));
                            row.addView(nameView);
                            if (active) {
                                row.addView(AppTheme.pill(activity, "ACTIVE",
                                        AppTheme.activeAccent, AppTheme.activeAccentOnPrimary));
                            }
                            item.addView(row);
                            item.setOnClickListener(v -> {
                                if (!activity.isBusy()) {
                                    activity.selectProjectFromLibrary(id);
                                }
                            });
                            page.addView(item, lp);
                        }
                    }
                    if (activeProject != null) {
                        activity.button(page, "Export standalone APK", false,
                                () -> activity.showExportApkDialog(activeProject));
                        activity.destructiveButton(page, "Delete current project",
                                () -> confirmDeleteProject(activity, store, activeProject));
                    }
                    activity.connectControls(page);
                });
            } catch (Exception error) {
                activity.update(() -> {
                    activity.setBusy(false, "The saved projects could not be listed.");
                    activity.connectControls(page);
                });
            }
        });
    }

    private static void confirmDeleteProject(MainActivity activity, ProjectStore store, Project selected) {
        if (activity.isBusy()) return;
        activity.showTrackedDialog(new AlertDialog.Builder(activity).setTitle("Delete " + selected.name + "?")
                .setMessage("This removes the installed project from this phone. You can manage its saved runs in Run history.")
                .setNegativeButton("Cancel", null)
                .setPositiveButton("Delete", (dialog, which) -> activity.deleteProjectFromLibrary(selected.id))
                .create());
    }

    static void showHistory(MainActivity activity, RunStore runStore, int offset, String notice) {
        activity.setHistoryOffset(offset);
        LinearLayout page = activity.secondaryPage(MainActivity.HISTORY, "Run history", activity::renderHome);
        activity.setBusy(true, "Loading run history");
        activity.executor().submit(() -> {
            try {
                List<RunStore.Summary> records = runStore.recent(offset);
                activity.update(() -> {
                    if (offset > 0 && records.isEmpty()) {
                        showHistory(activity, runStore, offset - RunStore.PAGE_SIZE, notice);
                        return;
                    }
                    renderHistoryPage(activity, runStore, page, offset, records);
                    activity.setStatusText(notice);
                });
            } catch (Exception error) {
                activity.update(() -> activity.setBusy(false, "The run history could not be opened."));
            }
        });
    }

    private static void renderHistoryPage(MainActivity activity, RunStore runStore, LinearLayout page,
            int offset, List<RunStore.Summary> records) {
        activity.setBusy(false, "");
        if (records.isEmpty()) {
            page.addView(activity.text("No runs saved on this phone.", 16, AppTheme.MUTED, false));
        }
        if (offset > 0) {
            activity.button(page, "Newer runs", false, () -> showHistory(activity, runStore, offset - RunStore.PAGE_SIZE, ""));
        }
        DateFormat dateFormat = DateFormat.getDateTimeInstance();
        for (int i = 0; i < Math.min(records.size(), RunStore.PAGE_SIZE); i++) {
            RunStore.Summary record = records.get(i);
            LinearLayout entry = activity.card(page);
            TextView captionView = activity.text(record.caption, 16, AppTheme.INK, true);
            entry.addView(captionView);
            TextView dateView = AppTheme.mono(activity, dateFormat.format(new Date(record.started)),
                    12, AppTheme.MUTED, false);
            dateView.setPadding(0, activity.dp(4), 0, 0);
            entry.addView(dateView);
            entry.setOnClickListener(v -> {
                if (!activity.isBusy()) {
                    openRun(activity, runStore, record.id);
                }
            });
        }
        if (records.size() > RunStore.PAGE_SIZE) {
            activity.button(page, "Older runs", false, () -> showHistory(activity, runStore, offset + RunStore.PAGE_SIZE, ""));
        }
    }

    private static void openRun(MainActivity activity, RunStore runStore, String id) {
        activity.setBusy(true, "Opening run");
        activity.executor().submit(() -> {
            try {
                RunStore.Record record = runStore.find(id);
                activity.update(() -> {
                    activity.setBusy(false, "");
                    if (record != null) {
                        showRun(activity, runStore, record);
                    } else {
                        showHistory(activity, runStore, 0, "");
                    }
                });
            } catch (Exception error) {
                activity.update(() -> activity.setBusy(false, "The saved run could not be opened."));
            }
        });
    }

    static void showRun(MainActivity activity, RunStore runStore, RunStore.Record record) {
        boolean consumerMode = activity.isConsumerMode();
        LinearLayout page = activity.secondaryPage(MainActivity.RUN_DETAIL, "Run details",
                () -> showHistory(activity, runStore, activity.historyOffset(), ""));
        LinearLayout metaCard = activity.card(page);
        metaCard.addView(activity.text(record.projectLine(), 19, AppTheme.INK, true));
        TextView dateView = AppTheme.mono(activity, record.date(), 12, AppTheme.MUTED, false);
        dateView.setPadding(0, activity.dp(4), 0, 0);
        metaCard.addView(dateView);

        if (!consumerMode) {
            String deviceLine = record.deviceLine();
            if (!deviceLine.isEmpty()) {
                TextView devView = activity.text(deviceLine, 13, AppTheme.MUTED, false);
                devView.setPadding(0, activity.dp(4), 0, 0);
                metaCard.addView(devView);
            }

            JSONObject identity = record.json.optJSONObject("project");
            String fingerprint = identity == null ? "" : identity.optString("content_sha256");
            if (!fingerprint.isEmpty()) {
                String shortSha = fingerprint.length() > 12
                        ? fingerprint.substring(0, 6) + "\u2026" + fingerprint.substring(fingerprint.length() - 4)
                        : fingerprint;
                TextView shaChip = AppTheme.mono(activity, "Bundle SHA-256  " + shortSha + " \u00b7 Copy",
                        11, AppTheme.MUTED, false);
                shaChip.setSingleLine(true);
                shaChip.setEllipsize(TextUtils.TruncateAt.MIDDLE);
                shaChip.setGravity(Gravity.CENTER_VERTICAL);
                shaChip.setMinHeight(activity.dp(48));
                shaChip.setMinimumHeight(activity.dp(48));
                shaChip.setBackground(AppTheme.bordered(activity, AppTheme.SURFACE, AppTheme.BORDER, 1, 8));
                shaChip.setPadding(activity.dp(10), activity.dp(8), activity.dp(10), activity.dp(8));
                LinearLayout.LayoutParams shaLp = new LinearLayout.LayoutParams(-1, -2);
                shaLp.setMargins(0, activity.dp(8), 0, 0);
                shaChip.setOnClickListener(v -> {
                    ClipboardManager cm = (ClipboardManager) activity.getSystemService(Context.CLIPBOARD_SERVICE);
                    if (cm != null) {
                        cm.setPrimaryClip(ClipData.newPlainText("Bundle SHA-256", fingerprint));
                        Toast.makeText(activity, "Copied Bundle SHA-256", Toast.LENGTH_SHORT).show();
                    }
                });
                metaCard.addView(shaChip, shaLp);
            }
        }

        LinearLayout boxes = activity.column();
        ResultViewBuilder.renderResultAndPerformance(activity, boxes, record, consumerMode);
        page.addView(boxes);

        if (!consumerMode) {
            activity.button(page, "Save result as JSON", true, () -> activity.chooseExportLocation(record));
        }
        activity.destructiveButton(page, "Delete run", () -> confirmDeleteRun(activity, runStore, record));

        LinearLayout timeline = activity.column();
        if (consumerMode && !record.json.has("evaluation")) {
            ResultViewBuilder.renderConsumerTechnicalDrawer(activity, timeline, record);
        } else {
            ResultViewBuilder.renderTimelineBox(activity, timeline, record, true);
        }
        page.addView(timeline);
    }

    private static void confirmDeleteRun(MainActivity activity, RunStore runStore, RunStore.Record record) {
        if (activity.isBusy()) return;
        activity.showTrackedDialog(new AlertDialog.Builder(activity).setTitle("Delete this run?")
                .setMessage("This removes the result and its log from this phone.")
                .setNegativeButton("Cancel", null)
                .setPositiveButton("Delete", (dialog, which) -> activity.deleteRunFromLibrary(record.id()))
                .create());
    }
}
