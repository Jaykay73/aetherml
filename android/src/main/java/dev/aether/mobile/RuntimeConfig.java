package dev.aether.mobile;

import android.content.Context;
import android.content.SharedPreferences;

/** Stores user-selected inference thread count and hardware accelerator preferences. */
final class RuntimeConfig {
    private static final String PREFS = "aether_runtime_config";
    private static final String KEY_THREADS = "threads";
    private static final String KEY_ACCELERATOR = "accelerator";

    final int threads;
    final String accelerator;

    RuntimeConfig(int threads, String accelerator) {
        this.threads = (threads == 0 || threads == 1 || threads == 2 || threads == 4) ? threads : 1;
        this.accelerator = "nnapi".equals(accelerator) ? "nnapi" : "cpu";
    }

    static RuntimeConfig load(Context context) {
        SharedPreferences prefs = context.getApplicationContext().getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        int threads = prefs.getInt(KEY_THREADS, 1);
        String accelerator = prefs.getString(KEY_ACCELERATOR, "cpu");
        return new RuntimeConfig(threads, accelerator);
    }

    void save(Context context) {
        context.getApplicationContext().getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .edit()
                .putInt(KEY_THREADS, threads)
                .putString(KEY_ACCELERATOR, accelerator)
                .apply();
    }

    int resolvedThreads() {
        if (threads > 0) {
            return threads;
        }
        int cores = Runtime.getRuntime().availableProcessors();
        return Math.max(1, Math.min(4, cores > 1 ? cores / 2 : 1));
    }

    String threadLabel() {
        return threads == 0 ? "Auto (" + resolvedThreads() + ")" : String.valueOf(threads);
    }

    String acceleratorLabel() {
        return "nnapi".equals(accelerator) ? "NNAPI" : "CPU";
    }
}
