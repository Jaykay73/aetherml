package dev.aether.mobile;

import java.util.Arrays;
import java.util.Locale;

/** Pure-Java summary statistics calculator for repeated offline on-device benchmarks. */
final class BenchmarkStats {
    final int warmRuns;
    final double coldMs;
    final double minMs;
    final double medianMs;
    final double p95Ms;
    final double maxMs;
    final double meanMs;
    final double throughputRps;

    BenchmarkStats(int warmRuns, double coldMs, double minMs, double medianMs, double p95Ms,
            double maxMs, double meanMs, double throughputRps) {
        this.warmRuns = warmRuns;
        this.coldMs = coldMs;
        this.minMs = minMs;
        this.medianMs = medianMs;
        this.p95Ms = p95Ms;
        this.maxMs = maxMs;
        this.meanMs = meanMs;
        this.throughputRps = throughputRps;
    }

    static BenchmarkStats compute(double coldMs, double[] warmSamples) {
        if (!Double.isFinite(coldMs) || coldMs < 0.0) {
            throw new IllegalArgumentException("Cold latency must be finite and nonnegative.");
        }
        if (warmSamples == null || warmSamples.length == 0) {
            throw new IllegalArgumentException("Supply at least one warm sample.");
        }
        double[] sorted = warmSamples.clone();
        double sum = 0.0;
        for (double v : sorted) {
            if (!Double.isFinite(v) || v < 0.0) {
                throw new IllegalArgumentException("Warm latency sample must be finite and nonnegative.");
            }
            sum += v;
        }
        Arrays.sort(sorted);
        int n = sorted.length;
        double min = sorted[0];
        double max = sorted[n - 1];
        double mean = sum / n;
        double median = percentile(sorted, 0.50);
        double p95 = percentile(sorted, 0.95);
        double throughput = median > 0.0 ? 1000.0 / median : 0.0;
        return new BenchmarkStats(n, coldMs, min, median, p95, max, mean, throughput);
    }

    private static double percentile(double[] sorted, double p) {
        int n = sorted.length;
        if (n == 1) return sorted[0];
        double pos = p * (n - 1);
        int lo = (int) Math.floor(pos);
        int hi = Math.min(lo + 1, n - 1);
        double frac = pos - lo;
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    }

    String summaryLine() {
        return String.format(
                Locale.ROOT,
                "Benchmark (%dx warm)\nCold %.1f ms \u00b7 Median %.1f ms \u00b7 p95 %.1f ms\nMin %.1f ms \u00b7 Max %.1f ms \u00b7 %.1f inf/s",
                warmRuns, coldMs, medianMs, p95Ms, minMs, maxMs, throughputRps
        );
    }
}
