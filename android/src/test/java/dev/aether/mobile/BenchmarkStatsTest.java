package dev.aether.mobile;

public final class BenchmarkStatsTest {
    public static void main(String[] args) {
        double[] samples = new double[] {12.0, 10.0, 11.0, 14.0, 10.5, 13.0, 15.0, 11.5, 10.0, 20.0};
        BenchmarkStats stats = BenchmarkStats.compute(84.5, samples);

        assertEq(10, stats.warmRuns);
        assertClose(84.5, stats.coldMs, 1e-9);
        assertClose(10.0, stats.minMs, 1e-9);
        assertClose(20.0, stats.maxMs, 1e-9);
        // Sorted: [10.0, 10.0, 10.5, 11.0, 11.5, 12.0, 13.0, 14.0, 15.0, 20.0]
        assertClose(11.75, stats.medianMs, 1e-9);
        // p95 at 0.95 * 9 = 8.55 -> 15.0 + 0.55 * (20.0 - 15.0) = 17.75
        assertClose(17.75, stats.p95Ms, 1e-9);
        assertClose(1000.0 / 11.75, stats.throughputRps, 1e-6);

        String line = stats.summaryLine();
        if (!line.contains("Benchmark (10x warm)") || !line.contains("Cold 84.5 ms") || !line.contains("Median 11.8 ms")) {
            throw new AssertionError("Unexpected summaryLine: " + line);
        }

        BenchmarkStats single = BenchmarkStats.compute(5.0, new double[] {2.0});
        assertClose(2.0, single.minMs, 1e-9);
        assertClose(2.0, single.medianMs, 1e-9);
        assertClose(2.0, single.p95Ms, 1e-9);
        assertClose(500.0, single.throughputRps, 1e-9);

        System.out.println("BenchmarkStatsTest passed.");
    }

    private static void assertEq(Object expected, Object actual) {
        if (!java.util.Objects.equals(expected, actual)) {
            throw new AssertionError("Expected <" + expected + "> but got <" + actual + ">");
        }
    }

    private static void assertClose(double expected, double actual, double tol) {
        if (Math.abs(expected - actual) > tol) {
            throw new AssertionError("Expected <" + expected + "> but got <" + actual + ">");
        }
    }
}
