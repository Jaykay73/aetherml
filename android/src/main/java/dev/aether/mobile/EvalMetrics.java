package dev.aether.mobile;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeSet;

/** Pure-Java evaluation metrics and accumulators matching aether/eval.py to < 1e-9. */
final class EvalMetrics {
    static final int WORST_LIMIT = 5;

    private EvalMetrics() {}

    static boolean parseBool(String raw) {
        if (raw == null) {
            throw new IllegalArgumentException("Expected boolean text.");
        }
        String normalized = raw.trim().toLowerCase(Locale.ROOT);
        if ("true".equals(normalized) || "1".equals(normalized) || "yes".equals(normalized)) {
            return true;
        }
        if ("false".equals(normalized) || "0".equals(normalized) || "no".equals(normalized)) {
            return false;
        }
        try {
            double num = Double.parseDouble(normalized);
            if (Double.isFinite(num)) {
                if (num == 1.0) return true;
                if (num == 0.0) return false;
            }
        } catch (NumberFormatException ignored) {
            // Fall through to error below.
        }
        throw new IllegalArgumentException("Invalid boolean value '" + raw + "'; expected true/false, 1/0, or yes/no.");
    }

    static int parseIntegralInt(String raw) {
        if (raw == null) {
            throw new IllegalArgumentException("Expected integer text.");
        }
        String trimmed = raw.trim();
        if (trimmed.isEmpty()) {
            throw new IllegalArgumentException("Expected a whole integer, got '" + raw + "'.");
        }
        try {
            return Integer.parseInt(trimmed);
        } catch (NumberFormatException ignored) {
            try {
                double d = Double.parseDouble(trimmed);
                if (Double.isFinite(d) && d == Math.rint(d)
                        && d >= Integer.MIN_VALUE && d <= Integer.MAX_VALUE) {
                    return (int) d;
                }
            } catch (NumberFormatException ignoredDouble) {
                // Fall through to error below.
            }
            throw new IllegalArgumentException("Expected a whole integer, got '" + raw + "'.");
        }
    }

    static List<String> rankTargetCandidates(List<String> candidates) {
        List<String> ranked = new ArrayList<>();
        if (candidates == null || candidates.isEmpty()) {
            return ranked;
        }
        List<String> commonNames = Arrays.asList(
                "price", "target", "label", "y", "actual", "ground_truth", "value", "class", "category", "output"
        );
        for (String col : candidates) {
            if (commonNames.contains(col.toLowerCase(Locale.ROOT))) {
                ranked.add(col);
            }
        }
        String last = candidates.get(candidates.size() - 1);
        if (!ranked.contains(last)) {
            ranked.add(last);
        }
        for (String col : candidates) {
            if (!ranked.contains(col)) {
                ranked.add(col);
            }
        }
        return ranked;
    }

    static final class RegressionMiss {
        final int row;
        final double expected;
        final double predicted;
        final double error;
        final double absError;

        RegressionMiss(int row, double expected, double predicted) {
            this.row = row;
            this.expected = expected;
            this.predicted = predicted;
            this.error = predicted - expected;
            this.absError = Math.abs(this.error);
        }
    }

    static final class RegressionSummary {
        final int count;
        final double mae;
        final double rmse;
        final Double r2;
        final double maxError;
        final double meanBias;
        final List<RegressionMiss> worst;

        RegressionSummary(int count, double mae, double rmse, Double r2, double maxError, double meanBias,
                List<RegressionMiss> worst) {
            this.count = count;
            this.mae = mae;
            this.rmse = rmse;
            this.r2 = r2;
            this.maxError = maxError;
            this.meanBias = meanBias;
            this.worst = Collections.unmodifiableList(worst);
        }
    }

    static final class RegressionAccumulator {
        private final List<RegressionMiss> samples = new ArrayList<>();
        private double absSum = 0.0;
        private double sqSum = 0.0;
        private double biasSum = 0.0;
        private double expSum = 0.0;
        private double maxError = 0.0;

        void add(int row, double expected, double predicted) {
            if (!Double.isFinite(expected) || !Double.isFinite(predicted)) {
                throw new IllegalArgumentException("Regression values must be finite.");
            }
            RegressionMiss item = new RegressionMiss(row, expected, predicted);
            samples.add(item);
            absSum += item.absError;
            sqSum += item.error * item.error;
            biasSum += item.error;
            expSum += expected;
            if (item.absError > maxError) {
                maxError = item.absError;
            }
        }

        RegressionSummary finish() {
            int n = samples.size();
            if (n == 0) {
                throw new IllegalStateException("Cannot compute regression metrics on zero samples.");
            }
            double expMean = expSum / n;
            double ssTot = 0.0;
            for (RegressionMiss item : samples) {
                double diff = item.expected - expMean;
                ssTot += diff * diff;
            }
            Double r2 = ssTot > 0.0 ? (1.0 - (sqSum / ssTot)) : null;

            List<RegressionMiss> sorted = new ArrayList<>(samples);
            sorted.sort((a, b) -> {
                int cmp = Double.compare(b.absError, a.absError);
                return cmp != 0 ? cmp : Integer.compare(a.row, b.row);
            });
            List<RegressionMiss> worst = sorted.subList(0, Math.min(WORST_LIMIT, sorted.size()));
            return new RegressionSummary(
                    n,
                    absSum / n,
                    Math.sqrt(sqSum / n),
                    r2,
                    maxError,
                    biasSum / n,
                    new ArrayList<>(worst)
            );
        }
    }

    static final class ClassStats {
        final int support;
        final double precision;
        final double recall;
        final double f1;

        ClassStats(int support, double precision, double recall, double f1) {
            this.support = support;
            this.precision = precision;
            this.recall = recall;
            this.f1 = f1;
        }
    }

    static final class ClassificationMiss {
        final int row;
        final String expected;
        final String predicted;
        final Double confidence;

        ClassificationMiss(int row, String expected, String predicted, Double confidence) {
            this.row = row;
            this.expected = expected;
            this.predicted = predicted;
            this.confidence = confidence;
        }
    }

    static final class ClassificationSummary {
        final int count;
        final int correct;
        final double accuracy;
        final double macroF1;
        final List<String> classes;
        final Map<String, ClassStats> perClass;
        final int[][] confusion;
        final List<ClassificationMiss> worst;

        ClassificationSummary(int count, int correct, double accuracy, double macroF1,
                List<String> classes, Map<String, ClassStats> perClass, int[][] confusion,
                List<ClassificationMiss> worst) {
            this.count = count;
            this.correct = correct;
            this.accuracy = accuracy;
            this.macroF1 = macroF1;
            this.classes = Collections.unmodifiableList(classes);
            this.perClass = Collections.unmodifiableMap(perClass);
            this.confusion = confusion;
            this.worst = Collections.unmodifiableList(worst);
        }
    }

    static final class ClassificationAccumulator {
        private static final class Sample {
            final int row;
            final String expected;
            final String predicted;
            final Double confidence;

            Sample(int row, String expected, String predicted, Double confidence) {
                this.row = row;
                this.expected = expected;
                this.predicted = predicted;
                this.confidence = confidence;
            }
        }

        private final List<Sample> samples = new ArrayList<>();
        private final TreeSet<String> classSet = new TreeSet<>();

        void add(int row, String expected, String predicted, Double confidence) {
            if (expected == null || predicted == null) {
                throw new IllegalArgumentException("Expected and predicted labels cannot be null.");
            }
            if (confidence != null && !Double.isFinite(confidence)) {
                throw new IllegalArgumentException("Classification confidence must be finite.");
            }
            samples.add(new Sample(row, expected, predicted, confidence));
            classSet.add(expected);
            classSet.add(predicted);
        }

        ClassificationSummary finish() {
            int n = samples.size();
            if (n == 0) {
                throw new IllegalStateException("Cannot compute classification metrics on zero samples.");
            }
            List<String> classes = new ArrayList<>(classSet);
            int c = classes.size();
            Map<String, Integer> idxMap = new LinkedHashMap<>();
            for (int i = 0; i < c; i++) {
                idxMap.put(classes.get(i), i);
            }
            int[] tp = new int[c];
            int[] support = new int[c];
            int[] predTotal = new int[c];
            int[][] matrix = c <= 20 ? new int[c][c] : null;
            int correct = 0;
            List<ClassificationMiss> misses = new ArrayList<>();
            boolean hasConfidence = false;

            for (Sample s : samples) {
                int r = idxMap.get(s.expected);
                int col = idxMap.get(s.predicted);
                support[r]++;
                predTotal[col]++;
                if (matrix != null) {
                    matrix[r][col]++;
                }
                if (r == col) {
                    tp[r]++;
                    correct++;
                } else {
                    if (s.confidence != null) {
                        hasConfidence = true;
                    }
                    misses.add(new ClassificationMiss(s.row, s.expected, s.predicted, s.confidence));
                }
            }

            Map<String, ClassStats> perClass = new LinkedHashMap<>();
            double f1Sum = 0.0;
            for (int i = 0; i < c; i++) {
                double precision = predTotal[i] > 0 ? ((double) tp[i] / predTotal[i]) : 0.0;
                double recall = support[i] > 0 ? ((double) tp[i] / support[i]) : 0.0;
                double f1 = (precision + recall) > 0.0 ? (2.0 * precision * recall / (precision + recall)) : 0.0;
                perClass.put(classes.get(i), new ClassStats(support[i], precision, recall, f1));
                f1Sum += f1;
            }

            if (hasConfidence) {
                misses.sort((a, b) -> {
                    double ca = a.confidence == null ? -1.0 : a.confidence;
                    double cb = b.confidence == null ? -1.0 : b.confidence;
                    int cmp = Double.compare(cb, ca);
                    return cmp != 0 ? cmp : Integer.compare(a.row, b.row);
                });
            } else {
                misses.sort((a, b) -> Integer.compare(a.row, b.row));
            }
            List<ClassificationMiss> worst = misses.subList(0, Math.min(WORST_LIMIT, misses.size()));
            return new ClassificationSummary(
                    n,
                    correct,
                    (double) correct / n,
                    f1Sum / c,
                    classes,
                    perClass,
                    matrix,
                    new ArrayList<>(worst)
            );
        }
    }

    static final class LatencySummary {
        final double minMs;
        final double medianMs;
        final double p95Ms;
        final double maxMs;
        final double meanMs;
        final double totalMs;
        final double throughputRps;

        LatencySummary(double minMs, double medianMs, double p95Ms, double maxMs, double meanMs,
                double totalMs, double throughputRps) {
            this.minMs = minMs;
            this.medianMs = medianMs;
            this.p95Ms = p95Ms;
            this.maxMs = maxMs;
            this.meanMs = meanMs;
            this.totalMs = totalMs;
            this.throughputRps = throughputRps;
        }

        static LatencySummary compute(double[] durationsMs) {
            if (durationsMs == null || durationsMs.length == 0) {
                return new LatencySummary(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            }
            double[] sorted = durationsMs.clone();
            double sum = 0.0;
            for (double v : sorted) {
                if (!Double.isFinite(v) || v < 0.0) {
                    throw new IllegalArgumentException("Latency duration must be finite and nonnegative.");
                }
                sum += v;
            }
            Arrays.sort(sorted);
            double median = percentile(sorted, 0.50);
            double p95 = percentile(sorted, 0.95);
            double throughput = median > 0.0 ? (1000.0 / median) : 0.0;
            return new LatencySummary(sorted[0], median, p95, sorted[sorted.length - 1],
                    sum / sorted.length, sum, throughput);
        }

        private static double percentile(double[] sorted, double p) {
            int n = sorted.length;
            if (n == 1) {
                return sorted[0];
            }
            double pos = p * (n - 1);
            int lo = (int) Math.floor(pos);
            int hi = Math.min(lo + 1, n - 1);
            double frac = pos - lo;
            return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
        }
    }
}
