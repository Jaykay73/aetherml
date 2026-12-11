package dev.aether.mobile;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;

/** Pure-Java timing reconciliation turning overlapping run spans into an additive breakdown. */
final class RunTimingBreakdown {
    static final class SpanData {
        final String id;
        final String displayName;
        final double startMs;
        final double endMs;
        final boolean failed;

        SpanData(String id, String displayName, double startMs, double endMs, boolean failed) {
            this.id = id;
            this.displayName = displayName;
            this.startMs = startMs;
            this.endMs = endMs;
            this.failed = failed;
        }
    }

    static final class EventData {
        final String message;
        final double elapsedMs;

        EventData(String message, double elapsedMs) {
            this.message = message;
            this.elapsedMs = elapsedMs;
        }
    }

    static final class StepRow {
        final String label;
        final double pureMs;
        final double rawMs;
        final boolean overlappedLoad;
        final boolean failed;

        StepRow(String label, double pureMs, double rawMs, boolean overlappedLoad, boolean failed) {
            this.label = label;
            this.pureMs = pureMs;
            this.rawMs = rawMs;
            this.overlappedLoad = overlappedLoad;
            this.failed = failed;
        }
    }

    static final class TimelineRow {
        final double offsetMs;
        final double deltaMs;
        final String message;

        TimelineRow(double offsetMs, double deltaMs, String message) {
            this.offsetMs = offsetMs;
            this.deltaMs = deltaMs;
            this.message = message;
        }
    }

    final boolean valid;
    final String modelState;
    final double totalPipelineMs;
    final double attemptElapsedMs;
    final double modelLoadMs;
    final double stepsPureMs;
    final double overheadMs;
    final double validationMs;
    final double endToEndMs;
    final double loadFraction;
    final double inferenceFraction;
    final List<StepRow> steps;
    final List<TimelineRow> timeline;

    private RunTimingBreakdown(
            boolean valid,
            String modelState,
            double totalPipelineMs,
            double attemptElapsedMs,
            double modelLoadMs,
            double stepsPureMs,
            double overheadMs,
            double validationMs,
            double endToEndMs,
            double loadFraction,
            double inferenceFraction,
            List<StepRow> steps,
            List<TimelineRow> timeline) {
        this.valid = valid;
        this.modelState = modelState;
        this.totalPipelineMs = totalPipelineMs;
        this.attemptElapsedMs = attemptElapsedMs;
        this.modelLoadMs = modelLoadMs;
        this.stepsPureMs = stepsPureMs;
        this.overheadMs = overheadMs;
        this.validationMs = validationMs;
        this.endToEndMs = endToEndMs;
        this.loadFraction = loadFraction;
        this.inferenceFraction = inferenceFraction;
        this.steps = Collections.unmodifiableList(steps);
        this.timeline = Collections.unmodifiableList(timeline);
    }

    static RunTimingBreakdown compute(
            boolean hasPipelineTotal,
            double totalPipelineMs,
            double attemptElapsedMs,
            String modelState,
            List<SpanData> stepSpans,
            List<SpanData> loadSpans,
            List<EventData> events) {
        double safeTotal = hasPipelineTotal && Double.isFinite(totalPipelineMs) ? Math.max(0.0, totalPipelineMs) : 0.0;
        double safeAttempt = Double.isFinite(attemptElapsedMs) ? Math.max(safeTotal, attemptElapsedMs) : safeTotal;
        String safeState = modelState == null || modelState.isEmpty() ? "unknown" : modelState;

        double loadSum = 0.0;
        if (loadSpans != null) {
            for (SpanData load : loadSpans) {
                loadSum += Math.max(0.0, load.endMs - load.startMs);
            }
        }

        List<StepRow> stepRows = new ArrayList<>();
        double pureSum = 0.0;
        if (stepSpans != null) {
            for (SpanData step : stepSpans) {
                double rawDuration = Math.max(0.0, step.endMs - step.startMs);
                double overlap = 0.0;
                if (loadSpans != null) {
                    for (SpanData load : loadSpans) {
                        double start = Math.max(step.startMs, load.startMs);
                        double end = Math.min(step.endMs, load.endMs);
                        if (end > start) {
                            overlap += (end - start);
                        }
                    }
                }
                double pure = Math.max(0.0, rawDuration - overlap);
                boolean hadLoadOverlap = overlap > 0.001;
                String label = hadLoadOverlap ? step.displayName + " (inference)" : step.displayName;
                stepRows.add(new StepRow(label, pure, rawDuration, hadLoadOverlap, step.failed));
                pureSum += pure;
            }
        }

        double overhead = hasPipelineTotal ? Math.max(0.0, safeTotal - loadSum - pureSum) : 0.0;
        double validation = hasPipelineTotal ? Math.max(0.0, safeAttempt - safeTotal) : safeAttempt;
        double denom = hasPipelineTotal && safeTotal > 0.0 ? safeTotal : 0.0;
        double loadFrac = denom > 0.0 ? clamp01(loadSum / denom) : 0.0;
        double inferFrac = denom > 0.0 ? clamp01(pureSum / denom) : 0.0;
        if (loadFrac + inferFrac > 1.0) {
            inferFrac = Math.max(0.0, 1.0 - loadFrac);
        }

        List<TimelineRow> timelineRows = new ArrayList<>();
        if (events != null) {
            double prev = 0.0;
            for (int i = 0; i < events.size(); i++) {
                EventData ev = events.get(i);
                double offset = Double.isFinite(ev.elapsedMs) ? Math.max(0.0, ev.elapsedMs) : prev;
                double delta = i == 0 ? offset : Math.max(0.0, offset - prev);
                timelineRows.add(new TimelineRow(offset, delta, ev.message == null ? "" : ev.message));
                prev = offset;
            }
        }

        return new RunTimingBreakdown(
                hasPipelineTotal,
                safeState,
                safeTotal,
                safeAttempt,
                loadSum,
                pureSum,
                overhead,
                validation,
                safeAttempt,
                loadFrac,
                inferFrac,
                stepRows,
                timelineRows);
    }

    private static double clamp01(double value) {
        if (value < 0.0) return 0.0;
        if (value > 1.0) return 1.0;
        return value;
    }

    static String formatMs(double ms) {
        if (ms > 0.0 && ms < 0.05) {
            return "< 0.1 ms";
        }
        return String.format(Locale.ROOT, "%.1f ms", ms);
    }

    static String formatOffsetMs(double ms) {
        long rounded = Math.round(Math.max(0.0, ms));
        return "t+" + rounded + " ms";
    }

    static String formatDeltaMs(double ms) {
        if (ms > 0.0 && ms < 0.5) {
            return "<1 ms";
        }
        return "+" + Math.round(Math.max(0.0, ms)) + " ms";
    }
}
