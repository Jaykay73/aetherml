package dev.aether.mobile;

import java.util.ArrayList;
import java.util.List;
import java.util.function.LongSupplier;

/** Monotonic run timeline. Step and model-load spans can overlap by design. */
final class RunTiming {
    static final int VERSION = 1;

    static final class Span {
        final String id;
        final String name;
        final String operation;
        final double startMs;
        double endMs;
        String status = "running";
        String error;

        Span(String id, String name, String operation, double startMs) {
            this.id = id;
            this.name = name;
            this.operation = operation;
            this.startMs = startMs;
        }

        void end(double millis, boolean success, String error) {
            endMs = millis;
            status = success ? "success" : "failed";
            this.error = error;
        }
    }

    private final LongSupplier clock;
    private final long collectedAt;
    private long submittedAt;
    final List<Span> steps = new ArrayList<>();
    final List<Span> modelLoads = new ArrayList<>();
    String state = "not_started";
    String modelState = "unknown";
    Double totalMs;
    double attemptMs;
    private Span current;

    RunTiming(LongSupplier clock) {
        this.clock = clock;
        collectedAt = clock.getAsLong();
    }

    void begin(boolean modelLoaded) {
        submittedAt = clock.getAsLong();
        modelState = modelLoaded ? "warm" : "cold";
        state = "running";
    }

    private double pipelineElapsed(long now) {
        return (now - submittedAt) / 1e6;
    }

    double attemptElapsed() {
        return (clock.getAsLong() - collectedAt) / 1e6;
    }

    void startStep(String id, String label, String operation) {
        current = new Span(id, label, operation, pipelineElapsed(clock.getAsLong()));
        steps.add(current);
    }

    void finishStep() {
        current.end(pipelineElapsed(clock.getAsLong()), true, null);
        current = null;
    }

    Span startModelLoad(String label) {
        Span span = new Span("model_load", label, "model_load", pipelineElapsed(clock.getAsLong()));
        modelLoads.add(span);
        return span;
    }

    void finishModelLoad(Span span, boolean loaded) {
        span.end(pipelineElapsed(clock.getAsLong()), loaded, loaded ? null : "Could not load the model asset.");
    }

    String failedStep() {
        return current == null ? null : current.id;
    }

    void finish(String error) {
        long now = clock.getAsLong();
        attemptMs = (now - collectedAt) / 1e6;
        if ("running".equals(state)) {
            totalMs = pipelineElapsed(now);
            state = error == null ? "complete" : "incomplete";
            if (current != null) {
                current.end(totalMs, false, error);
                current = null;
            }
        }
    }
}
