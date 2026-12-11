package dev.aether.mobile;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

public final class RunTimingBreakdownTest {
    private static void checkClose(double actual, double expected) {
        if (Math.abs(actual - expected) > 1e-6) {
            throw new AssertionError("Expected " + expected + ", got " + actual);
        }
    }

    public static void main(String[] arguments) {
        // Cold run matching the reported user screenshot scenario:
        // Validation = 4.1 ms, onnx_model span = [0.0 .. 30.5] (overlapped by load [1.0 .. 30.2]),
        // extract_scalar = [30.5 .. 30.52], total = 30.9 ms, attempt = 35.0 ms.
        List<RunTimingBreakdown.SpanData> coldSteps = Arrays.asList(
                new RunTimingBreakdown.SpanData("onnx_model", "onnx_model", 0.0, 30.5, false),
                new RunTimingBreakdown.SpanData("extract_scalar", "extract_scalar", 30.5, 30.52, false)
        );
        List<RunTimingBreakdown.SpanData> coldLoads = Collections.singletonList(
                new RunTimingBreakdown.SpanData("model_load", "Loading model", 1.0, 30.2, false)
        );
        List<RunTimingBreakdown.EventData> coldEvents = Arrays.asList(
                new RunTimingBreakdown.EventData("Validating input fields", 2.0),
                new RunTimingBreakdown.EventData("onnx_model started", 4.1),
                new RunTimingBreakdown.EventData("Loading model", 5.1),
                new RunTimingBreakdown.EventData("Running prediction", 34.3),
                new RunTimingBreakdown.EventData("onnx_model finished", 34.6),
                new RunTimingBreakdown.EventData("Prediction complete", 35.0)
        );

        RunTimingBreakdown cold = RunTimingBreakdown.compute(
                true, 30.9, 35.0, "cold", coldSteps, coldLoads, coldEvents);
        checkClose(cold.modelLoadMs, 29.2);
        assert cold.steps.size() == 2;
        assert "onnx_model (inference)".equals(cold.steps.get(0).label);
        assert cold.steps.get(0).overlappedLoad;
        checkClose(cold.steps.get(0).pureMs, 1.3);
        assert "extract_scalar".equals(cold.steps.get(1).label);
        assert !cold.steps.get(1).overlappedLoad;
        checkClose(cold.steps.get(1).pureMs, 0.02);
        assert "< 0.1 ms".equals(RunTimingBreakdown.formatMs(cold.steps.get(1).pureMs));
        checkClose(cold.overheadMs, 30.9 - 29.2 - 1.3 - 0.02);
        checkClose(cold.validationMs, 4.1);
        checkClose(cold.validationMs + cold.modelLoadMs + cold.stepsPureMs + cold.overheadMs, cold.endToEndMs);
        assert cold.loadFraction > 0.9 && cold.inferenceFraction > 0.04;

        assert cold.timeline.size() == 6;
        assert "t+2 ms".equals(RunTimingBreakdown.formatOffsetMs(cold.timeline.get(0).offsetMs));
        assert "+29 ms".equals(RunTimingBreakdown.formatDeltaMs(cold.timeline.get(3).deltaMs));
        assert "<1 ms".equals(RunTimingBreakdown.formatDeltaMs(cold.timeline.get(4).deltaMs));

        // Warm run: zero model loads, zero overlap.
        List<RunTimingBreakdown.SpanData> warmSteps = Arrays.asList(
                new RunTimingBreakdown.SpanData("onnx_model", "onnx_model", 0.0, 1.4, false),
                new RunTimingBreakdown.SpanData("extract_scalar", "extract_scalar", 1.4, 1.43, false)
        );
        RunTimingBreakdown warm = RunTimingBreakdown.compute(
                true, 1.6, 2.0, "warm", warmSteps, Collections.emptyList(), Collections.emptyList());
        checkClose(warm.modelLoadMs, 0.0);
        assert "onnx_model".equals(warm.steps.get(0).label);
        assert !warm.steps.get(0).overlappedLoad;
        checkClose(warm.steps.get(0).pureMs, 1.4);
        checkClose(warm.validationMs + warm.stepsPureMs + warm.overheadMs, warm.endToEndMs);
        System.out.println("RunTimingBreakdownTest passed.");
    }
}
