package dev.aether.mobile;

public final class RunTimingTest {
    private static final class Clock {
        long ms;
        long nanos() { return ms * 1_000_000; }
    }

    public static void main(String[] arguments) {
        Clock clock = new Clock();
        RunTiming cold = new RunTiming(clock::nanos);
        clock.ms = 20;
        cold.begin(false);
        clock.ms = 30;
        cold.startStep("prepare", "Prepare", "affine_values");
        clock.ms = 35;
        cold.finishStep();
        clock.ms = 40;
        cold.startStep("model", "Run tree", "decision_tree_regression");
        clock.ms = 42;
        RunTiming.Span load = cold.startModelLoad("Loading model");
        clock.ms = 54;
        cold.finishModelLoad(load, true);
        clock.ms = 60;
        cold.finishStep();
        clock.ms = 70;
        cold.finish(null);
        assert cold.totalMs == 50.0;
        assert cold.attemptMs == 70.0;
        assert "complete".equals(cold.state) && "cold".equals(cold.modelState);
        assert cold.steps.get(0).startMs == 10 && cold.steps.get(0).endMs == 15;
        assert cold.steps.get(1).startMs == 20 && cold.steps.get(1).endMs == 40;
        assert load.startMs == 22 && load.endMs == 34 && "success".equals(load.status);
        double sum = cold.steps.stream().mapToDouble(step -> step.endMs - step.startMs).sum();
        assert sum == 25 && sum < cold.totalMs;

        RunTiming warm = new RunTiming(clock::nanos);
        warm.begin(true);
        warm.startStep("model", "Run tree", "decision_tree_regression");
        clock.ms = 76;
        warm.finishStep();
        warm.finish(null);
        assert warm.totalMs == 6 && "warm".equals(warm.modelState) && warm.modelLoads.isEmpty();

        RunTiming failed = new RunTiming(clock::nanos);
        failed.begin(false);
        failed.startStep("model", "Run tree", "decision_tree_regression");
        RunTiming.Span failedLoad = failed.startModelLoad("Loading model");
        clock.ms = 80;
        failed.finishModelLoad(failedLoad, false);
        assert "model".equals(failed.failedStep());
        clock.ms = 82;
        failed.finish("Safe failure message");
        assert failed.totalMs == 6 && "incomplete".equals(failed.state);
        assert failed.steps.get(0).endMs == 6 && "failed".equals(failed.steps.get(0).status);
        assert "Safe failure message".equals(failed.steps.get(0).error);
        assert "failed".equals(failedLoad.status);

        RunTiming invalid = new RunTiming(clock::nanos);
        clock.ms = 83;
        invalid.finish("Invalid input");
        assert invalid.totalMs == null && "not_started".equals(invalid.state) && invalid.steps.isEmpty();
    }
}
