package dev.aether.mobile;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/** Standalone JVM regression for the publication boundary used by Android imports. */
public final class ProjectActivationTest {
    public static void main(String[] args) throws Exception {
        Path directory = Path.of(args[0]);
        Path active = directory.resolve("active");
        Path staged = directory.resolve("staged");
        Files.writeString(active, "working-project");
        Files.writeString(staged, "incompatible-update");
        try {
            ProjectActivation.activate(() -> { throw new IOException(args[1]); },
                    validated -> Files.writeString(active, "incompatible-update"),
                    () -> staged.toFile().delete());
            throw new AssertionError("The incompatible update should have been rejected.");
        } catch (IOException rejection) {
            if (!args[1].equals(rejection.getMessage())) {
                throw rejection;
            }
        }
        if (!"working-project".equals(Files.readString(active)) || Files.exists(staged)) {
            throw new AssertionError("A rejected import changed the active project or left its staging file.");
        }
        ProjectActivation.activate(() -> "validated-update", validated -> Files.writeString(active, validated),
                () -> { throw new AssertionError("A successful update was discarded."); });
        if (!"validated-update".equals(Files.readString(active))) {
            throw new AssertionError("The validated update should be active.");
        }
    }
}
