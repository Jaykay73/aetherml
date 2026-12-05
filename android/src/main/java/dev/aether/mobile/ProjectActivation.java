package dev.aether.mobile;

import java.util.concurrent.Callable;

/** Publishes a staged project only after every validation step has returned successfully. */
final class ProjectActivation {
    private ProjectActivation() {}

    interface Publisher<T, R> {
        R publish(T validated) throws Exception;
    }

    static <T, R> R activate(Callable<T> validate, Publisher<T, R> publish, Runnable discard) throws Exception {
        boolean committed = false;
        try {
            T validated = validate.call();
            R result = publish.publish(validated);
            committed = true;
            return result;
        } finally {
            if (!committed) {
                discard.run();
            }
        }
    }
}
