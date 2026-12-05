package dev.aether.mobile;

import android.content.Context;
import java.io.IOException;
import org.json.JSONException;
import org.json.JSONObject;

/** Registers the native runner factories for installed Android 0.8 runtime IDs. */
enum RuntimeAdapter {
    LITERT("litert", LiteRtRunner::new),
    ONNX("onnx", OnnxRunner::new);

    interface RunnerFactory {
        PipelineRunner create(Context context, Project project);
    }

    final String id;
    final RunnerFactory factory;

    RuntimeAdapter(String id, RunnerFactory factory) {
        this.id = id;
        this.factory = factory;
    }

    static RuntimeAdapter fromId(String id) throws IOException {
        for (RuntimeAdapter adapter : values()) {
            if (adapter.id.equals(id)) {
                return adapter;
            }
        }
        throw new IOException("The required runtime is unavailable. Install the matching Aether app release.");
    }

    static RuntimeAdapter fromSavedManifest(JSONObject manifest) throws IOException, JSONException {
        if (manifest.optInt("schema_version") != 2) {
            throw new IOException("This saved project requires Aether 0.8 packaging.");
        }
        JSONObject compat = manifest.optJSONObject("compatibility");
        if (compat == null || compat.optInt("contract_version") != 2) {
            throw new IOException("This saved project uses an older contract. Repackage for android-0.8.");
        }
        return fromId(compat.getJSONObject("runtime").getString("id"));
    }
}
