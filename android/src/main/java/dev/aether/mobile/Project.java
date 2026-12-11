package dev.aether.mobile;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/** Parsed installed project metadata, declared controls, and asset mappings. */
final class Project {
    final File folder;
    final String id;
    final String name;
    final String version;
    final RuntimeAdapter adapter;
    final String manifestText;
    final Map<String, Object> parsedManifest;
    final JSONObject runtime;
    final JSONArray inputs;
    final JSONArray tabularInputs;
    final JSONArray steps;
    final List<Map<String, Object>> parsedSteps;
    final JSONArray outputs;
    final JSONObject imageField;
    final String imageName;
    final String imageLabel;
    final JSONArray formats;
    final String orientation;
    final JSONObject audioField;
    final String audioName;
    final String audioLabel;
    final JSONArray examples;
    final String evalSetAsset;
    private final JSONObject compatibility;
    private String fingerprint;

    @SuppressWarnings("unchecked")
    Project(File folder, String manifestText, JSONObject manifest, Map<String, Object> parsedManifest, RuntimeAdapter adapter)
            throws JSONException {
        this.folder = folder;
        this.manifestText = manifestText;
        this.parsedManifest = parsedManifest;
        JSONObject project = manifest.getJSONObject("project");
        id = project.getString("id");
        name = project.getString("name");
        version = project.getString("version");
        this.adapter = adapter;
        runtime = manifest.getJSONObject("runtime");
        compatibility = manifest.getJSONObject("compatibility");
        inputs = manifest.getJSONArray("inputs");
        steps = manifest.getJSONArray("steps");
        parsedSteps = (List<Map<String, Object>>) parsedManifest.get("steps");
        outputs = manifest.getJSONArray("outputs");
        examples = manifest.getJSONArray("examples");
        JSONObject evalObj = manifest.optJSONObject("eval_set");
        evalSetAsset = evalObj != null ? evalObj.optString("asset", "") : "";

        JSONArray tabular = new JSONArray();
        JSONObject img = null;
        JSONObject aud = null;
        for (int i = 0; i < inputs.length(); i++) {
            JSONObject field = inputs.getJSONObject(i);
            String type = field.getString("type");
            if ("image".equals(type)) {
                img = field;
            } else if ("audio".equals(type)) {
                aud = field;
            } else {
                tabular.put(field);
            }
        }
        tabularInputs = tabular;
        imageField = img;
        imageName = img != null ? img.getString("name") : "";
        imageLabel = img != null ? img.getString("label") : "";
        formats = img != null ? img.getJSONArray("formats") : new JSONArray();
        orientation = img != null ? img.getString("orientation") : "";
        audioField = aud;
        audioName = aud != null ? aud.getString("name") : "";
        audioLabel = aud != null ? aud.getString("label") : "";
    }

    boolean hasImageInput() {
        return imageField != null;
    }

    boolean isImageOnly() {
        return imageField != null && audioField == null && tabularInputs.length() == 0;
    }

    boolean hasAudioInput() {
        return audioField != null;
    }

    boolean isAudioOnly() {
        return audioField != null && imageField == null && tabularInputs.length() == 0;
    }

    boolean hasMediaInput() {
        return imageField != null || audioField != null;
    }

    boolean hasBundledEvalSet() {
        return !evalSetAsset.isEmpty();
    }

    String contentFingerprint() {
        if (fingerprint == null) {
            fingerprint = CanonicalJson.contentFingerprint(parsedManifest);
        }
        return fingerprint;
    }

    String runtimeVersion() throws JSONException {
        return compatibility.getJSONObject("runtime").getString("version");
    }

    File assetFile(String bundlePath) {
        byte[] hash = Pairing.sha256().digest(bundlePath.getBytes(StandardCharsets.UTF_8));
        return new File(folder, "asset-" + Pairing.hex(hash));
    }
}
