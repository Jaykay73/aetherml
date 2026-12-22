package dev.aether.mobile;

import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Pure-Java validator mirroring aether/compatibility.py for android-0.8. */
final class CompatibilityChecker {
    static final long BUNDLE_LIMIT = 128L * 1024 * 1024;
    static final int MAX_STEPS = 32;
    static final int MAX_FIELDS = 64;
    static final int MAX_CLASSES = 1024;
    static final int MAX_EXAMPLES = 16;
    static final int MAX_IMAGE_DIM = 4096;
    static final int MAX_IMAGE_PIXELS = 12_000_000;
    static final int MAX_VOCAB = 8192;
    static final int MAX_SEQ_LENGTH = 512;
    static final int MAX_AUDIO_SAMPLES = 480_000;
    static final int MAX_DETECTIONS = 200;
    static final int MAX_MASK_PIXELS = 262_144;
    static final int MAX_MERGES = 16_384;
    static final int MAX_KEYPOINTS = 256;
    static final double MAX_NUMBER = 1e12;
    private static final Pattern REQ_PATTERN = Pattern.compile("^([A-Za-z][A-Za-z0-9-]{0,63})(?:\\s*((?:<=|>=|!=|==|<|>).*))?$");
    private static final Pattern SPEC_PATTERN = Pattern.compile("^(<=|>=|!=|==|<|>)\\s*([0-9]+(?:\\.[0-9]+)*)$");

    private CompatibilityChecker() {}

    @SuppressWarnings("unchecked")
    static String check(String manifestText, String contractText, int deviceApi, List<String> deviceAbis) throws IOException {
        Map<String, Object> manifest;
        Map<String, Object> contract;
        try {
            manifest = StrictJson.parseObject(manifestText);
            contract = StrictJson.parseObject(contractText);
        } catch (IllegalArgumentException error) {
            throw new IOException("bundle.invalid_metadata. " + error.getMessage(), error);
        }
        return checkParsed(manifest, contract, deviceApi, deviceAbis);
    }

    @SuppressWarnings("unchecked")
    static String checkParsed(Map<String, Object> manifest, Map<String, Object> contract, int deviceApi, List<String> deviceAbis)
            throws IOException {
        List<Object> schemas = list(contract, "bundle_schemas");
        Object schemaObj = manifest.get("schema_version");
        if (!(schemaObj instanceof Long) || !schemas.contains(schemaObj)) {
            throw fail("bundle.schema_unsupported", "This app cannot read the bundle schema.");
        }
        Map<String, Object> compat = optMap(manifest, "compatibility");
        if (compat == null
                || !longEquals(compat.get("contract_version"), longVal(contract.get("contract_version")))
                || !str(contract.get("target")).equals(compat.get("target"))) {
            throw fail("contract.unsupported", "The bundle targets an unknown app or compatibility contract.");
        }
        Map<String, Object> declarations = optMap(compat, "declarations");
        if (declarations == null) {
            throw fail("contract.invalid_declarations", "Invalid runtime or capability declarations.");
        }
        for (String key : declarations.keySet()) {
            if (!Set.of("runtime", "runtime_version", "capabilities", "min_android_api", "android_abis").contains(key)) {
                throw fail("contract.invalid_declarations", "Unknown declaration key: " + key);
            }
        }
        if (!(declarations.getOrDefault("capabilities", List.of()) instanceof List)) {
            throw fail("contract.invalid_declarations", "Capabilities declaration must be a list.");
        }

        // Check platform constraints.
        Map<String, Object> platform = map(contract, "platform");
        long minApi = longVal(platform.get("min_api"));
        Object declApi = declarations.get("min_android_api");
        if (declApi != null) {
            if (!(declApi instanceof Long) || (Long) declApi < 1) {
                throw fail("android.invalid_requirement", "Invalid Android API declaration.");
            }
            minApi = Math.max(minApi, (Long) declApi);
        }
        List<Object> installedAbis = list(platform, "abis");
        List<String> reqAbis = new ArrayList<>();
        Object declAbisObj = declarations.get("android_abis");
        if (declAbisObj != null) {
            if (!(declAbisObj instanceof List)) {
                throw fail("android.invalid_requirement", "Invalid Android ABI declaration.");
            }
            for (Object item : (List<Object>) declAbisObj) {
                if (!(item instanceof String) || !((String) item).matches("[a-zA-Z0-9_-]{1,30}")) {
                    throw fail("android.invalid_requirement", "Invalid Android ABI name.");
                }
                reqAbis.add((String) item);
            }
        }
        List<String> supportedAbis = new ArrayList<>();
        for (Object abiObj : installedAbis) {
            String abi = str(abiObj);
            if (reqAbis.isEmpty() || reqAbis.contains(abi)) {
                supportedAbis.add(abi);
            }
        }
        boolean abiMatch = false;
        for (String abi : supportedAbis) {
            if (deviceAbis.contains(abi)) {
                abiMatch = true;
                break;
            }
        }
        if (!abiMatch) {
            throw fail("android.abi_conflict", "The required ABI is unavailable on this device.");
        }
        if (deviceApi < minApi) {
            throw fail("android.api_conflict", "This phone is below the required Android API level.");
        }

        // Check no python dependencies or python steps.
        Object reqs = manifest.get("requirements");
        if (!(reqs instanceof List) || !((List<Object>) reqs).isEmpty()) {
            throw fail("dependency.adapter_unsupported", "Android 0.8 does not run Python packages on the phone.");
        }
        List<Object> steps = list(manifest, "steps");
        if (steps == null || steps.isEmpty() || steps.size() > MAX_STEPS) {
            throw fail("bundle.invalid_metadata", "Invalid pipeline steps.");
        }
        for (Object stepObj : steps) {
            if (!(stepObj instanceof Map)) {
                throw fail("bundle.invalid_metadata", "Each step must be an object.");
            }
            if ("python".equals(((Map<String, Object>) stepObj).get("kind"))) {
                throw fail("python.desktop_only", "Android 0.8 does not execute custom Python functions on the phone.");
            }
        }

        // Select runtime.
        Map<String, Object> runtimes = map(contract, "runtimes");
        String selectedRuntimeId = selectRuntime(manifest, declarations, runtimes);
        Map<String, Object> adapter = map(runtimes, selectedRuntimeId);
        String execution = str(adapter.get("execution"));
        if (!execution.equals(manifest.get("execution"))) {
            throw fail("runtime.execution_conflict", "This runtime cannot execute the declared pipeline mode.");
        }
        String rtVersionReq = declarations.get("runtime_version") instanceof String
                ? (String) declarations.get("runtime_version") : "";
        checkVersion("runtime", selectedRuntimeId, rtVersionReq, str(adapter.get("version")));

        // Validate controls.
        List<Object> allowedInputs = list(adapter, "inputs");
        List<Object> allowedOutputs = list(adapter, "outputs");
        List<Object> inputs = list(manifest, "inputs");
        List<Object> outputs = list(manifest, "outputs");
        if (inputs == null || inputs.isEmpty() || inputs.size() > MAX_FIELDS
                || outputs == null || outputs.isEmpty() || outputs.size() > MAX_FIELDS) {
            throw fail("bundle.invalid_metadata", "Declare 1 to 64 inputs and outputs.");
        }
        Map<String, String> inputKinds = new HashMap<>();
        Map<String, Map<String, Object>> inputFields = new HashMap<>();
        for (Object item : inputs) {
            Map<String, Object> field = asMap(item);
            String name = str(field.get("name"));
            String kind = str(field.get("type"));
            if (!isKey(name) || inputKinds.containsKey(name) || !isText(field.get("label"), 80)) {
                throw fail("bundle.invalid_metadata", "Invalid input declaration.");
            }
            if (!allowedInputs.contains(kind)) {
                throw fail("inputs.unsupported", "The runtime cannot render input type: " + kind);
            }
            validateInputField(field, kind);
            inputKinds.put(name, kind);
            inputFields.put(name, field);
        }
        Map<String, String> outputViews = new HashMap<>();
        for (Object item : outputs) {
            Map<String, Object> field = asMap(item);
            String name = str(field.get("name"));
            String view = str(field.get("view"));
            if (!isKey(name) || outputViews.containsKey(name) || !isText(field.get("label"), 80)) {
                throw fail("bundle.invalid_metadata", "Invalid output declaration.");
            }
            if (!allowedOutputs.contains(view)) {
                throw fail("outputs.unsupported", "The runtime cannot render output view: " + view);
            }
            outputViews.put(name, view);
        }

        // Validate project identity & files.
        Map<String, Object> project = optMap(manifest, "project");
        if (project == null || !isText(project.get("name"), 80) || !isText(project.get("version"), 40)
                || !(project.get("id") instanceof String)
                || !((String) project.get("id")).matches("[a-z0-9]+(?:[-_][a-z0-9]+)*")
                || ((String) project.get("id")).length() > 80) {
            throw fail("bundle.invalid_metadata", "Invalid project identity.");
        }
        List<Object> files = list(manifest, "files");
        if (files == null || files.isEmpty()) {
            throw fail("adapter.validation_failed", "Native bundles must include a model file.");
        }
        Set<String> filePaths = new HashSet<>();
        for (Object fObj : files) {
            Map<String, Object> rec = asMap(fObj);
            String path = str(rec.get("path"));
            if (!isSafeAssetPath(path) || !filePaths.add(path)) {
                throw fail("bundle.invalid_metadata", "Invalid bundle file path: " + path);
            }
        }

        // Validate steps, model specs, shape consistency, and capabilities.
        Map<String, Object> operations = map(adapter, "operations");
        Map<String, Object> modelFormats = map(contract, "model_formats");
        Map<String, Object> capabilitiesContract = map(contract, "capabilities");
        Map<String, String> neededCapabilities = new HashMap<>();
        Set<String> knownValues = new HashSet<>(inputKinds.keySet());
        Set<String> stepNames = new HashSet<>();
        Map<String, int[]> tensorShapes = new HashMap<>();
        Map<String, String> tensorDtypes = new HashMap<>();
        int modelCount = 0;
        List<Map<String, Object>> expectedModels = new ArrayList<>();

        for (int i = 0; i < steps.size(); i++) {
            Map<String, Object> step = asMap(steps.get(i));
            String kind = str(step.get("kind"));
            String name = str(step.get("name"));
            if (!isKey(name) || !stepNames.add(name)) {
                throw fail("adapter.validation_failed", "Duplicate or invalid step name: " + name);
            }
            Map<String, Object> bindings = asMap(step.get("inputs"));
            List<Object> produced = list(step, "outputs");
            if (bindings == null || produced == null || produced.isEmpty()) {
                throw fail("adapter.validation_failed", "Invalid step bindings.");
            }
            for (Map.Entry<String, Object> entry : bindings.entrySet()) {
                if (!isKey(entry.getKey())) {
                    throw fail("adapter.validation_failed", "Invalid binding argument.");
                }
                Map<String, Object> ref = asMap(entry.getValue());
                if (ref == null || !ref.keySet().equals(Set.of("value")) || !knownValues.contains(ref.get("value"))) {
                    throw fail("adapter.validation_failed", "Step references unknown value.");
                }
            }
            Set<String> stepOutSeen = new HashSet<>();
            for (Object outObj : produced) {
                String outName = str(outObj);
                if (!isKey(outName) || knownValues.contains(outName) || !stepOutSeen.add(outName)) {
                    throw fail("adapter.validation_failed", "Invalid or duplicate step output: " + outName);
                }
            }

            Map<String, Object> support = optMap(operations, kind);
            if (support == null) {
                throw fail("operation.unsupported", "Step operation '" + kind + "' is unavailable in runtime " + selectedRuntimeId);
            }
            String cap = str(support.get("capability"));
            neededCapabilities.putIfAbsent(cap, "");

            if ("image_preprocess".equals(kind)) {
                validateImagePreprocess(step, bindings, produced, inputKinds, tensorShapes, tensorDtypes);
            } else if ("audio_preprocess".equals(kind)) {
                validateAudioPreprocess(step, bindings, produced, inputKinds, tensorShapes, tensorDtypes);
            } else if ("tabular_features".equals(kind)) {
                validateTabularFeatures(step, bindings, produced, tensorShapes, tensorDtypes);
            } else if ("text_tokenize".equals(kind)) {
                validateTextTokenize(step, bindings, produced, inputKinds, tensorShapes, tensorDtypes);
            } else if ("affine_values".equals(kind)) {
                validateAffineValues(step, bindings, produced);
            } else if ("math_transform".equals(kind)) {
                validateMathTransform(step, bindings, produced);
            } else if ("combine_values".equals(kind)) {
                validateCombineValues(step, bindings, produced);
            } else if ("ordinal_encode".equals(kind)) {
                validateOrdinalEncode(step, bindings, produced);
            } else if ("quantize".equals(kind)) {
                validateQuantize(step, bindings, produced, tensorShapes, tensorDtypes);
            } else if ("dequantize".equals(kind)) {
                validateDequantize(step, bindings, produced, tensorShapes, tensorDtypes);
            } else if ("one_hot_encode".equals(kind)) {
                validateOneHotEncode(step, bindings, produced);
            } else if ("classify".equals(kind)) {
                validateClassify(step, bindings, produced);
            } else if ("detect_boxes".equals(kind)) {
                validateDetectBoxes(step, bindings, produced);
            } else if ("segment_mask".equals(kind)) {
                validateSegmentMask(step, bindings, produced);
            } else if ("detect_keypoints".equals(kind)) {
                validateDetectKeypoints(step, bindings, produced);
            } else if ("token_classify".equals(kind)) {
                validateTokenClassify(step, bindings, produced, inputKinds);
            } else if ("ctc_decode".equals(kind)) {
                validateCtcDecode(step, bindings, produced);
            } else if ("extract_scalar".equals(kind)) {
                if (!bindings.keySet().equals(Set.of("value")) || produced.size() != 1
                        || !(step.get("index") instanceof Long) || (Long) step.get("index") < 0) {
                    throw fail("adapter.validation_failed", "Invalid extract_scalar configuration.");
                }
            } else if ("litert".equals(kind) || "onnx".equals(kind)) {
                modelCount++;
                String modelPath = str(step.get("model"));
                if (!filePaths.contains(modelPath)
                        || ("litert".equals(kind) && !modelPath.toLowerCase().endsWith(".tflite"))
                        || ("onnx".equals(kind) && !modelPath.toLowerCase().endsWith(".onnx"))) {
                    throw fail("adapter.validation_failed", "Missing or invalid model asset path.");
                }
                String fmt = str(support.get("format"));
                String family = str(support.get("family"));
                Map<String, Object> fmtEntry = optMap(modelFormats, fmt);
                if (fmtEntry == null || "unavailable".equals(fmtEntry.get("availability"))
                        || !list(fmtEntry, "families").contains(family)) {
                    throw fail("model.unsupported", "Model format unavailable: " + fmt);
                }
                List<Object> allowedDtypes = list(fmtEntry, "dtypes");
                List<Object> inSpecs = list(step, "input_specs");
                List<Object> outSpecs = list(step, "output_specs");
                validateTensorSpecs(inSpecs, allowedDtypes);
                validateTensorSpecs(outSpecs, allowedDtypes);
                if (inSpecs.size() != bindings.size() || outSpecs.size() != produced.size()) {
                    throw fail("adapter.validation_failed", "Model bindings differ from tensor specs.");
                }
                for (int s = 0; s < inSpecs.size(); s++) {
                    Map<String, Object> spec = asMap(inSpecs.get(s));
                    Map<String, Object> ref = asMap(bindings.get("in_" + s));
                    if (ref == null) {
                        throw fail("adapter.validation_failed", "Missing model input slot in_" + s);
                    }
                    String varName = str(ref.get("value"));
                    if (tensorDtypes.containsKey(varName)) {
                        if (!tensorDtypes.get(varName).equals(spec.get("dtype"))
                                || !shapesCompatible(tensorShapes.get(varName), list(spec, "shape"))) {
                            throw fail("model.shape_mismatch", "Upstream tensor does not match model input " + spec.get("name"));
                        }
                    }
                }
                for (int s = 0; s < outSpecs.size(); s++) {
                    Map<String, Object> spec = asMap(outSpecs.get(s));
                    String outVar = str(produced.get(s));
                    List<Object> specShape = list(spec, "shape");
                    int[] recordedShape = new int[specShape.size()];
                    for (int d = 0; d < specShape.size(); d++) {
                        Object dim = specShape.get(d);
                        recordedShape[d] = dim instanceof Long ? ((Long) dim).intValue() : -1;
                    }
                    tensorShapes.put(outVar, recordedShape);
                    tensorDtypes.put(outVar, str(spec.get("dtype")));
                }
                Map<String, Object> modelPlan = new HashMap<>();
                modelPlan.put("step", (long) (i + 1));
                modelPlan.put("format", fmt);
                modelPlan.put("version", str(fmtEntry.get("version")));
                modelPlan.put("family", family);
                expectedModels.add(modelPlan);
            }
            for (Object outObj : produced) {
                knownValues.add((String) outObj);
            }
        }
        if (modelCount < 1 || !knownValues.containsAll(outputViews.keySet())) {
            throw fail("adapter.validation_failed", "Pipeline must include at least one model and produce all declared outputs.");
        }

        // Validate capabilities against contract & compatibility plan.
        Set<String> adapterCaps = new HashSet<>();
        for (Object opObj : operations.values()) {
            adapterCaps.add(str(asMap(opObj).get("capability")));
        }
        for (Object declCapObj : (List<Object>) declarations.getOrDefault("capabilities", List.of())) {
            String decl = str(declCapObj);
            Matcher m = REQ_PATTERN.matcher(decl.trim());
            if (!m.matches()) {
                throw fail("capability.invalid", "Invalid capability requirement: " + decl);
            }
            String capName = m.group(1).toLowerCase(Locale.ROOT);
            String capSpec = m.group(2) == null ? "" : m.group(2).trim();
            String existing = neededCapabilities.get(capName);
            neededCapabilities.put(capName, (existing == null || existing.isEmpty()) ? capSpec : existing + "," + capSpec);
        }
        for (Map.Entry<String, String> entry : neededCapabilities.entrySet()) {
            String capName = entry.getKey();
            Map<String, Object> capInfo = optMap(capabilitiesContract, capName);
            if (capInfo == null || "unavailable".equals(capInfo.get("availability"))) {
                throw fail("capability.missing", "The app does not have required capability: " + capName);
            }
            if (!adapterCaps.contains(capName)) {
                throw fail("capability.adapter_unsupported", "Adapter does not provide capability: " + capName);
            }
            checkVersion("capability", capName, entry.getValue(), str(capInfo.get("version")));
        }

        // Validate examples schema.
        List<Object> examples = list(manifest, "examples");
        if (examples != null) {
            if (examples.size() > MAX_EXAMPLES) {
                throw fail("adapter.validation_failed", "Too many reference examples.");
            }
            Set<String> exNames = new HashSet<>();
            for (Object exObj : examples) {
                Map<String, Object> ex = asMap(exObj);
                String exName = str(ex.get("name"));
                if (!isText(exName, 80) || !exNames.add(exName)) {
                    throw fail("adapter.validation_failed", "Invalid or duplicate example name.");
                }
                Map<String, Object> exIn = asMap(ex.get("inputs"));
                if (exIn == null || !exIn.keySet().equals(inputKinds.keySet())) {
                    throw fail("adapter.validation_failed", "Example inputs do not match pipeline inputs.");
                }
                for (Map.Entry<String, String> inEntry : inputKinds.entrySet()) {
                    Object val = exIn.get(inEntry.getKey());
                    if ("image".equals(inEntry.getValue()) || "audio".equals(inEntry.getValue())) {
                        Map<String, Object> asset = asMap(val);
                        if (asset == null || !asset.keySet().equals(Set.of("asset")) || !filePaths.contains(asset.get("asset"))) {
                            throw fail("adapter.validation_failed", "Example " + inEntry.getValue() + " asset missing.");
                        }
                    }
                }
            }
        }

        // Validate optional bundled eval_set CSV schema.
        Object evalObj = manifest.get("eval_set");
        if (evalObj != null) {
            Map<String, Object> evalSet = optMap(manifest, "eval_set");
            if (evalSet == null
                    || !evalSet.keySet().equals(Set.of("format", "asset"))
                    || !"csv".equals(evalSet.get("format"))
                    || !(evalSet.get("asset") instanceof String)
                    || !((String) evalSet.get("asset")).toLowerCase(java.util.Locale.ROOT).endsWith(".csv")
                    || !filePaths.contains(evalSet.get("asset"))
                    || inputKinds.containsValue("image")
                    || inputKinds.containsValue("audio")) {
                throw fail("adapter.validation_failed", "Invalid eval_set declaration.");
            }
        }

        // Verify compatibility plan matches computed requirements.
        Map<String, Object> compatRt = optMap(compat, "runtime");
        if (compatRt == null || !selectedRuntimeId.equals(compatRt.get("id"))
                || !str(adapter.get("version")).equals(compatRt.get("version"))) {
            throw fail("contract.requirements_mismatch", "Manifest runtime metadata does not match pipeline.");
        }
        List<Object> compatCaps = list(compat, "capabilities");
        if (compatCaps == null || compatCaps.size() != neededCapabilities.size()) {
            throw fail("contract.requirements_mismatch", "Manifest capability list does not match pipeline.");
        }
        Set<String> recordedCapIds = new HashSet<>();
        for (Object cObj : compatCaps) {
            Map<String, Object> cMap = asMap(cObj);
            recordedCapIds.add(str(cMap.get("id")));
        }
        if (!recordedCapIds.equals(neededCapabilities.keySet())) {
            throw fail("contract.requirements_mismatch", "Manifest capabilities differ from pipeline requirements.");
        }
        List<Object> compatModels = list(compat, "models");
        if (compatModels == null || compatModels.size() != expectedModels.size()) {
            throw fail("contract.requirements_mismatch", "Manifest model list differs from pipeline.");
        }

        return selectedRuntimeId;
    }

    @SuppressWarnings("unchecked")
    private static String selectRuntime(Map<String, Object> manifest, Map<String, Object> declarations, Map<String, Object> runtimes)
            throws IOException {
        Object explicitObj = declarations.get("runtime");
        if (explicitObj != null) {
            if (!(explicitObj instanceof String) || !((String) explicitObj).matches("[a-z][a-z0-9-]{0,63}")) {
                throw fail("runtime.unknown", "Unknown runtime requested.");
            }
            String explicit = (String) explicitObj;
            Map<String, Object> entry = optMap(runtimes, explicit);
            if (entry == null) {
                throw fail("runtime.unknown", "Unknown runtime requested: " + explicit);
            }
            if ("unavailable".equals(entry.get("availability"))) {
                throw fail("runtime.unavailable", str(entry.get("reason")));
            }
            return explicit;
        }
        List<Object> steps = list(manifest, "steps");
        Set<String> modelOps = new HashSet<>();
        for (Object s : steps) {
            String k = str(asMap(s).get("kind"));
            if ("litert".equals(k) || "onnx".equals(k)) {
                modelOps.add(k);
            }
        }
        List<String> candidates = new ArrayList<>();
        for (Map.Entry<String, Object> entry : runtimes.entrySet()) {
            Map<String, Object> adapter = asMap(entry.getValue());
            if ("unavailable".equals(adapter.get("availability"))) {
                continue;
            }
            if (!str(adapter.get("execution")).equals(manifest.get("execution"))) {
                continue;
            }
            Set<String> ops = map(adapter, "operations").keySet();
            for (String op : modelOps) {
                if (ops.contains(op)) {
                    candidates.add(entry.getKey());
                    break;
                }
            }
        }
        if (candidates.size() != 1) {
            throw fail(candidates.isEmpty() ? "runtime.no_match" : "runtime.ambiguous",
                    candidates.isEmpty() ? "No installed runtime matches the model." : "Ambiguous runtime selection.");
        }
        return candidates.get(0);
    }

    private static void validateInputField(Map<String, Object> field, String kind) throws IOException {
        if (!(field.get("required") instanceof Boolean)) {
            throw fail("bundle.invalid_metadata", "Input required flag must be boolean.");
        }
        if (Boolean.FALSE.equals(field.get("required")) && (!field.containsKey("default") || field.get("default") == null)) {
            throw fail("adapter.validation_failed", "Optional input '" + str(field.get("name")) + "' must declare a default value.");
        }
        if ("image".equals(kind)) {
            List<Object> formats = list(field, "formats");
            if (!Boolean.TRUE.equals(field.get("required")) || formats == null || formats.isEmpty() || formats.size() > 2
                    || (!"preserve".equals(field.get("orientation")) && !"exif".equals(field.get("orientation")))) {
                throw fail("bundle.invalid_metadata", "Invalid image input field.");
            }
            for (Object fmt : formats) {
                if (!"jpeg".equals(fmt) && !"png".equals(fmt)) {
                    throw fail("bundle.invalid_metadata", "Unsupported image format: " + fmt);
                }
            }
        } else if ("audio".equals(kind)) {
            List<Object> formats = list(field, "formats");
            if (!Boolean.TRUE.equals(field.get("required")) || formats == null || formats.size() != 1
                    || !"wav".equals(formats.get(0))) {
                throw fail("bundle.invalid_metadata", "Invalid audio input field.");
            }
        } else if ("choice".equals(kind)) {
            List<Object> choices = list(field, "choices");
            if (choices == null || choices.isEmpty()) {
                throw fail("bundle.invalid_metadata", "Choice input needs options.");
            }
        }
    }

    private static void validateImagePreprocess(Map<String, Object> step, Map<String, Object> bindings, List<Object> produced,
            Map<String, String> inputKinds, Map<String, int[]> shapes, Map<String, String> dtypes) throws IOException {
        if (!bindings.keySet().equals(Set.of("image")) || produced.size() < 1 || produced.size() > 2) {
            throw fail("adapter.validation_failed", "Invalid image_preprocess bindings.");
        }
        String src = str(asMap(bindings.get("image")).get("value"));
        if (!"image".equals(inputKinds.get(src))) {
            throw fail("adapter.validation_failed", "image_preprocess must consume an image input.");
        }
        List<Object> size = list(step, "size");
        if (size == null || size.size() != 2) {
            throw fail("adapter.validation_failed", "Invalid image_preprocess size.");
        }
        int h = (int) longVal(size.get(0));
        int w = (int) longVal(size.get(1));
        if (h < 1 || h > MAX_IMAGE_DIM || w < 1 || w > MAX_IMAGE_DIM || (long) h * w > MAX_IMAGE_PIXELS) {
            throw fail("adapter.validation_failed", "image_preprocess size out of bounds.");
        }
        String color = str(step.get("color"));
        String resize = str(step.get("resize"));
        String fit = step.containsKey("fit") ? str(step.get("fit")) : "stretch";
        String layout = str(step.get("layout"));
        String dtype = str(step.get("dtype"));
        if ((!"rgb".equals(color) && !"bgr".equals(color) && !"grayscale".equals(color))
                || (!"bilinear".equals(resize) && !"nearest".equals(resize))
                || (!"stretch".equals(fit) && !"center_crop".equals(fit) && !"letterbox".equals(fit))
                || (!"NHWC".equals(layout) && !"NCHW".equals(layout))
                || (!"float32".equals(dtype) && !"uint8".equals(dtype) && !"int8".equals(dtype))) {
            throw fail("adapter.validation_failed", "Invalid image_preprocess parameters.");
        }
        if (step.containsKey("pad_value")) {
            double pv = doubleVal(step.get("pad_value"));
            if (!Double.isFinite(pv) || pv < 0.0 || pv > 255.0) {
                throw fail("adapter.validation_failed", "Invalid image_preprocess pad_value.");
            }
        }
        double scale = doubleVal(step.get("scale"));
        if (!Double.isFinite(scale) || scale <= 0) {
            throw fail("adapter.validation_failed", "Invalid image_preprocess scale.");
        }
        int c = "grayscale".equals(color) ? 1 : 3;
        if (step.containsKey("mean") || step.containsKey("std")) {
            List<Object> mean = list(step, "mean");
            List<Object> std = list(step, "std");
            if (mean == null || std == null || mean.size() != c || std.size() != c) {
                throw fail("adapter.validation_failed", "Invalid image_preprocess mean/std.");
            }
            for (int i = 0; i < c; i++) {
                if (!Double.isFinite(doubleVal(mean.get(i))) || !Double.isFinite(doubleVal(std.get(i))) || doubleVal(std.get(i)) <= 0) {
                    throw fail("adapter.validation_failed", "Invalid image_preprocess mean/std values.");
                }
            }
        }
        String out = str(produced.get(0));
        shapes.put(out, "NHWC".equals(layout) ? new int[] {1, h, w, c} : new int[] {1, c, h, w});
        dtypes.put(out, dtype);
        if (produced.size() == 2) {
            String metaOut = str(produced.get(1));
            shapes.put(metaOut, new int[] {8});
            dtypes.put(metaOut, "float32");
        }
    }

    private static void validateTabularFeatures(Map<String, Object> step, Map<String, Object> bindings, List<Object> produced,
            Map<String, int[]> shapes, Map<String, String> dtypes) throws IOException {
        List<Object> order = list(step, "order");
        String dtype = str(step.get("dtype"));
        long rank = longVal(step.get("rank"));
        if (order == null || order.isEmpty() || order.size() > MAX_FIELDS || produced.size() != 1
                || (!"float32".equals(dtype) && !"int32".equals(dtype) && !"int64".equals(dtype))
                || (rank != 1 && rank != 2)) {
            throw fail("adapter.validation_failed", "Invalid tabular_features step.");
        }
        Set<Object> orderSet = new HashSet<>(order);
        if (orderSet.size() != order.size() || !orderSet.equals(bindings.keySet())) {
            throw fail("adapter.validation_failed", "tabular_features order does not match inputs.");
        }
        String out = str(produced.get(0));
        shapes.put(out, rank == 2 ? new int[] {1, order.size()} : new int[] {order.size()});
        dtypes.put(out, dtype);
    }

    private static void validateAffineValues(Map<String, Object> step, Map<String, Object> bindings, List<Object> produced)
            throws IOException {
        Map<String, Object> rules = optMap(step, "rules");
        if (rules == null || !rules.keySet().equals(bindings.keySet()) || !rules.keySet().equals(new HashSet<>(produced))) {
            throw fail("adapter.validation_failed", "Invalid affine_values bindings.");
        }
        for (Object pairObj : rules.values()) {
            if (!(pairObj instanceof List) || ((List<?>) pairObj).size() != 2) {
                throw fail("adapter.validation_failed", "Invalid affine_values rule.");
            }
            List<?> pair = (List<?>) pairObj;
            if (!isBoundedNumber(pair.get(0)) || !isBoundedNumber(pair.get(1))) {
                throw fail("adapter.validation_failed", "affine_values scale/offset out of range.");
            }
        }
    }

    private static void validateMathTransform(Map<String, Object> step, Map<String, Object> bindings, List<Object> produced)
            throws IOException {
        Map<String, Object> rules = optMap(step, "rules");
        if (rules == null || !rules.keySet().equals(bindings.keySet()) || !rules.keySet().equals(new HashSet<>(produced))) {
            throw fail("adapter.validation_failed", "Invalid math_transform bindings.");
        }
        for (Object ruleObj : rules.values()) {
            if (!(ruleObj instanceof List) || ((List<?>) ruleObj).isEmpty()) {
                throw fail("adapter.validation_failed", "Invalid math_transform rule.");
            }
            List<?> rule = (List<?>) ruleObj;
            String op = str(rule.get(0));
            if ("clip".equals(op)) {
                if (rule.size() != 3 || !isBoundedNumber(rule.get(1)) || !isBoundedNumber(rule.get(2))
                        || doubleVal(rule.get(1)) > doubleVal(rule.get(2))) {
                    throw fail("adapter.validation_failed", "Invalid clip bounds.");
                }
            } else if ("pow".equals(op)) {
                if (rule.size() != 2 || !isBoundedNumber(rule.get(1))) {
                    throw fail("adapter.validation_failed", "Invalid pow exponent.");
                }
            } else if (!Set.of("log", "log1p", "exp", "expm1", "sqrt", "abs", "sigmoid", "tanh").contains(op) || rule.size() != 1) {
                throw fail("adapter.validation_failed", "Unsupported math_transform operation: " + op);
            }
        }
    }

    private static void validateCombineValues(Map<String, Object> step, Map<String, Object> bindings, List<Object> produced)
            throws IOException {
        Map<String, Object> rules = optMap(step, "rules");
        if (rules == null || rules.isEmpty() || !rules.keySet().equals(new HashSet<>(produced))) {
            throw fail("adapter.validation_failed", "Invalid combine_values rules.");
        }
        Set<String> usedArgs = new HashSet<>();
        for (Object ruleObj : rules.values()) {
            if (!(ruleObj instanceof List) || ((List<?>) ruleObj).size() != 3) {
                throw fail("adapter.validation_failed", "Invalid combine_values expression.");
            }
            List<?> rule = (List<?>) ruleObj;
            String lArg = str(rule.get(0));
            String op = str(rule.get(1));
            String rArg = str(rule.get(2));
            if (!bindings.containsKey(lArg) || !bindings.containsKey(rArg)
                    || !Set.of("add", "sub", "mul", "div", "min", "max").contains(op)) {
                throw fail("adapter.validation_failed", "Invalid combine_values operation or binding.");
            }
            usedArgs.add(lArg);
            usedArgs.add(rArg);
        }
        if (!usedArgs.equals(bindings.keySet())) {
            throw fail("adapter.validation_failed", "Invalid combine_values bindings.");
        }
    }

    private static void validateOrdinalEncode(Map<String, Object> step, Map<String, Object> bindings, List<Object> produced)
            throws IOException {
        List<Object> cats = list(step, "categories");
        Object startObj = step.getOrDefault("start", 0L);
        if (!bindings.keySet().equals(Set.of("value")) || produced.size() != 1
                || cats == null || cats.isEmpty() || new HashSet<>(cats).size() != cats.size()
                || !(startObj instanceof Long) || (Long) startObj < Integer.MIN_VALUE || (Long) startObj > Integer.MAX_VALUE) {
            throw fail("adapter.validation_failed", "Invalid ordinal_encode configuration.");
        }
        if (step.containsKey("unknown_index")) {
            Object u = step.get("unknown_index");
            if (!(u instanceof Long) || (Long) u < Integer.MIN_VALUE || (Long) u > Integer.MAX_VALUE) {
                throw fail("adapter.validation_failed", "Invalid ordinal_encode unknown_index.");
            }
        }
    }

    private static void validateQuantize(Map<String, Object> step, Map<String, Object> bindings, List<Object> produced,
            Map<String, int[]> shapes, Map<String, String> dtypes) throws IOException {
        String dtype = str(step.get("dtype"));
        if (!bindings.keySet().equals(Set.of("value")) || produced.size() != 1
                || (!"int8".equals(dtype) && !"uint8".equals(dtype))
                || !isBoundedNumber(step.get("scale")) || doubleVal(step.get("scale")) <= 0.0
                || !(step.get("zero_point") instanceof Long)) {
            throw fail("adapter.validation_failed", "Invalid quantize configuration.");
        }
        long zp = (Long) step.get("zero_point");
        long minQ = "int8".equals(dtype) ? -128 : 0;
        long maxQ = "int8".equals(dtype) ? 127 : 255;
        if (zp < minQ || zp > maxQ) {
            throw fail("adapter.validation_failed", "Quantize zero_point out of range.");
        }
        String srcVar = str(asMap(bindings.get("value")).get("value"));
        String outVar = str(produced.get(0));
        if (shapes.containsKey(srcVar)) {
            shapes.put(outVar, shapes.get(srcVar).clone());
        }
        dtypes.put(outVar, dtype);
    }

    private static void validateDequantize(Map<String, Object> step, Map<String, Object> bindings, List<Object> produced,
            Map<String, int[]> shapes, Map<String, String> dtypes) throws IOException {
        if (!bindings.keySet().equals(Set.of("value")) || produced.size() != 1
                || !isBoundedNumber(step.get("scale")) || doubleVal(step.get("scale")) <= 0.0
                || !(step.get("zero_point") instanceof Long)) {
            throw fail("adapter.validation_failed", "Invalid dequantize configuration.");
        }
        long zp = (Long) step.get("zero_point");
        if (zp < -256 || zp > 256) {
            throw fail("adapter.validation_failed", "Dequantize zero_point out of range.");
        }
        String srcVar = str(asMap(bindings.get("value")).get("value"));
        String outVar = str(produced.get(0));
        if (shapes.containsKey(srcVar)) {
            shapes.put(outVar, shapes.get(srcVar).clone());
        }
        dtypes.put(outVar, "float32");
    }

    private static void validateOneHotEncode(Map<String, Object> step, Map<String, Object> bindings, List<Object> produced)
            throws IOException {
        List<Object> choices = list(step, "choices");
        if (!bindings.keySet().equals(Set.of("value")) || choices == null || choices.size() < 2
                || new HashSet<>(choices).size() != choices.size()
                || (produced.size() != choices.size() && produced.size() != choices.size() - 1)) {
            throw fail("adapter.validation_failed", "Invalid one_hot_encode configuration.");
        }
    }

    private static void validateClassify(Map<String, Object> step, Map<String, Object> bindings, List<Object> produced)
            throws IOException {
        List<Object> labels = list(step, "labels");
        if (!bindings.keySet().equals(Set.of("value")) || produced.size() < 1 || produced.size() > 2
                || labels == null || labels.isEmpty() || labels.size() > MAX_CLASSES
                || !(step.get("softmax") instanceof Boolean)) {
            throw fail("adapter.validation_failed", "Invalid classify configuration.");
        }
        if (step.containsKey("activation") && !Set.of("none", "softmax", "sigmoid").contains(str(step.get("activation")))) {
            throw fail("adapter.validation_failed", "Invalid classify activation.");
        }
        if (step.containsKey("threshold")) {
            double thr = doubleVal(step.get("threshold"));
            if (!Double.isFinite(thr) || thr < 0.0 || thr > 1.0) {
                throw fail("adapter.validation_failed", "Invalid classify threshold.");
            }
        }
        if (step.containsKey("multi_label") && !(step.get("multi_label") instanceof Boolean)) {
            throw fail("adapter.validation_failed", "Invalid classify multi_label.");
        }
        if (step.containsKey("top_k")) {
            Object tk = step.get("top_k");
            if (!(tk instanceof Long) || (Long) tk < 1 || (Long) tk > labels.size()) {
                throw fail("adapter.validation_failed", "Invalid classify top_k.");
            }
        }
        Set<String> seen = new HashSet<>();
        for (Object lbl : labels) {
            if (!isText(lbl, 160) || !seen.add((String) lbl)) {
                throw fail("adapter.validation_failed", "Classify labels must be unique non-empty strings.");
            }
        }
    }

    private static void validateDetectBoxes(Map<String, Object> step, Map<String, Object> bindings, List<Object> produced)
            throws IOException {
        List<Object> labels = list(step, "labels");
        String boxFormat = str(step.get("box_format"));
        String scoreMode = str(step.get("score_mode"));
        Object maxDet = step.get("max_detections");
        boolean validInputs = bindings.keySet().equals(Set.of("value"))
                || bindings.keySet().equals(Set.of("value", "image_meta"));
        if (!validInputs || produced.size() != 1
                || labels == null || labels.isEmpty() || labels.size() > MAX_CLASSES
                || (!"xyxy".equals(boxFormat) && !"cxcywh".equals(boxFormat))
                || (!"auto".equals(scoreMode) && !"score_class".equals(scoreMode) && !"class_scores".equals(scoreMode))
                || !isBoundedNumber(step.get("score_threshold")) || doubleVal(step.get("score_threshold")) < 0
                || !isBoundedNumber(step.get("iou_threshold"))
                || doubleVal(step.get("iou_threshold")) <= 0.0 || doubleVal(step.get("iou_threshold")) > 1.0
                || !(maxDet instanceof Long) || (Long) maxDet < 1 || (Long) maxDet > MAX_DETECTIONS
                || (step.containsKey("normalized_input") && !(step.get("normalized_input") instanceof Boolean))) {
            throw fail("adapter.validation_failed", "Invalid detect_boxes configuration.");
        }
        Set<String> seen = new HashSet<>();
        for (Object lbl : labels) {
            if (!isText(lbl, 160) || !seen.add((String) lbl)) {
                throw fail("adapter.validation_failed", "DetectBoxes labels must be unique non-empty strings.");
            }
        }
    }

    private static void validateSegmentMask(Map<String, Object> step, Map<String, Object> bindings, List<Object> produced)
            throws IOException {
        List<Object> labels = list(step, "labels");
        String layout = str(step.get("layout"));
        String activation = str(step.get("activation"));
        if (!bindings.keySet().equals(Set.of("value")) || produced.size() != 1
                || labels == null || labels.size() < 2 || labels.size() > MAX_CLASSES
                || (!"NCHW".equals(layout) && !"NHWC".equals(layout))
                || (!"argmax".equals(activation) && !"sigmoid".equals(activation))
                || ("sigmoid".equals(activation) && labels.size() != 2)
                || !isBoundedNumber(step.get("threshold"))
                || doubleVal(step.get("threshold")) < 0.0 || doubleVal(step.get("threshold")) > 1.0) {
            throw fail("adapter.validation_failed", "Invalid segment_mask configuration.");
        }
        Set<String> seen = new HashSet<>();
        for (Object lbl : labels) {
            if (!isText(lbl, 160) || !seen.add((String) lbl)) {
                throw fail("adapter.validation_failed", "SegmentMask labels must be unique non-empty strings.");
            }
        }
    }

    private static void validateDetectKeypoints(Map<String, Object> step, Map<String, Object> bindings, List<Object> produced)
            throws IOException {
        List<Object> labels = list(step, "labels");
        String fmt = str(step.get("format"));
        if (!bindings.keySet().equals(Set.of("value")) || produced.size() != 1
                || labels == null || labels.isEmpty() || labels.size() > MAX_KEYPOINTS
                || !Set.of("yx_score", "xy_score", "heatmap_nchw", "heatmap_nhwc").contains(fmt)
                || !isBoundedNumber(step.get("score_threshold"))
                || doubleVal(step.get("score_threshold")) < 0.0 || doubleVal(step.get("score_threshold")) > 1.0) {
            throw fail("adapter.validation_failed", "Invalid detect_keypoints configuration.");
        }
        Set<String> seen = new HashSet<>();
        for (Object lbl : labels) {
            if (!isText(lbl, 80) || !seen.add((String) lbl)) {
                throw fail("adapter.validation_failed", "DetectKeypoints labels must be unique non-empty strings.");
            }
        }
        List<Object> skel = list(step, "skeleton");
        if (skel != null) {
            for (Object edgeObj : skel) {
                if (!(edgeObj instanceof List) || ((List<?>) edgeObj).size() != 2) {
                    throw fail("adapter.validation_failed", "Invalid detect_keypoints skeleton edge.");
                }
                List<?> edge = (List<?>) edgeObj;
                if (!(edge.get(0) instanceof Long) || !(edge.get(1) instanceof Long)
                        || (Long) edge.get(0) < 0 || (Long) edge.get(0) >= labels.size()
                        || (Long) edge.get(1) < 0 || (Long) edge.get(1) >= labels.size()) {
                    throw fail("adapter.validation_failed", "Invalid detect_keypoints skeleton index.");
                }
            }
        }
    }

    private static void validateTokenClassify(Map<String, Object> step, Map<String, Object> bindings, List<Object> produced,
            Map<String, String> inputKinds) throws IOException {
        List<Object> labels = list(step, "labels");
        String mode = str(step.get("mode"));
        if (!bindings.keySet().equals(Set.of("value", "text")) || produced.size() != 1
                || !"text".equals(inputKinds.get(str(asMap(bindings.get("text")).get("value"))))
                || labels == null || labels.isEmpty() || labels.size() > MAX_CLASSES
                || !(step.get("softmax") instanceof Boolean)
                || (!"wordpiece".equals(mode) && !"whitespace".equals(mode))
                || !(step.get("lowercase") instanceof Boolean)
                || !(step.get("has_cls") instanceof Boolean)
                || (step.containsKey("ignore_label") && !(step.get("ignore_label") instanceof String))) {
            throw fail("adapter.validation_failed", "Invalid token_classify configuration.");
        }
        Set<String> seen = new HashSet<>();
        for (Object lbl : labels) {
            if (!isText(lbl, 80) || !seen.add((String) lbl)) {
                throw fail("adapter.validation_failed", "TokenClassify labels must be unique non-empty strings.");
            }
        }
    }

    private static void validateCtcDecode(Map<String, Object> step, Map<String, Object> bindings, List<Object> produced)
            throws IOException {
        List<Object> vocab = list(step, "vocab");
        Object blankObj = step.get("blank_id");
        if (!bindings.keySet().equals(Set.of("value")) || produced.size() != 1
                || vocab == null || vocab.size() < 2 || vocab.size() > MAX_VOCAB
                || !(blankObj instanceof Long) || (Long) blankObj < 0 || (Long) blankObj >= vocab.size()
                || !(step.get("time_major") instanceof Boolean)
                || !(step.get("join_token") instanceof String)) {
            throw fail("adapter.validation_failed", "Invalid ctc_decode configuration.");
        }
    }

    private static void validateTextTokenize(Map<String, Object> step, Map<String, Object> bindings, List<Object> produced,
            Map<String, String> inputKinds, Map<String, int[]> shapes, Map<String, String> dtypes) throws IOException {
        if (!bindings.keySet().equals(Set.of("text")) || produced.size() < 1 || produced.size() > 2) {
            throw fail("adapter.validation_failed", "Invalid text_tokenize bindings.");
        }
        String src = str(asMap(bindings.get("text")).get("value"));
        if (!"text".equals(inputKinds.get(src))) {
            throw fail("adapter.validation_failed", "text_tokenize must consume a text input.");
        }
        Map<String, Object> vocab = optMap(step, "vocab");
        String unk = str(step.get("unk_token"));
        String mode = str(step.get("mode"));
        String dtype = str(step.get("dtype"));
        Object maxLenObj = step.get("max_length");
        Object padObj = step.get("pad_id");
        if (vocab == null || vocab.isEmpty() || vocab.size() > MAX_VOCAB || !vocab.containsKey(unk)
                || !(maxLenObj instanceof Long) || (Long) maxLenObj < 1 || (Long) maxLenObj > MAX_SEQ_LENGTH
                || !(step.get("lowercase") instanceof Boolean)
                || (!"wordpiece".equals(mode) && !"whitespace".equals(mode) && !"bpe".equals(mode))
                || (!"int64".equals(dtype) && !"int32".equals(dtype))
                || !(padObj instanceof Long) || (Long) padObj < 0 || (Long) padObj > Integer.MAX_VALUE) {
            throw fail("adapter.validation_failed", "Invalid text_tokenize configuration.");
        }
        if ("bpe".equals(mode)) {
            List<Object> merges = list(step, "merges");
            if (merges == null || merges.isEmpty() || merges.size() > MAX_MERGES) {
                throw fail("adapter.validation_failed", "Invalid text_tokenize BPE merges.");
            }
            for (Object ruleObj : merges) {
                if (!(ruleObj instanceof String)) {
                    throw fail("adapter.validation_failed", "Invalid text_tokenize BPE merge rule.");
                }
                String[] parts = ((String) ruleObj).split(" ", -1);
                if (parts.length != 2 || parts[0].isEmpty() || parts[1].isEmpty()) {
                    throw fail("adapter.validation_failed", "Invalid text_tokenize BPE merge pair.");
                }
            }
        }
        for (Map.Entry<String, Object> e : vocab.entrySet()) {
            if (e.getKey().isEmpty() || e.getKey().length() > 128
                    || !(e.getValue() instanceof Long) || (Long) e.getValue() < 0 || (Long) e.getValue() > Integer.MAX_VALUE) {
                throw fail("adapter.validation_failed", "Invalid text_tokenize vocab entry.");
            }
        }
        if (step.containsKey("cls_id") && (!(step.get("cls_id") instanceof Long) || (Long) step.get("cls_id") < 0)) {
            throw fail("adapter.validation_failed", "Invalid text_tokenize cls_id.");
        }
        if (step.containsKey("sep_id") && (!(step.get("sep_id") instanceof Long) || (Long) step.get("sep_id") < 0)) {
            throw fail("adapter.validation_failed", "Invalid text_tokenize sep_id.");
        }
        int maxLen = ((Long) maxLenObj).intValue();
        for (Object outObj : produced) {
            String outName = str(outObj);
            shapes.put(outName, new int[] {1, maxLen});
            dtypes.put(outName, dtype);
        }
    }

    private static void validateAudioPreprocess(Map<String, Object> step, Map<String, Object> bindings, List<Object> produced,
            Map<String, String> inputKinds, Map<String, int[]> shapes, Map<String, String> dtypes) throws IOException {
        if (!bindings.keySet().equals(Set.of("audio")) || produced.size() != 1) {
            throw fail("adapter.validation_failed", "Invalid audio_preprocess bindings.");
        }
        String src = str(asMap(bindings.get("audio")).get("value"));
        if (!"audio".equals(inputKinds.get(src))) {
            throw fail("adapter.validation_failed", "audio_preprocess must consume an audio input.");
        }
        Object srObj = step.get("sample_rate");
        Object msObj = step.get("max_samples");
        Object flObj = step.get("frame_length");
        Object fsObj = step.get("frame_step");
        String layout = str(step.get("layout"));
        if (!(srObj instanceof Long) || (Long) srObj < 4000 || (Long) srObj > 48000
                || !(flObj instanceof Long) || (Long) flObj < 16 || (Long) flObj > 2048
                || (((Long) flObj & ((Long) flObj - 1)) != 0)
                || !(fsObj instanceof Long) || (Long) fsObj < 1
                || !(msObj instanceof Long) || (Long) msObj < (Long) flObj || (Long) msObj > MAX_AUDIO_SAMPLES
                || (!"NTC".equals(layout) && !"NHWC".equals(layout))) {
            throw fail("adapter.validation_failed", "Invalid audio_preprocess configuration.");
        }
        int sr = ((Long) srObj).intValue();
        int maxSamples = ((Long) msObj).intValue();
        int frameLen = ((Long) flObj).intValue();
        int frameStep = ((Long) fsObj).intValue();
        int bins = frameLen / 2 + 1;
        if (step.containsKey("n_mels") && step.get("n_mels") != null) {
            Object nmObj = step.get("n_mels");
            if (!(nmObj instanceof Long) || (Long) nmObj < 8 || (Long) nmObj > 128) {
                throw fail("adapter.validation_failed", "Invalid audio_preprocess n_mels.");
            }
            bins = ((Long) nmObj).intValue();
        }
        if (step.containsKey("log_offset") && step.get("log_offset") != null) {
            if (!isBoundedNumber(step.get("log_offset")) || doubleVal(step.get("log_offset")) <= 0) {
                throw fail("adapter.validation_failed", "Invalid audio_preprocess log_offset.");
            }
        }
        if (step.containsKey("n_mfcc") && step.get("n_mfcc") != null) {
            Object nmfccObj = step.get("n_mfcc");
            if (!step.containsKey("n_mels") || step.get("n_mels") == null
                    || !step.containsKey("log_offset") || step.get("log_offset") == null
                    || !(nmfccObj instanceof Long) || (Long) nmfccObj < 1
                    || (Long) nmfccObj > ((Long) step.get("n_mels"))) {
                throw fail("adapter.validation_failed", "Invalid audio_preprocess n_mfcc.");
            }
            bins = ((Long) nmfccObj).intValue();
        }
        if (sr <= 0) throw fail("adapter.validation_failed", "Invalid audio sample rate.");
        int frames = 1 + (maxSamples - frameLen) / frameStep;
        String out = str(produced.get(0));
        shapes.put(out, "NHWC".equals(layout) ? new int[] {1, frames, bins, 1} : new int[] {1, frames, bins});
        dtypes.put(out, "float32");
    }

    private static void validateTensorSpecs(List<Object> specs, List<Object> allowedDtypes) throws IOException {
        if (specs == null || specs.isEmpty()) {
            throw fail("adapter.validation_failed", "Missing tensor specs.");
        }
        for (Object specObj : specs) {
            Map<String, Object> spec = asMap(specObj);
            String name = str(spec.get("name"));
            String dtype = str(spec.get("dtype"));
            List<Object> shape = list(spec, "shape");
            if (name.isEmpty() || shape == null) {
                throw fail("adapter.validation_failed", "Invalid tensor spec.");
            }
            if (!allowedDtypes.contains(dtype)) {
                throw fail("model.unsupported_dtype", "Unsupported tensor dtype: " + dtype);
            }
            for (Object dim : shape) {
                if (dim != null && (!(dim instanceof Long) || (Long) dim < 1)) {
                    throw fail("adapter.validation_failed", "Invalid tensor dimension.");
                }
            }
        }
    }

    private static boolean shapesCompatible(int[] actual, List<Object> expected) {
        if (actual.length != expected.size()) {
            return false;
        }
        for (int i = 0; i < actual.length; i++) {
            Object exp = expected.get(i);
            if (exp != null && ((Long) exp).intValue() != actual[i]) {
                return false;
            }
        }
        return true;
    }

    private static void checkVersion(String component, String name, String requirement, String installed) throws IOException {
        if (requirement == null || requirement.trim().isEmpty()) {
            return;
        }
        String[] clauses = requirement.split(",");
        for (String rawClause : clauses) {
            String clause = rawClause.trim();
            if (clause.isEmpty()) continue;
            Matcher m = SPEC_PATTERN.matcher(clause);
            if (!m.matches()) {
                throw fail(component + ".invalid_version", "Invalid version constraint for " + name + ": " + requirement);
            }
            int cmp = compareVersions(installed, m.group(2));
            String op = m.group(1);
            boolean ok = ("==".equals(op) && cmp == 0)
                    || ("!=".equals(op) && cmp != 0)
                    || ("<".equals(op) && cmp < 0)
                    || ("<=".equals(op) && cmp <= 0)
                    || (">".equals(op) && cmp > 0)
                    || (">=".equals(op) && cmp >= 0);
            if (!ok) {
                throw fail(component + ".version_conflict",
                        "Installed " + name + " " + installed + " conflicts with " + requirement);
            }
        }
    }

    private static int compareVersions(String left, String right) {
        String[] a = left.split("\\.");
        String[] b = right.split("\\.");
        int len = Math.max(a.length, b.length);
        for (int i = 0; i < len; i++) {
            int x = i < a.length ? Integer.parseInt(a[i]) : 0;
            int y = i < b.length ? Integer.parseInt(b[i]) : 0;
            if (x != y) {
                return Integer.compare(x, y);
            }
        }
        return 0;
    }

    private static boolean isSafeAssetPath(String path) {
        if (!path.startsWith("assets/")) return false;
        for (int i = 0; i < path.length(); i++) {
            char c = path.charAt(i);
            if (c < 32 || "\\:*?\"<>|".indexOf(c) >= 0) return false;
        }
        for (String part : path.split("/", -1)) {
            if (part.isEmpty() || ".".equals(part) || "..".equals(part) || part.endsWith(" ") || part.endsWith(".")) {
                return false;
            }
        }
        return true;
    }

    private static boolean isKey(Object value) {
        return value instanceof String && ((String) value).matches("[A-Za-z_][A-Za-z0-9_]{0,63}");
    }

    private static boolean isText(Object value, int limit) {
        if (!(value instanceof String)) return false;
        String text = (String) value;
        if (text.trim().isEmpty() || text.length() > limit) return false;
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (c < 32 || Character.isSurrogate(c)) return false;
        }
        return true;
    }

    private static boolean isBoundedNumber(Object value) {
        if (!(value instanceof Number)) return false;
        double d = ((Number) value).doubleValue();
        return Double.isFinite(d) && Math.abs(d) <= MAX_NUMBER;
    }

    private static IOException fail(String code, String message) {
        return new IOException(code + ". " + message);
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> asMap(Object obj) throws IOException {
        if (!(obj instanceof Map)) throw fail("bundle.invalid_metadata", "Expected JSON object.");
        return (Map<String, Object>) obj;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> map(Map<String, Object> parent, String key) throws IOException {
        Object val = parent.get(key);
        if (!(val instanceof Map)) throw fail("bundle.invalid_metadata", "Missing object: " + key);
        return (Map<String, Object>) val;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> optMap(Map<String, Object> parent, String key) {
        Object val = parent.get(key);
        return val instanceof Map ? (Map<String, Object>) val : null;
    }

    @SuppressWarnings("unchecked")
    private static List<Object> list(Map<String, Object> parent, String key) {
        Object val = parent.get(key);
        return val instanceof List ? (List<Object>) val : null;
    }

    private static String str(Object obj) {
        return obj instanceof String ? (String) obj : "";
    }

    private static long longVal(Object obj) throws IOException {
        if (!(obj instanceof Long)) throw fail("bundle.invalid_metadata", "Expected integer.");
        return (Long) obj;
    }

    private static double doubleVal(Object obj) throws IOException {
        if (!(obj instanceof Number)) throw fail("bundle.invalid_metadata", "Expected number.");
        return ((Number) obj).doubleValue();
    }

    private static boolean longEquals(Object obj, long target) {
        return obj instanceof Long && ((Long) obj) == target;
    }
}
