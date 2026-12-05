package dev.aether.mobile;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

/** Desktop JVM tests for StrictJson, CanonicalJson parity, and CompatibilityChecker. */
public final class StrictJsonAndContractTest {
    @SuppressWarnings("unchecked")
    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args[0]);
        String contract = Files.readString(dir.resolve("contract.json"));
        Map<String, Object> cases = StrictJson.parseObject(Files.readString(dir.resolve("manifests.json")));

        // 1. StrictJson rejects duplicate keys, depth > 20, and non-finite numbers.
        assertThrows(() -> StrictJson.parse("{\"a\": 1, \"a\": 2}"), "Duplicate");
        assertThrows(() -> StrictJson.parse("{\"x\": NaN}"), "Invalid");
        assertThrows(() -> StrictJson.parse("{\"x\": 1e999}"), "finite");
        StringBuilder deep = new StringBuilder();
        for (int i = 0; i < 20; i++) deep.append('[');
        deep.append("1");
        for (int i = 0; i < 20; i++) deep.append(']');
        StrictJson.parse(deep.toString()); // depth 20 allowed
        assertThrows(() -> StrictJson.parse("[" + deep + "]"), "deeply"); // depth 21 rejected

        // 2. CanonicalJson.stringify & contentFingerprint byte-for-byte parity with Python.
        String trickyJson = (String) cases.get("tricky_json");
        String expectedCanonical = (String) cases.get("tricky_canonical");
        Object parsedTricky = StrictJson.parse(trickyJson);
        String actualCanonical = CanonicalJson.stringify(parsedTricky);
        if (!expectedCanonical.equals(actualCanonical)) {
            throw new AssertionError("Canonical mismatch!\nExpected: " + expectedCanonical + "\nActual:   " + actualCanonical);
        }

        List<Object> validManifests = (List<Object>) cases.get("valid_manifests");
        for (Object item : validManifests) {
            Map<String, Object> entry = (Map<String, Object>) item;
            String manifestText = (String) entry.get("manifest_json");
            String expectedFp = (String) entry.get("fingerprint");
            String expectedRuntime = (String) entry.get("runtime");
            Map<String, Object> parsed = StrictJson.parseObject(manifestText);
            String actualFp = CanonicalJson.contentFingerprint(parsed);
            if (!expectedFp.equals(actualFp)) {
                throw new AssertionError("Fingerprint mismatch! Expected " + expectedFp + " got " + actualFp);
            }
            String runtime = CompatibilityChecker.check(manifestText, contract, 35, List.of("arm64-v8a"));
            if (!expectedRuntime.equals(runtime)) {
                throw new AssertionError("Runtime mismatch! Expected " + expectedRuntime + " got " + runtime);
            }
        }

        // 3. CompatibilityChecker negative cases.
        List<Object> rejectedManifests = (List<Object>) cases.get("rejected_manifests");
        for (Object item : rejectedManifests) {
            Map<String, Object> entry = (Map<String, Object>) item;
            String manifestText = (String) entry.get("manifest_json");
            String expectedCode = (String) entry.get("code");
            int api = ((Number) entry.get("api")).intValue();
            List<String> abis = (List<String>) entry.get("abis");
            try {
                CompatibilityChecker.check(manifestText, contract, api, abis);
                throw new AssertionError("Expected rejection with code " + expectedCode);
            } catch (IOException error) {
                if (!error.getMessage().contains(expectedCode)) {
                    throw new AssertionError("Expected code " + expectedCode + " in error: " + error.getMessage());
                }
            }
        }
    }

    private static void assertThrows(Runnable action, String contains) {
        try {
            action.run();
        } catch (RuntimeException error) {
            if (error.getMessage() == null || !error.getMessage().contains(contains)) {
                throw new AssertionError("Unexpected error message: " + error.getMessage());
            }
            return;
        }
        throw new AssertionError("Expected exception containing: " + contains);
    }
}
