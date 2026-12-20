package dev.aether.mobile;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

/** Desktop JVM tests and Python parity checks for CsvTable, EvalMetrics, and eval_set validation. */
public final class EvalMetricsTest {
    private static void checkClose(double actual, double expected) {
        if (Math.abs(actual - expected) > 1e-9) {
            throw new AssertionError("Expected " + expected + ", got " + actual);
        }
    }

    private interface ThrowingRunnable {
        void run() throws Exception;
    }

    private static void assertThrows(ThrowingRunnable action, String fragment) {
        try {
            action.run();
        } catch (Exception error) {
            if (fragment == null || error.getMessage().contains(fragment)) {
                return;
            }
            throw new AssertionError("Unexpected error message: " + error.getMessage(), error);
        }
        throw new AssertionError("Expected exception containing: " + fragment);
    }

    private static void testCsvTable() throws Exception {
        String bomCsv = "\uFEFF  name , value , note \r\n\r\n"
                + "\"Alice, Jr.\",10,\"said \"\"hi\"\"\"\r\n"
                + "Bob,20,\"line1\nline2\"\r\n"
                + "Cara,30,\r\n";
        CsvTable table = CsvTable.parse(
                new ByteArrayInputStream(bomCsv.getBytes(StandardCharsets.UTF_8)),
                CsvTable.DEFAULT_MAX_BYTES,
                CsvTable.DEFAULT_MAX_ROWS);
        assert Arrays.asList("name", "value", "note").equals(table.headers);
        assert table.rows.size() == 3;
        assert table.rows.get(0).rowNumber == 1;
        assert "Alice, Jr.".equals(table.rows.get(0).cell("name"));
        assert "said \"hi\"".equals(table.rows.get(0).cell("note"));
        assert "line1\nline2".equals(table.rows.get(1).cell("note"));
        assert "".equals(table.rows.get(2).cell("note"));

        assertThrows(() -> CsvTable.parse("a,a\n1,2\n", 100), "duplicate");
        assertThrows(() -> CsvTable.parse("a,,b\n1,2,3\n", 100), "empty column");
        assertThrows(() -> CsvTable.parse("a,b\n1,2\n3,4\n", 1), "row limit");
        assertThrows(() -> CsvTable.parse("a,b\n1,2,3\n", 100), "3 columns");
        assertThrows(() -> CsvTable.parse("a,b\n\"unclosed", 100), "Unclosed");

        // Case-insensitive header resolution prefers exact match, then casefold match.
        CsvTable caseCsv = CsvTable.parse("Bedrooms,price\n2.0,420000\n", 100);
        assert "Bedrooms".equals(caseCsv.resolveHeader("bedrooms"));
        assert "Bedrooms".equals(caseCsv.resolveHeader("Bedrooms"));
        assert "price".equals(caseCsv.resolveHeader("PRICE"));
        assert caseCsv.resolveHeader("missing") == null;
    }

    private static void testAccumulators() {
        assert EvalMetrics.parseBool("true");
        assert EvalMetrics.parseBool(" YES ");
        assert EvalMetrics.parseBool("1");
        assert !EvalMetrics.parseBool("false");
        assert !EvalMetrics.parseBool("No");
        assert !EvalMetrics.parseBool("0");
        assert EvalMetrics.parseBool("1.0");
        assert !EvalMetrics.parseBool("0.0");
        assertThrows(() -> EvalMetrics.parseBool("maybe"), "Invalid boolean");

        // Integral float coercion (pandas int column exported as 2.0) vs non-integral rejection.
        assert EvalMetrics.parseIntegralInt("2") == 2;
        assert EvalMetrics.parseIntegralInt(" 2.0 ") == 2;
        assert EvalMetrics.parseIntegralInt("-1040.00") == -1040;
        assertThrows(() -> EvalMetrics.parseIntegralInt("2.5"), "whole integer");
        assertThrows(() -> EvalMetrics.parseIntegralInt("abc"), "whole integer");

        // Candidate target ranking prioritizes common target column names.
        List<String> ranked = EvalMetrics.rankTargetCandidates(Arrays.asList("notes", "sqft_living", "price"));
        assert "price".equals(ranked.get(0));

        // Constant target gives null R2 (never NaN).
        EvalMetrics.RegressionAccumulator constReg = new EvalMetrics.RegressionAccumulator();
        constReg.add(1, 5.0, 4.0);
        constReg.add(2, 5.0, 6.0);
        EvalMetrics.RegressionSummary constSummary = constReg.finish();
        assert constSummary.r2 == null;
        checkClose(constSummary.mae, 1.0);
        checkClose(constSummary.meanBias, 0.0);

        // Regression top-5 ordering & tie breaking.
        EvalMetrics.RegressionAccumulator reg = new EvalMetrics.RegressionAccumulator();
        reg.add(1, 10.0, 10.0); // 0
        reg.add(2, 10.0, 12.0); // 2
        reg.add(3, 10.0, 7.0);  // 3
        reg.add(4, 10.0, 15.0); // 5
        reg.add(5, 10.0, 6.0);  // 4
        reg.add(6, 10.0, 14.0); // 4 (tie with row 5, row 5 first)
        reg.add(7, 10.0, 11.0); // 1
        EvalMetrics.RegressionSummary r = reg.finish();
        assert r.worst.size() == 5;
        assert r.worst.get(0).row == 4;
        assert r.worst.get(1).row == 5;
        assert r.worst.get(2).row == 6;
        assert r.worst.get(3).row == 3;
        assert r.worst.get(4).row == 2;

        // >20 classes produces null confusion matrix and stays O(C) without allocating C x C matrix.
        EvalMetrics.ClassificationAccumulator many = new EvalMetrics.ClassificationAccumulator();
        for (int i = 0; i < 5000; i++) {
            many.add(i + 1, "c" + i, "c" + i, 1.0);
        }
        EvalMetrics.ClassificationSummary manySum = many.finish();
        assert manySum.confusion == null;
        checkClose(manySum.accuracy, 1.0);
        checkClose(manySum.macroF1, 1.0);
    }

    @SuppressWarnings("unchecked")
    private static void testPythonParity(Path dir) throws Exception {
        String contract = Files.readString(dir.resolve("contract.json"));
        Map<String, Object> vectors = StrictJson.parseObject(Files.readString(dir.resolve("eval_vectors.json")));

        // 1. CompatibilityChecker accepts valid eval_set manifest and rejects invalid ones.
        String validEvalManifest = (String) vectors.get("valid_eval_manifest");
        String rt = CompatibilityChecker.check(validEvalManifest, contract, 28, List.of("arm64-v8a"));
        assert "onnx".equals(rt);

        for (Object badObj : (List<Object>) vectors.get("invalid_eval_manifests")) {
            String badManifest = (String) badObj;
            assertThrows(() -> CompatibilityChecker.check(badManifest, contract, 28, List.of("arm64-v8a")),
                    "eval_set");
        }

        // 2. CSV parsing + regression parity.
        CsvTable regCsv = CsvTable.parse((String) vectors.get("reg_csv"), CsvTable.DEFAULT_MAX_ROWS);
        List<Object> regPreds = (List<Object>) vectors.get("reg_predictions");
        assert regCsv.rows.size() == regPreds.size();
        EvalMetrics.RegressionAccumulator regAcc = new EvalMetrics.RegressionAccumulator();
        for (int i = 0; i < regCsv.rows.size(); i++) {
            CsvTable.Row row = regCsv.rows.get(i);
            double expected = Double.parseDouble(row.cell("y"));
            double predicted = ((Number) regPreds.get(i)).doubleValue();
            regAcc.add(row.rowNumber, expected, predicted);
        }
        EvalMetrics.RegressionSummary javaReg = regAcc.finish();
        Map<String, Object> pyReg = (Map<String, Object>) vectors.get("reg_expected");
        assert javaReg.count == ((Number) pyReg.get("count")).intValue();
        checkClose(javaReg.mae, ((Number) pyReg.get("mae")).doubleValue());
        checkClose(javaReg.rmse, ((Number) pyReg.get("rmse")).doubleValue());
        checkClose(javaReg.r2, ((Number) pyReg.get("r2")).doubleValue());
        checkClose(javaReg.maxError, ((Number) pyReg.get("max_error")).doubleValue());
        checkClose(javaReg.meanBias, ((Number) pyReg.get("mean_bias")).doubleValue());
        List<Object> pyRegWorst = (List<Object>) pyReg.get("worst");
        assert javaReg.worst.size() == pyRegWorst.size();
        for (int i = 0; i < pyRegWorst.size(); i++) {
            Map<String, Object> pw = (Map<String, Object>) pyRegWorst.get(i);
            assert javaReg.worst.get(i).row == ((Number) pw.get("row")).intValue();
            checkClose(javaReg.worst.get(i).absError, ((Number) pw.get("abs_error")).doubleValue());
        }

        // 3. CSV parsing + classification parity.
        CsvTable clfCsv = CsvTable.parse((String) vectors.get("clf_csv"), CsvTable.DEFAULT_MAX_ROWS);
        List<Object> clfPreds = (List<Object>) vectors.get("clf_predictions");
        List<Object> clfConfs = (List<Object>) vectors.get("clf_confidences");
        EvalMetrics.ClassificationAccumulator clfAcc = new EvalMetrics.ClassificationAccumulator();
        for (int i = 0; i < clfCsv.rows.size(); i++) {
            CsvTable.Row row = clfCsv.rows.get(i);
            String expected = row.cell("label").trim();
            String predicted = (String) clfPreds.get(i);
            Double conf = clfConfs.get(i) == null ? null : ((Number) clfConfs.get(i)).doubleValue();
            clfAcc.add(row.rowNumber, expected, predicted, conf);
        }
        EvalMetrics.ClassificationSummary javaClf = clfAcc.finish();
        Map<String, Object> pyClf = (Map<String, Object>) vectors.get("clf_expected");
        assert javaClf.count == ((Number) pyClf.get("count")).intValue();
        assert javaClf.correct == ((Number) pyClf.get("correct")).intValue();
        checkClose(javaClf.accuracy, ((Number) pyClf.get("accuracy")).doubleValue());
        checkClose(javaClf.macroF1, ((Number) pyClf.get("macro_f1")).doubleValue());
        assert javaClf.classes.equals(pyClf.get("classes"));
        List<Object> pyMatrix = (List<Object>) pyClf.get("confusion");
        for (int r = 0; r < javaClf.classes.size(); r++) {
            List<Object> pyRow = (List<Object>) pyMatrix.get(r);
            for (int c = 0; c < javaClf.classes.size(); c++) {
                assert javaClf.confusion[r][c] == ((Number) pyRow.get(c)).intValue();
            }
        }
        List<Object> pyClfWorst = (List<Object>) pyClf.get("worst");
        assert javaClf.worst.size() == pyClfWorst.size();
        for (int i = 0; i < pyClfWorst.size(); i++) {
            Map<String, Object> pw = (Map<String, Object>) pyClfWorst.get(i);
            assert javaClf.worst.get(i).row == ((Number) pw.get("row")).intValue();
        }

        // 4. Latency summary parity.
        List<Object> durList = (List<Object>) vectors.get("durations_ms");
        double[] durs = new double[durList.size()];
        for (int i = 0; i < durs.length; i++) {
            durs[i] = ((Number) durList.get(i)).doubleValue();
        }
        EvalMetrics.LatencySummary javaLat = EvalMetrics.LatencySummary.compute(durs);
        Map<String, Object> pyLat = (Map<String, Object>) vectors.get("latency_expected");
        checkClose(javaLat.minMs, ((Number) pyLat.get("min_ms")).doubleValue());
        checkClose(javaLat.medianMs, ((Number) pyLat.get("median_ms")).doubleValue());
        checkClose(javaLat.p95Ms, ((Number) pyLat.get("p95_ms")).doubleValue());
        checkClose(javaLat.maxMs, ((Number) pyLat.get("max_ms")).doubleValue());
        checkClose(javaLat.meanMs, ((Number) pyLat.get("mean_ms")).doubleValue());
        checkClose(javaLat.totalMs, ((Number) pyLat.get("total_ms")).doubleValue());
        checkClose(javaLat.throughputRps, ((Number) pyLat.get("throughput_rps")).doubleValue());
    }

    public static void main(String[] args) throws Exception {
        testCsvTable();
        testAccumulators();
        if (args.length > 0) {
            testPythonParity(Path.of(args[0]));
        }
        System.out.println("EvalMetricsTest passed.");
    }
}
