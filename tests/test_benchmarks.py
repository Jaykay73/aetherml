"""Validation tests for frozen benchmark bundles and submitted device result JSONs."""

import math
from pathlib import Path
import unittest

from aether import read_manifest
from aether.compatibility import TARGET
from aether.diff import _normalize_report, load_report_json
from aether.targets import preflight

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS_DIR = ROOT / "benchmarks"
BUNDLES_DIR = BENCHMARKS_DIR / "bundles"
RESULTS_DIR = BENCHMARKS_DIR / "results"


class BenchmarkSuiteTests(unittest.TestCase):
    def test_frozen_bundles_pass_preflight(self):
        bundles = sorted(BUNDLES_DIR.glob("*.aether"))
        self.assertIn(
            BUNDLES_DIR / "house_price.aether",
            bundles,
            "Expected frozen benchmarks/bundles/house_price.aether bundle.",
        )
        for bundle in bundles:
            with self.subTest(bundle=bundle.name):
                manifest, report = preflight(bundle, TARGET)
                self.assertTrue(report["compatible"], f"{bundle.name} failed preflight: {report}")
                self.assertIsInstance(manifest.get("project"), dict)
                self.assertTrue(manifest["project"].get("id"), f"{bundle.name} missing project.id")

    def test_house_price_bundle_matches_spec(self):
        bundle = BUNDLES_DIR / "house_price.aether"
        manifest = read_manifest(bundle)
        self.assertEqual(manifest["project"]["id"], "washington-house-price-onnx")
        self.assertEqual(manifest["project"]["version"], "1.0")
        self.assertEqual(manifest["compatibility"]["runtime"]["id"], "onnx")
        eval_set = manifest.get("eval_set")
        self.assertIsInstance(eval_set, dict, "Expected bundled eval_set metadata in house_price.aether")
        self.assertEqual(eval_set.get("format"), "csv")
        self.assertTrue(eval_set.get("asset"), "Expected eval_set.asset path in house_price.aether")

    def test_submitted_result_jsons_are_valid(self):
        if not RESULTS_DIR.exists():
            return
        result_files = sorted(RESULTS_DIR.glob("*/*.json"))
        for json_path in result_files:
            with self.subTest(result=str(json_path.relative_to(ROOT))):
                model_slug = json_path.parent.name
                bundle = BUNDLES_DIR / f"{model_slug}.aether"
                self.assertTrue(
                    bundle.is_file(),
                    f"Result '{json_path.name}' has no matching frozen bundle at {bundle.relative_to(ROOT)}",
                )
                manifest = read_manifest(bundle)
                expected_project_id = manifest["project"]["id"]
                expected_runtime_id = manifest["compatibility"]["runtime"]["id"]

                raw = load_report_json(json_path)
                normalized = _normalize_report(raw, json_path.stem)

                self.assertIn(
                    normalized["kind"],
                    ("benchmark", "evaluation"),
                    f"{json_path.name} must be a benchmark or evaluation export (got {normalized['kind']!r})",
                )
                self.assertEqual(
                    normalized["project"].get("id"),
                    expected_project_id,
                    f"{json_path.name} project.id mismatch",
                )
                self.assertEqual(
                    normalized["runtime"].get("id"),
                    expected_runtime_id,
                    f"{json_path.name} runtime.id mismatch",
                )
                device = normalized["device"]
                self.assertIsInstance(device, dict)
                model_name = device.get("model")
                self.assertTrue(
                    isinstance(model_name, str) and model_name.strip(),
                    f"{json_path.name} missing non-empty device.model",
                )

                if normalized["kind"] == "benchmark":
                    median_ms = normalized["latency"].get("median_ms")
                    self.assertTrue(
                        isinstance(median_ms, (int, float))
                        and not isinstance(median_ms, bool)
                        and math.isfinite(median_ms)
                        and median_ms > 0,
                        f"{json_path.name} benchmark missing valid positive latency.median_ms",
                    )
                else:
                    rows = normalized.get("rows_evaluated")
                    self.assertTrue(
                        isinstance(rows, int) and not isinstance(rows, bool) and rows > 0,
                        f"{json_path.name} evaluation missing positive integer rows_evaluated",
                    )
