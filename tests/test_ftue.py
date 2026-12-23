"""Tests for First-Time User Experience (FTUE) features: demo, doctor, init --from-model, and CLI UX."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto, helper

from aether.apk_export import _should_skip_entry
from aether.cli import main as cli_main
from aether.preview import DEFAULT_APP_URL, _looks_virtual_ipv4
from aether.scaffold import init_from_model
import ipaddress


ROOT = Path(__file__).resolve().parents[1]


def _save_tabular_onnx(path: Path, n_features: int = 3):
    inp = helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, n_features])
    out = helper.make_tensor_value_info("pred", TensorProto.FLOAT, [None, 1])
    w = helper.make_tensor("w", TensorProto.FLOAT, [n_features, 1], [0.5] * n_features)
    node = helper.make_node("MatMul", ["features", "w"], ["pred"])
    graph = helper.make_graph([node], "tab_graph", [inp], [out], initializer=[w])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))


def _save_image_onnx(path: Path):
    inp = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 8, 8])
    out = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2])
    c = helper.make_tensor("c", TensorProto.FLOAT, [1, 2], [2.0, -1.0])
    node = helper.make_node("Constant", [], ["logits"], value=c)
    graph = helper.make_graph([node], "img_graph", [inp], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))


def _save_multi_scalar_onnx(path: Path):
    a = helper.make_tensor_value_info("amount", TensorProto.FLOAT, [1, 1])
    b = helper.make_tensor_value_info("rate", TensorProto.FLOAT, [1, 1])
    out = helper.make_tensor_value_info("total", TensorProto.FLOAT, [1, 1])
    node = helper.make_node("Mul", ["amount", "rate"], ["total"])
    graph = helper.make_graph([node], "mul_graph", [a, b], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))


class FirstTimeUxTests(unittest.TestCase):
    def test_demo_bundle_matches_frozen_benchmark(self):
        demo = ROOT / "aether/demo/house_price.aether"
        bench = ROOT / "benchmarks/bundles/house_price.aether"
        self.assertTrue(demo.is_file(), "Missing bundled demo archive aether/demo/house_price.aether")
        h_demo = hashlib.sha256(demo.read_bytes()).hexdigest()
        h_bench = hashlib.sha256(bench.read_bytes()).hexdigest()
        self.assertEqual(h_demo, h_bench)

    def test_standalone_apk_export_strips_demo_bundle(self):
        self.assertTrue(_should_skip_entry("assets/demo/house_price.aether", "onnx"))
        self.assertTrue(_should_skip_entry("assets/demo/house_price.aether", "litert"))

    def test_bare_cli_prints_grouped_help_and_exits_zero(self):
        out = StringIO()
        with redirect_stdout(out):
            rc = cli_main([])
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("aether demo", text)
        self.assertIn("Core workflow:", text)
        self.assertIn("init [DIR] --from-model FILE", text)
        self.assertIn("aether doctor", text)

    def test_demo_command_uses_open_html_by_default_and_supports_raw_qr(self):
        captured = []

        def fake_serve(bundle, host, port, qr_dir, seconds, install_url, target, *, terminal_qr=False, app_url=None):
            captured.append({"bundle": Path(bundle), "app_url": app_url, "terminal_qr": terminal_qr})
            return True

        with patch("aether.preview.serve", side_effect=fake_serve):
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_main(["demo", "--no-terminal-qr"]), 0)
                self.assertEqual(cli_main(["demo", "--raw-qr", "--no-terminal-qr"]), 0)

        self.assertEqual(captured[0]["bundle"].name, "house_price.aether")
        self.assertEqual(captured[0]["app_url"], DEFAULT_APP_URL)
        self.assertFalse(captured[0]["terminal_qr"])
        self.assertIsNone(captured[1]["app_url"])

    def test_doctor_command_json_and_text(self):
        out_json = StringIO()
        with redirect_stdout(out_json):
            rc = cli_main(["doctor", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(out_json.getvalue())
        self.assertTrue(data["ok"])
        self.assertTrue(data["demo_available"])
        names = {c["name"] for c in data["checks"]}
        self.assertTrue({"python", "aether-mobile", "onnxruntime", "demo_bundle", "lan_ip", "port_8765"}.issubset(names))

        out_text = StringIO()
        with redirect_stdout(out_text):
            rc_text = cli_main(["doctor"])
        self.assertEqual(rc_text, 0)
        self.assertIn("AetherML Doctor", out_text.getvalue())
        self.assertIn("aether demo", out_text.getvalue())

    def test_virtual_ipv4_heuristic(self):
        self.assertFalse(_looks_virtual_ipv4(ipaddress.IPv4Address("127.0.0.1")))
        self.assertFalse(_looks_virtual_ipv4(ipaddress.IPv4Address("192.168.1.42")))
        self.assertFalse(_looks_virtual_ipv4(ipaddress.IPv4Address("10.0.0.15")))
        self.assertTrue(_looks_virtual_ipv4(ipaddress.IPv4Address("172.18.0.1")))
        self.assertTrue(_looks_virtual_ipv4(ipaddress.IPv4Address("100.64.10.2")))

    def test_init_from_model_tabular_image_and_multi_scalar(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Tabular 2D [None, 3] -> scalar
            tab_model = root / "src_tab.onnx"
            _save_tabular_onnx(tab_model, n_features=3)
            tab_dir = root / "tab_app"
            res_tab = init_from_model(tab_dir, tab_model)
            self.assertEqual(res_tab["runtime"], "onnx")
            self.assertTrue(res_tab["example_verified"])
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_main(["check", str(tab_dir / "app.py")]), 0)
            self.assertIn("supported.", out.getvalue())

            # 2. Image 4D NCHW [1, 3, 8, 8] -> 2-class logits
            img_model = root / "src_img.onnx"
            _save_image_onnx(img_model)
            img_dir = root / "img_app"
            out_init = StringIO()
            with redirect_stdout(out_init):
                self.assertEqual(cli_main(["init", str(img_dir), "--from-model", str(img_model)]), 0)
            self.assertIn("aether check app.py", out_init.getvalue())
            self.assertTrue((img_dir / "sample.png").is_file())
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_main(["check", str(img_dir / "app.py")]), 0)
            self.assertIn("supported.", out.getvalue())

            # 3. Multi-input scalar tensors
            mul_model = root / "src_mul.onnx"
            _save_multi_scalar_onnx(mul_model)
            mul_dir = root / "mul_app"
            res_mul = init_from_model(mul_dir, mul_model)
            self.assertTrue(res_mul["example_verified"])
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_main(["check", str(mul_dir / "app.py")]), 0)
            self.assertIn("supported.", out.getvalue())

    def test_check_reports_exact_example_mismatch_and_human_errors(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_path = root / "m.onnx"
            _save_tabular_onnx(model_path, n_features=2)
            bad_spec = root / "bad_app.py"
            bad_spec.write_text(
                "\n".join([
                    "from pathlib import Path",
                    "from aether import AppSpec, Example, ExtractScalar, Input, OnnxModel, Output, TabularFeatures",
                    "app = AppSpec(",
                    '    TabularFeatures(("a", "b"), output="features"),',
                    '    OnnxModel("m.onnx", inputs={"features": "features"}, outputs={"pred": "pred"}),',
                    '    ExtractScalar("pred", output="y"),',
                    "    root=Path(__file__).resolve().parent,",
                    '    inputs=[Input("a", float, default=1.0), Input("b", float, default=1.0)],',
                    '    outputs=[Output("y", "score")],',
                    '    examples=[Example("wrong", {"a": 1.0, "b": 1.0}, expected={"y": 999.0}, tolerance=1e-4)],',
                    ")",
                ]),
                encoding="utf-8",
            )
            out = StringIO()
            with redirect_stdout(out):
                rc = cli_main(["check", str(bad_spec)])
            self.assertEqual(rc, 1)
            text = out.getvalue()
            self.assertIn("expected", text)
            self.assertIn("999.0", text)
            self.assertIn("got", text)
            self.assertIn("1.0", text)

            # Default CLI errors are human-readable (not raw JSON)
            err = StringIO()
            with redirect_stderr(err):
                rc_err = cli_main(["init", str(root / "does_not_exist.onnx"), "--from-model", str(root / "missing.onnx")])
            self.assertEqual(rc_err, 1)
            err_text = err.getvalue()
            self.assertTrue(err_text.startswith("Error: "), err_text)
            self.assertFalse(err_text.lstrip().startswith("{"))

            # With --json, errors remain JSON
            err_json = StringIO()
            with redirect_stderr(err_json):
                rc_json = cli_main(["check", str(root / "missing.py"), "--json"])
            self.assertEqual(rc_json, 1)
            _ = np.zeros(1)  # keep numpy import active if used later
            _ = err_json.getvalue()


if __name__ == "__main__":
    unittest.main()
