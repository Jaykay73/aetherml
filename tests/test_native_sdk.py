"""Comprehensive host tests for Aether 0.8 native ONNX + LiteRT SDK, bundle, and compatibility."""

from contextlib import redirect_stderr, redirect_stdout
from http.client import HTTPSConnection
from io import StringIO
from ipaddress import IPv4Address
import json
import math
from pathlib import Path
import ssl
import struct
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic
import unittest
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
import tensorflow as tf
import torch
from torch import nn

from aether import (
    AffineValues, AppSpec, AudioPreprocess, Classify, DetectBoxes, Example, ExtractScalar, ImagePreprocess, Input,
    LiteRTModel, MathTransform, OneHotEncode, OnnxModel, Output, Pipeline,
    PipelineError, SpecError, TabularFeatures, TextTokenize, __version__, compare_reports, read_manifest,
)
from aether.android_profile import parse_manifest
from aether.cli import _load_spec, main
from aether.compatibility import TARGET, load_contract
from aether.preview import _PreviewServer, _certificate, _requests, collect_watch_paths, render_terminal_qr, serve
from aether.targets import check_bundle, check_pipeline, check_spec


def custom_python_step(x):
    return x


class TinyCnn(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, 3)

    def forward(self, x):
        x = torch.relu(self.conv(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)


def _make_torch_onnx(path):
    torch.manual_seed(0)
    net = TinyCnn().eval()
    dummy = torch.zeros(1, 3, 16, 16, dtype=torch.float32)
    torch.onnx.export(
        net, dummy, str(path), input_names=["image_nchw"], output_names=["logits"],
        opset_version=17, dynamo=False,
    )
    return net


def _make_keras_tflite(path):
    tf.random.set_seed(0)
    inputs = tf.keras.Input(shape=(16, 16, 3), batch_size=1, dtype=tf.float32, name="rgb")
    x = tf.keras.layers.Conv2D(4, 3, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    outputs = tf.keras.layers.Dense(3, activation="softmax")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    path.write_bytes(converter.convert())
    return model


class NativeOpsTests(unittest.TestCase):
    def test_image_preprocess_modes_and_layouts(self):
        arr = (np.arange(12 * 16 * 3) % 256).astype(np.uint8).reshape(12, 16, 3)
        img = Image.fromarray(arr)
        op_nchw = ImagePreprocess(
            size=(8, 8), color="rgb", resize="bilinear", layout="NCHW",
            scale=1 / 255.0, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), dtype="float32",
        )
        out = op_nchw.execute({"image": img})
        self.assertEqual(out.shape, (1, 3, 8, 8))
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.all((out >= -1.0001) & (out <= 1.0001)))

        op_gray = ImagePreprocess(size=(6, 10), color="grayscale", resize="nearest", layout="NHWC", dtype="uint8")
        out_gray = op_gray.execute({"image": img})
        self.assertEqual(out_gray.shape, (1, 6, 10, 1))
        self.assertEqual(out_gray.dtype, np.uint8)

        op_int8 = ImagePreprocess(size=(4, 4), color="rgb", scale=0.5, mean=(64.0, 64.0, 64.0), std=(1.0, 1.0, 1.0), dtype="int8")
        out_int8 = op_int8.execute({"image": img})
        self.assertEqual(out_int8.shape, (1, 4, 4, 3))
        self.assertEqual(out_int8.dtype, np.int8)

    def test_tabular_math_onehot_classify_extract(self):
        tf_op = TabularFeatures(("a", "flag"), dtype="float32", rank=2)
        vec = tf_op.execute({"a": 2.5, "flag": True})
        self.assertEqual(vec.shape, (1, 2))
        np.testing.assert_allclose(vec, [[2.5, 1.0]])

        affine = AffineValues("scale", {"km": ("m", 0.001, 0.0), "flag_num": ("flag", 1.0, 0.0)})
        self.assertEqual(affine.execute({"km": 2500.0, "flag_num": True}), {"km": 2.5, "flag_num": 1.0})

        math_op = MathTransform("eng", {
            "log_age": ("age", "log"),
            "log1p_x": ("x", "log1p"),
            "root_y": ("y", "sqrt"),
            "abs_z": ("z", "abs"),
            "clipped": ("z", "clip", -2.0, 2.0),
        })
        res = math_op.execute({"log_age": 10.0, "log1p_x": 0.0, "root_y": 9.0, "abs_z": -5.0, "clipped": -5.0})
        self.assertAlmostEqual(res["log_age"], float(np.log(10.0)))
        self.assertAlmostEqual(res["log1p_x"], 0.0)
        self.assertAlmostEqual(res["root_y"], 3.0)
        self.assertEqual(res["abs_z"], 5.0)
        self.assertEqual(res["clipped"], -2.0)

        with self.assertRaisesRegex(ValueError, "positive"):
            MathTransform("bad", {"l": ("x", "log")}).execute({"l": 0.0})

        oh = OneHotEncode("country", ["France", "Germany", "Spain"], ["is_de", "is_es"])
        self.assertEqual(oh.execute({"value": "France"}), {"is_de": 0.0, "is_es": 0.0})
        self.assertEqual(oh.execute({"value": "Germany"}), {"is_de": 1.0, "is_es": 0.0})

        cls = Classify("logits", ["cat", "dog", "bird"], scores_output="scores", softmax=True)
        out = cls.execute({"value": np.array([[0.0, 2.0, 0.0]], dtype=np.float32)})
        self.assertEqual(out["prediction"], "dog")
        self.assertAlmostEqual(sum(out["scores"]), 1.0, places=5)

        ex = ExtractScalar("tensor", "val", index=1)
        self.assertAlmostEqual(ex.execute({"value": np.array([[10.5, 20.25]], dtype=np.float32)}), 20.25)


class NativeModelAndPackagingTests(unittest.TestCase):
    def test_sklearn_column_transformer_onnx_roundtrip(self):
        from skl2onnx.common.data_types import FloatTensorType, StringTensorType

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            X = [
                ["France", 100.0], ["Germany", 200.0], ["Spain", 50.0],
                ["France", 120.0], ["Germany", 250.0], ["Spain", 80.0],
            ]
            y = [0, 1, 0, 0, 1, 0]
            pre = ColumnTransformer([
                ("geo", OneHotEncoder(sparse_output=False), [0]),
                ("amt", StandardScaler(), [1]),
            ])
            clf = SkPipeline([("pre", pre), ("clf", LogisticRegression())]).fit(X, y)
            model_step = OnnxModel.from_sklearn(
                clf, "model.onnx",
                initial_types=[("geography", StringTensorType([None, 1])), ("amount", FloatTensorType([None, 1]))],
                root=root,
                inputs={"geography": "geography", "amount": "amount"},
                outputs={"probabilities": "probs"},
            )
            pipe = Pipeline(
                model_step,
                Classify("probs", ("Stay", "Churn"), softmax=False),
                name="Customer Churn ONNX", project_id="churn-onnx", version="1", root=root,
                inputs=[
                    Input("geography", choices=["France", "Germany", "Spain"], default="France"),
                    Input("amount", float, default=150.0, minimum=0.0),
                ],
                outputs=[Output.label("prediction")],
                examples=[
                    Example("france-low", {"geography": "France", "amount": 100.0},
                            {"prediction": "Churn" if clf.predict([["France", 100.0]])[0] == 1 else "Stay"}),
                    Example("germany-high", {"geography": "Germany", "amount": 250.0},
                            {"prediction": "Churn" if clf.predict([["Germany", 250.0]])[0] == 1 else "Stay"}),
                ],
            )
            self.assertTrue(all(r["passed"] for r in pipe.check()))
            report = check_pipeline(pipe)
            self.assertTrue(report["compatible"], report)
            self.assertEqual(report["runtime"]["id"], "onnx")
            bundle = pipe.package(root / "churn.aether")
            manifest = read_manifest(bundle)
            self.assertEqual(manifest["schema_version"], 2)
            self.assertEqual(manifest["compatibility"]["runtime"]["id"], "onnx")
            _, bundle_report = check_bundle(bundle)
            self.assertTrue(bundle_report["compatible"], bundle_report)

    def test_sklearn_zipmap_is_rejected_with_actionable_code(self):
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            clf = LogisticRegression().fit([[0.0, 1.0], [2.0, 3.0]], [0, 1])
            proto = convert_sklearn(clf, initial_types=[("x", FloatTensorType([None, 2]))], target_opset=17)
            (root / "zipmap.onnx").write_bytes(proto.SerializeToString())
            pipe = Pipeline(
                TabularFeatures(("a", "b")),
                OnnxModel("zipmap.onnx", inputs={"x": "features"}, outputs={"output_probability": "probs"}),
                Classify("probs", ("No", "Yes")),
                root=root,
                inputs=[Input("a", float), Input("b", float)],
                outputs=[Output.label("prediction")],
            )
            report = check_pipeline(pipe)
            self.assertFalse(report["compatible"])
            self.assertIn("model.unsupported_output", {f["code"] for f in report["findings"]})

    def test_sklearn_regressor_onnx_with_affine_steps(self):
        from skl2onnx.common.data_types import FloatTensorType

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree = DecisionTreeRegressor(max_depth=2, random_state=1).fit(
                [[0.5, 1.0, 0.0], [5.0, 3.0, 1.0]], [400.0, 1500.0],
            )
            step = OnnxModel.from_sklearn(
                tree, "tree.onnx", [("features", FloatTensorType([None, 3]))],
                root=root, input="features", output="raw_seconds",
            )
            pipe = Pipeline(
                AffineValues("prep", {"distance_km": ("distance_m", 0.001, 0.0), "rush_flag": ("rush_hour", 1.0, 0.0)}),
                TabularFeatures(("distance_km", "stops", "rush_flag")),
                step,
                ExtractScalar("raw_seconds", "estimated_seconds"),
                AffineValues("to_min", {"estimated_minutes": ("estimated_seconds", 1 / 60.0, 0.0)}),
                root=root,
                inputs=[Input("distance_m", float, default=1000.0), Input("stops", int, default=1), Input("rush_hour", bool, default=False)],
                outputs=[Output("estimated_minutes", "score", unit="min"), Output("estimated_seconds", "score", unit="s")],
                examples=[Example("short", {"distance_m": 500.0, "stops": 1, "rush_hour": False},
                                  {"estimated_minutes": 400.0 / 60.0, "estimated_seconds": 400.0})],
            )
            self.assertTrue(all(r["passed"] for r in pipe.check()))
            bundle = pipe.package(root / "tree.aether")
            manifest = read_manifest(bundle)
            self.assertEqual(manifest["compatibility"]["runtime"]["id"], "onnx")

    def test_pytorch_image_onnx_and_keras_image_litert(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_torch_onnx(root / "cnn.onnx")
            _make_keras_tflite(root / "cnn.tflite")
            sample = root / "sample.png"
            rng = np.random.default_rng(7)
            Image.fromarray(rng.integers(0, 256, size=(24, 30, 3), dtype=np.uint8)).save(sample)

            onnx_pipe = Pipeline(
                ImagePreprocess("image", "pixels", size=(16, 16), layout="NCHW", scale=1 / 255.0),
                OnnxModel("cnn.onnx", "pixels", "logits"),
                Classify("logits", ("a", "b", "c"), scores_output="scores", softmax=True),
                name="Torch ONNX", project_id="torch-onnx", root=root,
                inputs=[Input("image", "image")],
                outputs=[Output.label("prediction"), Output("scores", "scores")],
            )
            res_onnx = onnx_pipe.run({"image": sample})["outputs"]
            onnx_pipe_checked = Pipeline(
                ImagePreprocess("image", "pixels", size=(16, 16), layout="NCHW", scale=1 / 255.0),
                OnnxModel("cnn.onnx", "pixels", "logits"),
                Classify("logits", ("a", "b", "c"), scores_output="scores", softmax=True),
                name="Torch ONNX", project_id="torch-onnx", root=root,
                inputs=[Input("image", "image")],
                outputs=[Output.label("prediction"), Output("scores", "scores")],
                examples=[Example("s1", {"image": "sample.png"}, res_onnx, tolerance=1e-4)],
            )
            self.assertTrue(onnx_pipe_checked.check()[0]["passed"])
            b_onnx = onnx_pipe_checked.package(root / "torch.aether")
            self.assertEqual(read_manifest(b_onnx)["compatibility"]["runtime"]["id"], "onnx")

            tflite_pipe = Pipeline(
                ImagePreprocess("image", "pixels", size=(16, 16), layout="NHWC", scale=1 / 255.0),
                LiteRTModel("cnn.tflite", "pixels", "probs"),
                Classify("probs", ("a", "b", "c"), scores_output="scores", softmax=False),
                name="Keras LiteRT", project_id="keras-litert", root=root,
                inputs=[Input("image", "image")],
                outputs=[Output.label("prediction"), Output("scores", "scores")],
            )
            res_tflite = tflite_pipe.run({"image": sample})["outputs"]
            tflite_pipe_checked = Pipeline(
                ImagePreprocess("image", "pixels", size=(16, 16), layout="NHWC", scale=1 / 255.0),
                LiteRTModel("cnn.tflite", "pixels", "probs"),
                Classify("probs", ("a", "b", "c"), scores_output="scores", softmax=False),
                name="Keras LiteRT", project_id="keras-litert", root=root,
                inputs=[Input("image", "image")],
                outputs=[Output.label("prediction"), Output("scores", "scores")],
                examples=[Example("s1", {"image": "sample.png"}, res_tflite, tolerance=1e-4)],
            )
            self.assertTrue(tflite_pipe_checked.check()[0]["passed"])
            b_tflite = tflite_pipe_checked.package(root / "keras.aether")
            self.assertEqual(read_manifest(b_tflite)["compatibility"]["runtime"]["id"], "litert")

    def test_compatibility_rejections_and_shape_mismatch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_keras_tflite(root / "cnn.tflite")
            _make_torch_onnx(root / "cnn.onnx")

            # NCHW preprocessing feeding NHWC LiteRT model -> model.shape_mismatch
            bad_shape = Pipeline(
                ImagePreprocess("image", "pixels", size=(16, 16), layout="NCHW", scale=1 / 255.0),
                LiteRTModel("cnn.tflite", "pixels", "probs"),
                Classify("probs", ("a", "b", "c")),
                root=root, inputs=[Input("image", "image")], outputs=[Output.label("prediction")],
            )
            report = check_pipeline(bad_shape)
            self.assertFalse(report["compatible"])
            self.assertIn("model.shape_mismatch", {f["code"] for f in report["findings"]})

            # Custom Python step rejected on Android
            py_pipe = Pipeline(
                custom_python_step, root=Path(__file__).parent,
                inputs=[Input("x", int)], outputs=[Output("custom_python_step")],
            )
            py_report = check_pipeline(py_pipe)
            self.assertFalse(py_report["compatible"])
            self.assertIn("python.desktop_only", {f["code"] for f in py_report["findings"]})

            # Unknown and unavailable runtimes
            for rt, code in (("executorch", "runtime.unavailable"), ("unknown-rt", "runtime.unknown")):
                p = Pipeline(
                    ImagePreprocess("image", "pixels", size=(16, 16), layout="NHWC"),
                    LiteRTModel("cnn.tflite", "pixels", "probs"),
                    Classify("probs", ("a", "b", "c")),
                    root=root, runtime=rt,
                    inputs=[Input("image", "image")], outputs=[Output.label("prediction")],
                )
                r = check_pipeline(p)
                self.assertIn(code, {f["code"] for f in r["findings"]})

            # API / ABI conflict and capability missing
            p_api = Pipeline(
                ImagePreprocess("image", "pixels", size=(16, 16), layout="NHWC"),
                LiteRTModel("cnn.tflite", "pixels", "probs"),
                Classify("probs", ("a", "b", "c")),
                root=root, min_android_api=34, capabilities=["missing-cap>=1"],
                inputs=[Input("image", "image")], outputs=[Output.label("prediction")],
            )
            r_api = check_pipeline(p_api, device={"api": 33, "abis": ["x86_64"]})
            self.assertTrue({"android.api_conflict", "android.abi_conflict", "capability.missing"} <= {
                f["code"] for f in r_api["findings"]
            })

            # Mixed LiteRT + ONNX without explicit runtime -> runtime.ambiguous
            mixed = Pipeline(
                ImagePreprocess("image", "pixels", size=(16, 16), layout="NHWC"),
                LiteRTModel("cnn.tflite", "pixels", "probs"),
                OnnxModel("cnn.onnx", "pixels", "logits"),
                Classify("probs", ("a", "b", "c")),
                root=root, inputs=[Input("image", "image")], outputs=[Output.label("prediction")],
            )
            self.assertIn("runtime.ambiguous", {f["code"] for f in check_pipeline(mixed)["findings"]})

    def test_security_limits_bad_headers_and_preview_tls(self):
        # Duplicate JSON key & depth > 20 & non-finite numbers
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "dup.aether"
            with ZipFile(path, "w") as zf:
                zf.writestr("manifest.json", '{"schema_version": 2, "schema_version": 2, "files": []}')
            with self.assertRaises(PipelineError):
                read_manifest(path)
            _, rep = check_bundle(path)
            self.assertFalse(rep["compatible"])
            self.assertEqual(rep["findings"][0]["code"], "bundle.invalid")

        nested = "ok"
        for _ in range(20):
            nested = [nested]
        self.assertEqual(parse_manifest(json.dumps(nested)), nested)
        for bad in (json.dumps([nested]), '{"x": NaN}', '{"x": 1e999}'):
            with self.assertRaises(ValueError):
                parse_manifest(bad)

        # Zip bomb / expanded size limit check
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "bomb.aether"
            with ZipFile(p, "w", compression=ZIP_DEFLATED) as zf:
                zf.writestr("manifest.json", '{"files":[]}')
                zf.writestr("assets/big.bin", bytes(4096))
            with self.assertRaisesRegex(PipelineError, "expanded"):
                read_manifest(p, max_bytes=1024)

        # Invalid TFL3 header & invalid ONNX header
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bad.tflite").write_bytes(b"NOT_A_TFLITE_MODEL")
            with self.assertRaisesRegex(PipelineError, "LiteRT flatbuffer"):
                Pipeline(
                    LiteRTModel("bad.tflite", "x", "y"), root=root,
                    inputs=[Input("x", float)], outputs=[Output("y", "score")],
                ).package(root / "bad.aether")

            (root / "bad.onnx").write_bytes(b'{"not": "onnx"}')
            p_onnx = Pipeline(
                OnnxModel("bad.onnx", "x", "y"), root=root,
                inputs=[Input("x", float)], outputs=[Output("y", "score")],
            )
            rep_onnx = check_pipeline(p_onnx)
            self.assertFalse(rep_onnx["compatible"])

        # Preview TLS single-download test
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot = root / "project.aether"
            snapshot.write_bytes(b"aether-bundle-bytes")
            context, _ = _certificate(IPv4Address("127.0.0.1"), root)
            trusted = ssl.create_default_context(cafile=str(root / "certificate.pem"))
            handler = _requests(snapshot, "tok123", monotonic() + 15, Event())
            with _PreviewServer(("127.0.0.1", 0), handler) as server:
                server.context = context
                t = Thread(target=server.serve_forever)
                t.start()
                try:
                    for expected_status in (200, 410):
                        conn = HTTPSConnection(*server.server_address, context=trusted, timeout=5)
                        try:
                            conn.request("GET", "/bundle/tok123")
                            resp = conn.getresponse()
                            self.assertEqual(resp.status, expected_status)
                            if expected_status == 200:
                                self.assertEqual(resp.read(), snapshot.read_bytes())
                        finally:
                            conn.close()
                finally:
                    server.shutdown()
                    t.join()

        # Check CLI capabilities & check --json
        buf = StringIO()
        with redirect_stdout(buf):
            self.assertEqual(main(["capabilities"]), 0)
        contract = json.loads(buf.getvalue())
        self.assertEqual(contract["target"], TARGET)
        self.assertEqual(set(contract["runtimes"]), {"litert", "onnx", "executorch"})
        self.assertEqual(load_contract()["target"], "android-0.8")

    def test_serve_terminal_qr_and_app_url(self):
        utf_qr = render_terminal_qr("aether://import?name=Test", encoding="utf-8")
        self.assertTrue("\u2588" in utf_qr or "\u2580" in utf_qr or "\u2584" in utf_qr)
        ascii_qr = render_terminal_qr("aether://import?name=Test", encoding="cp1252")
        self.assertIn("##", ascii_qr)
        self.assertNotIn("\u2588", ascii_qr)

        from skl2onnx.common.data_types import FloatTensorType

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = DecisionTreeRegressor(max_depth=1, random_state=0).fit([[1.0], [2.0]], [10.0, 20.0])
            step = OnnxModel.from_sklearn(
                reg, "tiny.onnx", [("features", FloatTensorType([None, 1]))],
                root=root, input="features", output="pred",
            )
            pipe = Pipeline(
                TabularFeatures(("x",)),
                step,
                ExtractScalar("pred", "y"),
                root=root,
                inputs=[Input("x", float, default=1.0)],
                outputs=[Output("y", "score")],
            )
            bundle = pipe.package(root / "tiny.aether")

            for bad_url in ("http://example.com/open.html", "https://example.com/open.html#frag"):
                with self.assertRaises(PipelineError):
                    serve(bundle, "127.0.0.1", 0, None, 1, terminal_qr=True, app_url=bad_url)

            qr_dir = root / "qr"
            buf = StringIO()
            with redirect_stdout(buf):
                serve(
                    bundle, "127.0.0.1", 0, qr_dir, 1,
                    terminal_qr=True, app_url="https://aetherml.dev/open.html",
                )
            out = buf.getvalue()
            self.assertIn("Project QR:", out)
            self.assertIn("Listening on 127.0.0.1:", out)
            self.assertIn("Serving", out)
            self.assertTrue((qr_dir / "project-qr.png").is_file())

            cli_buf = StringIO()
            with redirect_stdout(cli_buf):
                code = main(["serve", str(bundle), "--host", "127.0.0.1", "--port", "0", "--seconds", "1"])
            self.assertEqual(code, 0)
            self.assertNotIn("Project QR:", cli_buf.getvalue())
            self.assertIn("Listening on 127.0.0.1:", cli_buf.getvalue())

    def test_multimodel_chaining_and_mixed_runtime_rejected(self):
        from skl2onnx.common.data_types import FloatTensorType

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            clf1 = LogisticRegression().fit([[0.0, 1.0], [2.0, 3.0]], [0, 1])
            clf2 = LogisticRegression().fit([[0.9, 0.1], [0.1, 0.9]], [0, 1])
            s1 = OnnxModel.from_sklearn(
                clf1, "stage1.onnx", [("features", FloatTensorType([None, 2]))],
                root=root, name="stage1", inputs={"features": "features"}, outputs={"probabilities": "s1_probs"},
            )
            s2 = OnnxModel.from_sklearn(
                clf2, "stage2.onnx", [("features", FloatTensorType([None, 2]))],
                root=root, name="stage2", inputs={"features": "s1_probs"}, outputs={"probabilities": "s2_probs"},
            )
            chained = Pipeline(
                TabularFeatures(("a", "b")),
                s1,
                s2,
                Classify("s2_probs", ("neg", "pos"), scores_output="scores"),
                name="Chained", project_id="chained-test", version="1", root=root,
                inputs=[Input("a", float, default=0.0), Input("b", float, default=1.0)],
                outputs=[Output.label("prediction"), Output("scores", "scores")],
            )
            res = chained.run({"a": 0.0, "b": 1.0})
            self.assertIn(res["outputs"]["prediction"], ("neg", "pos"))
            report = check_pipeline(chained)
            self.assertTrue(report["compatible"], report)
            self.assertEqual(len([s for s in read_manifest(chained.package(root / "c.aether"))["steps"] if s["kind"] == "onnx"]), 2)

            # Mixing LiteRT and ONNX models in one pipeline must be rejected cleanly.
            inp = tf.keras.Input(shape=(2,), dtype=tf.float32)
            out = tf.keras.layers.Dense(2)(inp)
            (root / "m.tflite").write_bytes(tf.lite.TFLiteConverter.from_keras_model(tf.keras.Model(inp, out)).convert())
            mixed = Pipeline(
                TabularFeatures(("a", "b")),
                s1,
                LiteRTModel("m.tflite", inputs="s1_probs", outputs="logits", name="stage_tflite"),
                Classify("logits", ("neg", "pos")),
                name="Mixed", project_id="mixed-test", version="1", root=root,
                inputs=[Input("a", float, default=0.0), Input("b", float, default=1.0)],
                outputs=[Output.label("prediction")],
            )
            mixed_report = check_pipeline(mixed)
            self.assertFalse(mixed_report["compatible"])

    def test_detect_boxes_text_tokenize_and_audio_preprocess_pipelines(self):
        class TinyDetector(nn.Module):
            def forward(self, x):
                mean = x.mean() * 0.0
                return torch.tensor([[
                    [0.1, 0.1, 0.5, 0.5, 0.92, 0.0],
                    [0.12, 0.12, 0.52, 0.52, 0.70, 0.0],
                    [0.6, 0.6, 0.9, 0.9, 0.81, 1.0],
                ]], dtype=torch.float32) + mean

        class TinyTokenClassifier(nn.Module):
            def forward(self, ids, mask):
                score = (ids.to(torch.float32) * mask.to(torch.float32)).sum(dim=1, keepdim=True)
                return torch.cat([score * 0.1, score * -0.1 + 1.0], dim=1)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. DetectBoxes end-to-end
            Image.new("RGB", (8, 8), (10, 200, 30)).save(root / "img.png")
            torch.onnx.export(
                TinyDetector().eval(), torch.zeros(1, 3, 8, 8), str(root / "det.onnx"),
                input_names=["image"], output_names=["boxes_raw"], opset_version=17, dynamo=False,
            )
            det_pipe = Pipeline(
                ImagePreprocess("image", "pixels", size=(8, 8), layout="NCHW", scale=1 / 255.0),
                OnnxModel("det.onnx", inputs="pixels", outputs="boxes_raw"),
                DetectBoxes("boxes_raw", ("person", "bicycle"), score_threshold=0.5, iou_threshold=0.5, output="detections"),
                name="Tiny Detector", project_id="tiny-detector", version="1", root=root,
                inputs=[Input("image", "image")],
                outputs=[Output("detections", "boxes")],
                examples=[Example("ex", {"image": "img.png"}, {
                    "detections": [
                        {"label": "person", "score": 0.92, "box": [0.1, 0.1, 0.5, 0.5]},
                        {"label": "bicycle", "score": 0.81, "box": [0.6, 0.6, 0.9, 0.9]},
                    ]
                }, tolerance=1e-3)],
            )
            self.assertTrue(check_pipeline(det_pipe)["compatible"])
            self.assertTrue(det_pipe.check()[0]["passed"])
            self.assertIn("detect-boxes", [c["id"] for c in read_manifest(det_pipe.package(root / "det.aether"))["compatibility"]["capabilities"]])

            # 2. TextTokenize end-to-end
            torch.onnx.export(
                TinyTokenClassifier().eval(),
                (torch.zeros(1, 6, dtype=torch.int64), torch.ones(1, 6, dtype=torch.int64)),
                str(root / "tok.onnx"),
                input_names=["input_ids", "attention_mask"],
                output_names=["logits"],
                opset_version=17,
                dynamo=False,
            )
            vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "good": 4, "bad": 5}
            tok_pipe = Pipeline(
                TextTokenize("text", vocab, output="input_ids", mask_output="attention_mask", max_length=6, cls_id=2, sep_id=3),
                OnnxModel("tok.onnx", inputs={"input_ids": "input_ids", "attention_mask": "attention_mask"}, outputs="logits"),
                Classify("logits", ("positive", "negative"), softmax=True),
                name="Tiny NLP", project_id="tiny-nlp", version="1", root=root,
                inputs=[Input("text", str, default="good")],
                outputs=[Output.label("prediction")],
                examples=[Example("ex", {"text": "good"}, {"prediction": "positive"})],
            )
            self.assertTrue(check_pipeline(tok_pipe)["compatible"])
            self.assertTrue(tok_pipe.check()[0]["passed"])
            self.assertIn("text-tokenize", [c["id"] for c in read_manifest(tok_pipe.package(root / "tok.aether"))["compatibility"]["capabilities"]])

            # 3. AudioPreprocess + Input(..., "audio") end-to-end on LiteRT
            pcm = struct.pack("<" + "h" * 512, *[int(12000 * math.sin(2.0 * math.pi * 440.0 * n / 16000.0)) for n in range(512)])
            wav_bytes = (
                b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE"
                + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
                + b"data" + struct.pack("<I", len(pcm)) + pcm
            )
            (root / "tone.wav").write_bytes(wav_bytes)
            aud_in = tf.keras.Input(shape=(3, 8, 1), batch_size=1, dtype=tf.float32)
            aud_out = tf.keras.layers.Dense(2)(tf.keras.layers.GlobalAveragePooling2D()(aud_in))
            (root / "aud.tflite").write_bytes(tf.lite.TFLiteConverter.from_keras_model(tf.keras.Model(aud_in, aud_out)).convert())
            audio_pipe = Pipeline(
                AudioPreprocess("audio", "spec", sample_rate=16000, max_samples=512, frame_length=256, frame_step=128, n_mels=8, layout="NHWC"),
                LiteRTModel("aud.tflite", inputs="spec", outputs="logits"),
                Classify("logits", ("tone_a", "tone_b"), softmax=True),
                name="Tiny Audio", project_id="tiny-audio", version="1", root=root,
                inputs=[Input("audio", "audio")],
                outputs=[Output.label("prediction")],
                examples=[Example("tone", {"audio": "tone.wav"})],
            )
            self.assertTrue(check_pipeline(audio_pipe)["compatible"])
            aud_res = audio_pipe.run({"audio": root / "tone.wav"})
            self.assertIn(aud_res["outputs"]["prediction"], ("tone_a", "tone_b"))
            self.assertIn("audio-preprocess", [c["id"] for c in read_manifest(audio_pipe.package(root / "aud.aether"))["compatibility"]["capabilities"]])

    def test_cli_init_and_watch_helpers(self):
        with TemporaryDirectory() as tmp:
            project_dir = Path(tmp) / "starter_proj"
            buf = StringIO()
            with redirect_stdout(buf):
                self.assertEqual(main(["init", str(project_dir), "--runtime", "onnx", "--kind", "tabular"]), 0)
            self.assertTrue((project_dir / "train.py").is_file())
            self.assertTrue((project_dir / "app.py").is_file())
            self.assertTrue((project_dir / "README.md").is_file())
            onnx_app_text = (project_dir / "app.py").read_text(encoding="utf-8")
            self.assertIn("app = AppSpec(", onnx_app_text)
            compile((project_dir / "train.py").read_text(encoding="utf-8"), "train.py", "exec")
            compile(onnx_app_text, "app.py", "exec")

            # Refuses to overwrite existing template without --force.
            err_buf = StringIO()
            with redirect_stderr(err_buf):
                self.assertEqual(main(["init", str(project_dir)]), 1)
            self.assertEqual(main(["init", str(project_dir), "--runtime", "litert", "--kind", "image", "--force"]), 0)
            litert_app_text = (project_dir / "app.py").read_text(encoding="utf-8")
            self.assertIn("LiteRTModel", litert_app_text)
            self.assertIn("app = AppSpec(", litert_app_text)

            # Verify collect_watch_paths & serve(..., stop_event=...) early stop.
            watched = collect_watch_paths(project_dir / "app.py")
            self.assertIn((project_dir / "app.py").resolve(), watched)

            from skl2onnx.common.data_types import FloatTensorType
            reg = DecisionTreeRegressor(max_depth=1, random_state=0).fit([[1.0], [2.0]], [10.0, 20.0])
            step = OnnxModel.from_sklearn(
                reg, "watch.onnx", [("features", FloatTensorType([None, 1]))],
                root=project_dir, input="features", output="pred",
            )
            pipe = Pipeline(
                TabularFeatures(("x",)), step, ExtractScalar("pred", "y"),
                root=project_dir, inputs=[Input("x", float, default=1.0)], outputs=[Output("y", "score")],
            )
            watched_full = collect_watch_paths(project_dir / "app.py", pipe)
            self.assertIn((project_dir / "watch.onnx").resolve(), watched_full)
            bundle = pipe.package(project_dir / "watch.aether")
            stop = Event()
            stop.set()
            start_t = monotonic()
            with redirect_stdout(StringIO()):
                finished = serve(bundle, "127.0.0.1", 0, None, 30, stop_event=stop)
            self.assertFalse(finished)
            self.assertLess(monotonic() - start_t, 2.0)

    def test_app_spec_aliases_and_cli_loader(self):
        self.assertIs(Pipeline, AppSpec)
        self.assertIs(PipelineError, SpecError)
        self.assertIs(check_pipeline, check_spec)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec_app = root / "spec_app_var.py"
            spec_app.write_text(
                "from aether import AppSpec, Input, Output, TabularFeatures\n"
                "app = AppSpec(TabularFeatures(('x',)), inputs=[Input('x', float)], outputs=[Output('features', 'json')], name='AppVar')\n",
                encoding="utf-8",
            )
            self.assertEqual(_load_spec(spec_app).name, "AppVar")

            spec_var = root / "spec_named_spec.py"
            spec_var.write_text(
                "from aether import AppSpec, Input, Output, TabularFeatures\n"
                "spec = AppSpec(TabularFeatures(('x',)), inputs=[Input('x', float)], outputs=[Output('features', 'json')], name='SpecVar')\n",
                encoding="utf-8",
            )
            self.assertEqual(_load_spec(spec_var).name, "SpecVar")

            legacy_var = root / "spec_legacy_pipe.py"
            legacy_var.write_text(
                "from aether import Pipeline, Input, Output, TabularFeatures\n"
                "pipeline = Pipeline(TabularFeatures(('x',)), inputs=[Input('x', float)], outputs=[Output('features', 'json')], name='LegacyPipe')\n",
                encoding="utf-8",
            )
            self.assertEqual(_load_spec(legacy_var).name, "LegacyPipe")

            priority_var = root / "spec_priority.py"
            priority_var.write_text(
                "from aether import AppSpec, Pipeline, Input, Output, TabularFeatures\n"
                "pipeline = Pipeline(TabularFeatures(('x',)), inputs=[Input('x', float)], outputs=[Output('features', 'json')], name='Second')\n"
                "app = AppSpec(TabularFeatures(('x',)), inputs=[Input('x', float)], outputs=[Output('features', 'json')], name='First')\n",
                encoding="utf-8",
            )
            self.assertEqual(_load_spec(priority_var).name, "First")

            missing_var = root / "spec_missing.py"
            missing_var.write_text("value = 123\n", encoding="utf-8")
            with self.assertRaises(SpecError):
                _load_spec(missing_var)

            # Repeated reloads (aether serve --watch), stdlib names, and hyphenated filenames
            watch_spec = root / "watch_reload.py"
            watch_spec.write_text(
                "from aether import AppSpec, Input, Output, TabularFeatures\n"
                "app = AppSpec(TabularFeatures(('x',)), inputs=[Input('x', float)], outputs=[Output('features', 'json')], name='V1')\n",
                encoding="utf-8",
            )
            self.assertEqual(_load_spec(watch_spec).name, "V1")
            watch_spec.write_text(
                "from aether import AppSpec, Input, Output, TabularFeatures\n"
                "app = AppSpec(TabularFeatures(('x',)), inputs=[Input('x', float)], outputs=[Output('features', 'json')], name='V2')\n",
                encoding="utf-8",
            )
            self.assertEqual(_load_spec(watch_spec).name, "V2")

            stdlib_name = root / "json.py"
            stdlib_name.write_text(
                "from aether import AppSpec, Input, Output, TabularFeatures\n"
                "app = AppSpec(TabularFeatures(('x',)), inputs=[Input('x', float)], outputs=[Output('features', 'json')], name='JsonSpec')\n",
                encoding="utf-8",
            )
            self.assertEqual(_load_spec(stdlib_name).name, "JsonSpec")

            hyphen_name = root / "my-model.py"
            hyphen_name.write_text(
                "from aether import AppSpec, Input, Output, TabularFeatures\n"
                "app = AppSpec(TabularFeatures(('x',)), inputs=[Input('x', float)], outputs=[Output('features', 'json')], name='HyphenSpec')\n",
                encoding="utf-8",
            )
            self.assertEqual(_load_spec(hyphen_name).name, "HyphenSpec")

    def test_input_string_kind_aliases(self):
        self.assertEqual(Input("a", "float").kind, "number")
        self.assertEqual(Input("a", "float").manifest()["type"], "number")
        self.assertEqual(Input("a", "float", default=1.5).default, 1.5)
        self.assertEqual(Input("b", "int").kind, "integer")
        self.assertEqual(Input("c", "bool").kind, "toggle")
        self.assertEqual(Input("d", "str").kind, "text")
        with self.assertRaises(SpecError):
            Input("b", "int", default=True)

    def test_tabular_eval_regression_and_classification(self):
        from skl2onnx.common.data_types import FloatTensorType

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Regression ONNX model: y = 2*a + 3*b + 1
            X_reg = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
            y_reg = 2.0 * X_reg[:, 0] + 3.0 * X_reg[:, 1] + 1.0
            reg = LinearRegression().fit(X_reg, y_reg)
            reg_step = OnnxModel.from_sklearn(
                reg, "reg_eval.onnx", [("features", FloatTensorType([None, 2]))],
                root=root, inputs={"features": "features"}, outputs={"variable": "raw"},
            )
            reg_csv = root / "reg_test.csv"
            reg_csv.write_text(
                "\ufeffa,b,predicted_value\n"
                "1,0,3.0\n"
                "0,1,4.0\n"
                "2,2,12.0\n"
                "3,1,9.0\n"
                "1,1,7.0\n"
                "0,0,0.0\n"
                "bad,1,4.0\n",
                encoding="utf-8",
            )
            reg_app = AppSpec(
                TabularFeatures(("a", "b")),
                reg_step,
                ExtractScalar("raw", "predicted_value"),
                name="Eval Reg", project_id="eval-reg", version="1", root=root,
                inputs=[Input("a", "float"), Input("b", "float")],
                outputs=[Output("predicted_value", "score", label="Predicted")],
                eval_set="reg_test.csv",
            )
            reg_report = reg_app.evaluate()
            self.assertEqual(reg_report["rows_total"], 7)
            self.assertEqual(reg_report["rows_evaluated"], 6)
            self.assertEqual(reg_report["rows_failed"], 1)
            self.assertEqual(reg_report["errors"][0]["row"], 7)
            m_reg = reg_report["metrics"]["predicted_value"]
            self.assertEqual(m_reg["task"], "regression")
            self.assertAlmostEqual(m_reg["mae"], (0 + 0 + 1 + 1 + 1 + 1) / 6.0, places=5)
            self.assertIsNotNone(m_reg["r2"])
            self.assertEqual(len(m_reg["worst"]), 5)
            self.assertGreater(reg_report["latency"]["throughput_rps"], 0.0)

            # Packaging bundles the CSV; spec without eval_set omits eval_set from manifest.
            reg_bundle = reg_app.package(root / "eval_reg.aether")
            manifest = read_manifest(reg_bundle)
            self.assertEqual(manifest["eval_set"], {"format": "csv", "asset": "assets/reg_test.csv"})
            _, bundle_report = check_bundle(reg_bundle)
            self.assertTrue(bundle_report["compatible"])

            no_eval_app = AppSpec(
                TabularFeatures(("a", "b")),
                reg_step,
                ExtractScalar("raw", "predicted_value"),
                name="No Eval", project_id="no-eval", version="1", root=root,
                inputs=[Input("a", "float"), Input("b", "float")],
                outputs=[Output("predicted_value", "score")],
            )
            no_eval_manifest = read_manifest(no_eval_app.package(root / "no_eval.aether"))
            self.assertNotIn("eval_set", no_eval_manifest)

            # Constant target -> r2 is None (not NaN)
            const_csv = root / "const_reg.csv"
            const_csv.write_text("a,b,predicted_value\n0,0,5.0\n1,1,5.0\n", encoding="utf-8")
            const_report = reg_app.evaluate(const_csv)
            self.assertIsNone(const_report["metrics"]["predicted_value"]["r2"])
            json.dumps(const_report, allow_nan=False)

            # Pandas-style integral float strings ('2.0'), '1.0'/'0.0' bools, case-insensitive headers & --target price
            pandas_csv = root / "house_like.csv"
            pandas_csv.write_text("A,B,bedrooms,flag,price\n1.0,2.0,2.0,1.0,9.0\n0.0,1.0,5.0,0.0,4.0\n", encoding="utf-8")
            int_app_file = root / "eval_int_pandas_spec.py"
            int_app_file.write_text(
                "from pathlib import Path\n"
                "from aether import AppSpec, ExtractScalar, Input, OnnxModel, Output, TabularFeatures\n"
                "app = AppSpec(\n"
                "    TabularFeatures(('a', 'b')),\n"
                "    OnnxModel('reg_eval.onnx', inputs={'features': 'features'}, outputs={'variable': 'raw'}),\n"
                "    ExtractScalar('raw', 'estimated_price'),\n"
                "    name='Pandas Compat', project_id='pandas-compat', version='1',\n"
                "    root=Path(__file__).resolve().parent,\n"
                "    inputs=[Input('a', 'float'), Input('b', 'float'), Input('bedrooms', 'int'), Input('flag', 'bool')],\n"
                "    outputs=[Output('estimated_price', 'score', label='Estimated Market Value')],\n"
                ")\n",
                encoding="utf-8",
            )
            int_app = _load_spec(int_app_file)
            # Without targets mapping, actionable error mentions unmatched 'price' and --target
            with self.assertRaises(SpecError) as ctx:
                int_app.evaluate(pandas_csv)
            self.assertIn("price", str(ctx.exception))
            self.assertIn("--target", str(ctx.exception))

            pandas_report = int_app.evaluate(pandas_csv, targets="price")
            self.assertEqual(pandas_report["rows_evaluated"], 2)
            self.assertEqual(pandas_report["rows_failed"], 0)
            self.assertAlmostEqual(pandas_report["metrics"]["estimated_price"]["mae"], 0.0, places=5)

            cli_pandas_file = root / "eval_int_pandas_cli.py"
            cli_pandas_file.write_text(int_app_file.read_text(encoding="utf-8"), encoding="utf-8")
            cli_pandas_out = StringIO()
            with redirect_stdout(cli_pandas_out):
                self.assertEqual(main(["eval", str(cli_pandas_file), str(pandas_csv), "--target", "price", "--json"]), 0)
            self.assertEqual(json.loads(cli_pandas_out.getvalue())["rows_evaluated"], 2)

            # Non-integral float in int column still rejected cleanly in row errors
            bad_int_csv = root / "bad_int.csv"
            bad_int_csv.write_text("a,b,bedrooms,flag,price\n1,2,2.5,true,9\n", encoding="utf-8")
            bad_int_rep = int_app.evaluate(bad_int_csv, targets="price")
            self.assertEqual(bad_int_rep["rows_evaluated"], 0)
            self.assertEqual(bad_int_rep["rows_failed"], 1)

            # Missing required column / missing output column errors
            missing_in = root / "missing_in.csv"
            missing_in.write_text("a,predicted_value\n1,2\n", encoding="utf-8")
            with self.assertRaises(SpecError):
                reg_app.evaluate(missing_in)
            missing_out = root / "missing_out.csv"
            missing_out.write_text("a,b\n1,2\n", encoding="utf-8")
            with self.assertRaises(SpecError):
                reg_app.evaluate(missing_out)

            # 2. Classification ONNX + CLI `aether eval` test
            clf = LogisticRegression().fit([[0.0, 0.0], [0.1, 0.1], [3.0, 3.0], [3.1, 3.2]], [0, 0, 1, 1])
            OnnxModel.from_sklearn(
                clf, "clf_eval.onnx", [("features", FloatTensorType([None, 2]))],
                root=root, inputs={"features": "features"}, outputs={"probabilities": "probs"},
            )
            clf_csv = root / "clf_test.csv"
            clf_csv.write_text(
                "a,b,flag,prediction\n"
                "0.0,0.0,true,no\n"
                "0.1,0.1,false,no\n"
                "3.0,3.0,yes,yes\n"
                "3.2,3.1,no,no\n",  # intentional wrong label -> 3/4 accuracy
                encoding="utf-8",
            )
            clf_app_file = root / "eval_clf_unique_spec.py"
            clf_app_file.write_text(
                "from pathlib import Path\n"
                "from aether import AppSpec, Classify, Input, OnnxModel, Output, TabularFeatures\n"
                "app = AppSpec(\n"
                "    TabularFeatures(('a', 'b')),\n"
                "    OnnxModel('clf_eval.onnx', inputs={'features': 'features'}, outputs={'probabilities': 'probs'}),\n"
                "    Classify('probs', ('no', 'yes'), scores_output='scores'),\n"
                "    name='Eval Clf', project_id='eval-clf', version='1',\n"
                "    root=Path(__file__).resolve().parent,\n"
                "    inputs=[Input('a', 'float'), Input('b', 'float'), Input('flag', 'bool', default=True)],\n"
                "    outputs=[Output.label('prediction'), Output('scores', 'scores')],\n"
                "    eval_set='clf_test.csv',\n"
                ")\n",
                encoding="utf-8",
            )
            clf_app = _load_spec(clf_app_file)
            clf_report = clf_app.evaluate()
            m_clf = clf_report["metrics"]["prediction"]
            self.assertEqual(m_clf["task"], "classification")
            self.assertEqual(m_clf["correct"], 3)
            self.assertEqual(m_clf["count"], 4)
            self.assertAlmostEqual(m_clf["accuracy"], 0.75, places=6)
            self.assertEqual(m_clf["worst"][0]["row"], 4)
            self.assertIn("confidence", m_clf["worst"][0])
            self.assertEqual(m_clf["confusion"], [[2, 1], [0, 1]])

            # CLI check with JSON and -o output
            cli_app_file = root / "eval_clf_cli_spec.py"
            cli_app_file.write_text(clf_app_file.read_text(encoding="utf-8"), encoding="utf-8")
            out_json = root / "eval_out.json"
            cli_stdout = StringIO()
            with redirect_stdout(cli_stdout):
                exit_code = main(["eval", str(cli_app_file), "--json", "-o", str(out_json)])
            self.assertEqual(exit_code, 0)
            parsed_cli = json.loads(cli_stdout.getvalue())
            self.assertEqual(parsed_cli["metrics"]["prediction"]["correct"], 3)
            self.assertTrue(out_json.is_file())
            parsed_file = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed_file["rows_evaluated"], 4)

            # Reject eval_set on image AppSpec
            (root / "dummy.png").write_bytes(b"")
            with self.assertRaises(SpecError):
                AppSpec(
                    ImagePreprocess("image", "pixels", size=(8, 8)),
                    LiteRTModel("tiny.tflite", "pixels", "logits"),
                    inputs=[Input("image", "image")],
                    outputs=[Output("logits", "scores")],
                    root=root,
                    eval_set="reg_test.csv",
                )

    def test_eval_bundle_media_zip_multiline_nan_version_and_diff(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Version exposure and CLI --version
            self.assertTrue(__version__)
            ver_out = StringIO()
            with redirect_stdout(ver_out), self.assertRaises(SystemExit) as sys_exit:
                main(["--version"])
            self.assertEqual(sys_exit.exception.code, 0)
            self.assertIn(__version__, ver_out.getvalue())

            # 2. Multiline quoted CSV cell + per-row NaN resilience
            class NaNOnNegative(nn.Module):
                def forward(self, x):
                    neg = (x[:, 0:1] < 0).to(torch.float32)
                    nan_val = torch.log(torch.clamp(1.0 - neg * 2.0, min=-1.0))
                    return torch.where(neg > 0.5, nan_val, x[:, 0:1] * 2.0 + 1.0)

            nan_onnx = root / "nan_reg.onnx"
            torch.onnx.export(
                NaNOnNegative().eval(),
                torch.zeros(1, 1),
                str(nan_onnx),
                input_names=["features"],
                output_names=["pred"],
                opset_version=17,
                dynamo=False,
            )
            ml_csv = root / "multiline.csv"
            ml_csv.write_text(
                'x,note,y\n'
                '2.0,"line one\nline two",5.0\n'
                '-1.0,"produces\nNaN",0.0\n'
                '3.0,"clean row",7.0\n',
                encoding="utf-8",
            )
            ml_app = AppSpec(
                TabularFeatures(("x",)),
                OnnxModel("nan_reg.onnx", inputs={"features": "features"}, outputs={"pred": "raw"}),
                ExtractScalar("raw", "y"),
                name="Multiline Eval", project_id="ml-eval", version="1", root=root,
                inputs=[Input("x", "float"), Input("note", "str", required=False, default="")],
                outputs=[Output("y", "score")],
                eval_set="multiline.csv",
            )
            ml_report = ml_app.evaluate()
            self.assertEqual(ml_report["rows_total"], 3)
            self.assertEqual(ml_report["rows_evaluated"], 2)
            self.assertEqual(ml_report["rows_failed"], 1)
            self.assertEqual(ml_report["errors"][0]["row"], 2)
            self.assertAlmostEqual(ml_report["metrics"]["y"]["mae"], 0.0, places=5)

            # 3. `aether eval` directly on a packaged .aether bundle
            bundle_path = ml_app.package(root / "ml_eval.aether")
            bundle_out = StringIO()
            with redirect_stdout(bundle_out):
                self.assertEqual(main(["eval", str(bundle_path), "--json"]), 0)
            bundle_rep = json.loads(bundle_out.getvalue())
            self.assertEqual(bundle_rep["rows_evaluated"], 2)
            self.assertAlmostEqual(bundle_rep["metrics"]["y"]["mae"], 0.0, places=5)

            # 4. Media ZIP evaluation (manifest.csv + PNG images)
            class ImgColorNet(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.head = nn.Linear(3, 2)
                    with torch.no_grad():
                        self.head.weight.copy_(torch.tensor([[3.0, -2.0, -2.0], [-2.0, 3.0, -2.0]]))
                        self.head.bias.zero_()

                def forward(self, x):
                    return self.head(x.mean(dim=(2, 3)))

            img_onnx = root / "tiny_img.onnx"
            torch.onnx.export(
                ImgColorNet().eval(),
                torch.zeros(1, 3, 8, 8),
                str(img_onnx),
                input_names=["image"],
                output_names=["logits"],
                opset_version=17,
                dynamo=False,
            )
            img_spec = AppSpec(
                ImagePreprocess("image", "pixels", size=(8, 8), layout="NCHW", scale=1 / 255.0),
                OnnxModel("tiny_img.onnx", inputs="pixels", outputs="logits"),
                Classify("logits", ("red", "green"), scores_output="scores", softmax=True),
                name="Image Eval", project_id="img-eval", version="1", root=root,
                inputs=[Input("image", "image")],
                outputs=[Output.label("prediction"), Output("scores", "scores")],
            )
            red_png = root / "r.png"
            green_png = root / "g.png"
            Image.new("RGB", (8, 8), (220, 20, 20)).save(red_png)
            Image.new("RGB", (8, 8), (20, 220, 20)).save(green_png)
            zip_path = root / "img_test.zip"
            with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as zf:
                zf.writestr("manifest.csv", "image,prediction\nr.png,red\ng.png,green\n")
                zf.write(red_png, "r.png")
                zf.write(green_png, "g.png")
            img_report = img_spec.evaluate(zip_path)
            self.assertEqual(img_report["rows_evaluated"], 2)
            self.assertEqual(img_report["rows_failed"], 0)
            self.assertAlmostEqual(img_report["metrics"]["prediction"]["accuracy"], 1.0, places=6)

            # 5. Desktop-vs-Phone comparison via compare_reports and `aether diff`
            phone_export = {
                "schema_version": 2,
                "run_id": "12345678-1234-1234-1234-1234567890ab",
                "project": {"id": "ml-eval", "name": "Multiline Eval", "version": "1", "content_sha256": "abc"},
                "device": {"model": "TECNO KM4k", "chip": "MediaTek MT6769", "app_version": "0.8.5"},
                "memory": {"rss_after_mb": 140, "rss_peak_mb": 148, "rss_delta_mb": 20},
                "evaluation": {
                    "source": "multiline.csv",
                    "rows_total": 3,
                    "rows_evaluated": 2,
                    "rows_failed": 1,
                    "latency": {"median_ms": 1.2, "p95_ms": 2.4, "min_ms": 0.9, "max_ms": 3.0, "mean_ms": 1.3, "total_ms": 2.6, "throughput_rps": 833.3},
                    "metrics": {
                        "y": {
                            "task": "regression", "count": 2, "mae": 0.05, "rmse": 0.06, "r2": 0.99, "max_error": 0.08, "mean_bias": 0.02, "worst": [],
                        }
                    },
                },
            }
            diff_res = compare_reports(ml_report, phone_export, baseline_label="Laptop", candidate_label="Phone")
            self.assertEqual(diff_res["kind"], "evaluation")
            self.assertAlmostEqual(diff_res["metrics"]["y"]["delta"]["mae"], 0.05, places=6)

            desk_json = root / "desktop_eval.json"
            phone_json = root / "phone_eval.json"
            desk_json.write_text(json.dumps(ml_report), encoding="utf-8")
            phone_json.write_text(json.dumps(phone_export), encoding="utf-8")
            diff_out = StringIO()
            with redirect_stdout(diff_out):
                self.assertEqual(main(["diff", str(desk_json), str(phone_json), "--json"]), 0)
            parsed_diff = json.loads(diff_out.getvalue())
            self.assertEqual(parsed_diff["candidate"]["device"]["model"], "TECNO KM4k")
            self.assertAlmostEqual(parsed_diff["metrics"]["y"]["delta"]["mae"], 0.05, places=6)

    def test_standalone_apk_export_axml_stripping_and_v2_signing(self):
        import os
        import subprocess
        import zipfile
        from sklearn.linear_model import Ridge
        from skl2onnx.common.data_types import FloatTensorType
        from aether.cli import main as cli_main
        from aether.apk_export import (
            export_standalone_apk,
            patch_axml,
            sanitize_app_id,
            validate_app_id,
        )

        self.assertEqual(sanitize_app_id("house_price"), "dev.aether.app.house_price")
        self.assertTrue(sanitize_app_id("99-bad!").startswith("dev.aether.app.m_99_bad_"))
        with self.assertRaises(SpecError):
            validate_app_id("dev.aether.mobile")
        with self.assertRaises(SpecError):
            validate_app_id("bad")

        patched16 = patch_axml(
            self._build_axml(["AetherML", "dev.aether.mobile", "aether"], utf8=False),
            {"AetherML": "Custom Predictor", "dev.aether.mobile": "dev.aether.app.custom", "aether": "aether-abcd"},
        )
        self.assertIn("Custom Predictor", patched16.decode("utf-16-le", errors="ignore"))
        patched8 = patch_axml(
            self._build_axml(["AetherML", "dev.aether.mobile"], utf8=True),
            {"AetherML": "Custom 8", "dev.aether.mobile": "dev.aether.app.custom8"},
        )
        self.assertIn(b"Custom 8", patched8)

        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            reg = Ridge().fit([[1.0, 2.0], [3.0, 4.0]], [10.0, 20.0])
            step = OnnxModel.from_sklearn(
                reg, "reg.onnx", [("features", FloatTensorType([None, 2]))],
                root=work, inputs={"features": "features"}, outputs={"variable": "pred"},
            )
            pipe = Pipeline(
                TabularFeatures(("x", "y")),
                step,
                ExtractScalar("pred", "y_hat"),
                name="Unit Price",
                project_id="unit-price",
                version="1",
                root=work,
                inputs=[Input("x", float, default=1.0), Input("y", float, default=2.0)],
                outputs=[Output("y_hat", "text")],
            )
            bundle = pipe.package(work / "unit.aether")

            # Synthetic template APK containing both ONNX and LiteRT native libs plus old signatures
            template_apk = work / "template.apk"
            with zipfile.ZipFile(template_apk, "w") as zf:
                zf.writestr("META-INF/CERT.SF", "old-sig")
                zf.writestr("META-INF/CERT.RSA", b"old-rsa")
                zf.writestr("AndroidManifest.xml", self._build_axml(["AetherML", "dev.aether.mobile", "aether"], utf8=False))
                info_res = zipfile.ZipInfo("resources.arsc")
                info_res.compress_type = zipfile.ZIP_STORED
                zf.writestr(info_res, b"\x02\x00\x0c\x00\x01\x02\x03\x04")
                for lib_name in (
                    "lib/arm64-v8a/libonnxruntime.so",
                    "lib/arm64-v8a/libonnxruntime4j_jni.so",
                    "lib/arm64-v8a/libtensorflowlite_jni.so",
                ):
                    zi = zipfile.ZipInfo(lib_name)
                    zi.compress_type = zipfile.ZIP_STORED
                    zf.writestr(zi, b"\x7fELF" + b"\x00" * 16)
                zf.writestr("classes.dex", b"dex\n039\x00")

            out_apk = work / "unit-standalone.apk"
            summary = export_standalone_apk(
                bundle,
                out_apk,
                app_name="House Share",
                template_apk=template_apk,
                show_dev_tools=True,
            )
            self.assertEqual(summary["runtime"], "onnx")
            self.assertEqual(summary["app_name"], "House Share")
            self.assertTrue(summary["app_id"].startswith("dev.aether.app.unit_price_"))
            self.assertIn(b"APK Sig Block 42", out_apk.read_bytes())

            with zipfile.ZipFile(out_apk, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("lib/arm64-v8a/libonnxruntime.so", names)
                self.assertIn("lib/arm64-v8a/libonnxruntime4j_jni.so", names)
                self.assertNotIn("lib/arm64-v8a/libtensorflowlite_jni.so", names)
                self.assertNotIn("META-INF/CERT.SF", names)
                self.assertNotIn("META-INF/CERT.RSA", names)
                self.assertIn("assets/standalone/project.aether", names)
                self.assertIn("assets/standalone/config.json", names)
                cfg = json.loads(zf.read("assets/standalone/config.json").decode("utf-8"))
                self.assertEqual(cfg["mode"], "standalone")
                self.assertEqual(cfg["app_name"], "House Share")
                self.assertTrue(cfg["show_dev_tools"])
                self.assertEqual(zf.getinfo("assets/standalone/project.aether").compress_type, zipfile.ZIP_STORED)

            apksigner = Path(r"C:\Users\Admin\AppData\Local\AetherPhase0\sdk\build-tools\35.0.0\apksigner.bat")
            if apksigner.is_file():
                apksigner_env = os.environ.copy()
                apksigner_env.setdefault("JAVA_HOME", r"C:\Users\Admin\AppData\Local\AetherPhase0\jdk-17.0.21.1+2")
                subprocess.run(
                    [str(apksigner), "verify", "--verbose", "--min-sdk-version", "24", str(out_apk)],
                    env=apksigner_env,
                    check=True,
                )

            # Verify CLI export-apk invocation
            cli_out = work / "cli.apk"
            rc = cli_main([
                "export-apk", str(bundle),
                "-o", str(cli_out),
                "--template", str(template_apk),
                "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(cli_out.is_file())

    @staticmethod
    def _build_axml(items, utf8=False):
        body = bytearray()
        offs = []
        for s in items:
            offs.append(len(body))
            if utf8:
                raw = s.encode("utf-8")
                body.extend((len(s), len(raw)))
                body.extend(raw + b"\x00")
            else:
                raw = s.encode("utf-16-le")
                body.extend(struct.pack("<H", len(s)))
                body.extend(raw + b"\x00\x00")
        while len(body) % 4:
            body.append(0)
        strings_start = 28 + 4 * len(items)
        sp_size = strings_start + len(body)
        trailing = b"\x00\x01\x08\x00\x08\x00\x00\x00"
        total = 8 + sp_size + len(trailing)
        out = bytearray()
        out.extend(struct.pack("<HHI", 0x0003, 8, total))
        out.extend(struct.pack("<HHIIIIII", 0x0001, 28, sp_size, len(items), 0, (1 << 8) if utf8 else 0, strings_start, 0))
        for o in offs:
            out.extend(struct.pack("<I", o))
        out.extend(body)
        out.extend(trailing)
        return bytes(out)

    def test_standalone_apk_custom_icon_and_accent_color(self):
        import io
        import os
        import subprocess
        import zipfile
        from contextlib import redirect_stderr
        from PIL import Image
        from skl2onnx.common.data_types import FloatTensorType
        from sklearn.linear_model import Ridge
        from aether.apk_export import export_standalone_apk, normalize_hex_color
        from aether.cli import main as cli_main
        from aether.schema import SpecError

        self.assertEqual(normalize_hex_color("0f766e"), "#0F766E")
        self.assertEqual(normalize_hex_color(" #c2451a "), "#C2451A")
        for bad in ("", "#12345", "#GGGGGG", "not-hex"):
            with self.assertRaises(SpecError):
                normalize_hex_color(bad)

        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            reg = Ridge().fit([[0.0, 1.0], [2.0, 3.0]], [5.0, 15.0])
            step = OnnxModel.from_sklearn(
                reg, "ridge.onnx", [("features", FloatTensorType([None, 2]))],
                root=work, inputs={"features": "features"}, outputs={"variable": "pred"},
            )
            pipe = AppSpec(
                TabularFeatures(("x", "y")),
                step,
                ExtractScalar("pred", "y_hat"),
                name="Breast Risk Demo",
                project_id="breast-risk-demo",
                version="1.0",
                root=work,
                inputs=[Input("x", float, default=1.0), Input("y", float, default=2.0)],
                outputs=[Output("y_hat", "text")],
            )
            bundle = pipe.package(work / "demo.aether")

            canonical_entries = [
                ("res/drawable-nodpi-v4/ic_launcher_foreground.png", (432, 432)),
                ("res/drawable-nodpi-v4/ic_launcher_background.png", (432, 432)),
                ("res/mipmap-mdpi-v4/ic_launcher.png", (48, 48)),
                ("res/mipmap-mdpi-v4/ic_launcher_round.png", (48, 48)),
                ("res/mipmap-hdpi-v4/ic_launcher.png", (72, 72)),
                ("res/mipmap-hdpi-v4/ic_launcher_round.png", (72, 72)),
                ("res/mipmap-xhdpi-v4/ic_launcher.png", (96, 96)),
                ("res/mipmap-xhdpi-v4/ic_launcher_round.png", (96, 96)),
                ("res/mipmap-xxhdpi-v4/ic_launcher.png", (144, 144)),
                ("res/mipmap-xxhdpi-v4/ic_launcher_round.png", (144, 144)),
                ("res/mipmap-xxxhdpi-v4/ic_launcher.png", (192, 192)),
                ("res/mipmap-xxxhdpi-v4/ic_launcher_round.png", (192, 192)),
            ]

            template_apk = work / "template_with_icons.apk"
            dummy_png = io.BytesIO()
            Image.new("RGBA", (8, 8), (1, 2, 3, 255)).save(dummy_png, format="PNG")
            with zipfile.ZipFile(template_apk, "w") as zf:
                zf.writestr("META-INF/CERT.SF", "old-sig")
                zf.writestr("META-INF/CERT.RSA", b"old-rsa")
                zf.writestr("AndroidManifest.xml", self._build_axml(["AetherML", "dev.aether.mobile", "aether"], utf8=False))
                info_res = zipfile.ZipInfo("resources.arsc")
                info_res.compress_type = zipfile.ZIP_STORED
                zf.writestr(info_res, b"\x02\x00\x0c\x00\x01\x02\x03\x04")
                zi_lib = zipfile.ZipInfo("lib/arm64-v8a/libonnxruntime.so")
                zi_lib.compress_type = zipfile.ZIP_STORED
                zf.writestr(zi_lib, b"\x7fELF" + b"\x00" * 16)
                zf.writestr("classes.dex", b"dex\n039\x00")
                for icon_entry, _ in canonical_entries:
                    zi_icon = zipfile.ZipInfo(icon_entry)
                    zi_icon.compress_type = zipfile.ZIP_STORED
                    zf.writestr(zi_icon, dummy_png.getvalue())

            opaque_icon = work / "opaque_icon.png"
            Image.new("RGB", (320, 200), (20, 140, 200)).save(opaque_icon, format="PNG")

            trans_icon = work / "transparent_icon.png"
            trans_img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
            for py in range(64, 192):
                for px in range(64, 192):
                    trans_img.putpixel((px, py), (240, 240, 240, 255))
            trans_img.save(trans_icon, format="PNG")

            # 1. Transparent icon + custom accent color via CLI
            out_trans = work / "branded-trans.apk"
            rc = cli_main([
                "export-apk", str(bundle),
                "-o", str(out_trans),
                "--template", str(template_apk),
                "--icon", str(trans_icon),
                "--accent-color", "#0f766e",
                "--json",
            ])
            self.assertEqual(rc, 0)
            with zipfile.ZipFile(out_trans, "r") as zf:
                cfg = json.loads(zf.read("assets/standalone/config.json").decode("utf-8"))
                self.assertEqual(cfg["accent_color"], "#0F766E")
                self.assertEqual(cfg["icon_asset"], "standalone/icon.png")
                self.assertEqual(zf.getinfo("assets/standalone/icon.png").compress_type, zipfile.ZIP_STORED)
                with Image.open(io.BytesIO(zf.read("assets/standalone/icon.png"))) as hdr_img:
                    self.assertEqual(hdr_img.size, (192, 192))
                for entry_name, expected_size in canonical_entries:
                    self.assertEqual(zf.getinfo(entry_name).compress_type, zipfile.ZIP_STORED)
                    with Image.open(io.BytesIO(zf.read(entry_name))) as icon_img:
                        self.assertEqual(icon_img.size, expected_size)

            # 2. Opaque non-square icon via export_standalone_apk + apksigner verify
            out_opaque = work / "branded-opaque.apk"
            summary = export_standalone_apk(
                bundle,
                out_opaque,
                template_apk=template_apk,
                icon_path=opaque_icon,
                accent_color="#C2451A",
            )
            self.assertEqual(summary["accent_color"], "#C2451A")
            self.assertTrue(summary["custom_icon"])
            self.assertEqual(summary["launcher_icons_replaced"], 12)

            apksigner = Path(r"C:\Users\Admin\AppData\Local\AetherPhase0\sdk\build-tools\35.0.0\apksigner.bat")
            if apksigner.is_file():
                apksigner_env = os.environ.copy()
                apksigner_env.setdefault("JAVA_HOME", r"C:\Users\Admin\AppData\Local\AetherPhase0\jdk-17.0.21.1+2")
                subprocess.run(
                    [str(apksigner), "verify", "--verbose", "--min-sdk-version", "24", str(out_opaque)],
                    env=apksigner_env,
                    check=True,
                )

            # 3. Invalid --accent-color and missing --icon fail cleanly
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc_bad_hex = cli_main([
                    "export-apk", str(bundle),
                    "--template", str(template_apk),
                    "--accent-color", "xyz",
                ])
            self.assertEqual(rc_bad_hex, 1)

            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc_missing_icon = cli_main([
                    "export-apk", str(bundle),
                    "--template", str(template_apk),
                    "--icon", str(work / "does_not_exist.png"),
                ])
            self.assertEqual(rc_missing_icon, 1)

    def test_verify_apk_v2_signature_and_cert_pin(self):
        from aether.apk_export import (
            PUBLISHER_CERT_SHA256,
            TEMPLATE_RELEASE_URLS,
            _AlignedZipWriter,
            load_or_create_signing_identity,
            sign_apk_v2,
            verify_apk_v2_signature,
        )
        import hashlib

        # Ensure versioned download URLs never silently fall back to mutable /releases/latest/
        self.assertTrue(TEMPLATE_RELEASE_URLS)
        for url in TEMPLATE_RELEASE_URLS:
            self.assertNotIn("/releases/latest/", url)

        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            unsigned = work / "unsigned.apk"
            signed = work / "signed.apk"
            writer = _AlignedZipWriter(unsigned)
            writer.add_deflated_bytes("AndroidManifest.xml", self._build_axml(["AetherML", "dev.aether.mobile"]))
            writer.add_stored_bytes("resources.arsc", b"\x02\x00\x0c\x00\x01\x02\x03\x04", 4)
            cd_off, eocd_off, total = writer.finish()

            from unittest.mock import patch

            with patch("pathlib.Path.home", return_value=work):
                priv, cert_der, spki_der = load_or_create_signing_identity()
            sign_apk_v2(unsigned, cd_off, eocd_off, total, signed, priv, cert_der, spki_der)
            expected_pin = hashlib.sha256(cert_der).hexdigest()

            # Valid signature & matching pin succeeds
            self.assertEqual(verify_apk_v2_signature(signed, expected_pin), expected_pin)

            # Wrong certificate pin rejected
            with self.assertRaisesRegex(SpecError, "fingerprint mismatch"):
                verify_apk_v2_signature(signed, "0" * 64)

            # Tampering a byte in Section 1 fails content digest check
            tampered = work / "tampered.apk"
            raw = bytearray(signed.read_bytes())
            raw[10] ^= 0xFF
            tampered.write_bytes(bytes(raw))
            with self.assertRaisesRegex(SpecError, "digest mismatch|Invalid|Corrupt|missing"):
                verify_apk_v2_signature(tampered, expected_pin)

            # Unsigned APK rejected
            with self.assertRaisesRegex(SpecError, "missing"):
                verify_apk_v2_signature(unsigned, expected_pin)

        # If a local release APK is present, verify it against the pinned publisher certificate
        repo_release = Path(__file__).resolve().parents[1] / "android/build/outputs/apk/release/AetherML-release.apk"
        if repo_release.is_file():
            self.assertEqual(
                verify_apk_v2_signature(repo_release, PUBLISHER_CERT_SHA256),
                PUBLISHER_CERT_SHA256,
            )

    def test_cli_broken_pipe_preview_error_and_diff_median_label(self):
        from contextlib import redirect_stderr
        import io
        from unittest.mock import patch
        from aether.cli import main as cli_main
        from aether.diff import compare_reports, format_diff_report
        from aether.preview import _PreviewServer

        with patch("aether.cli.print", side_effect=BrokenPipeError("broken")):
            rc = cli_main(["capabilities"])
        self.assertEqual(rc, 0)

        err_buf = io.StringIO()
        try:
            raise ConnectionResetError(10054, "Connection reset by peer")
        except ConnectionResetError:
            with redirect_stderr(err_buf):
                _PreviewServer.handle_error(object(), object(), ("192.168.1.50", 54321))
        err_text = err_buf.getvalue()
        self.assertIn("ConnectionResetError", err_text)
        self.assertNotIn("Traceback", err_text)

        base_bench = {
            "project": {"id": "p", "name": "Demo", "version": "1", "content_sha256": "abc"},
            "benchmark": {"median_ms": 20.0, "p95_ms": 33.0, "min_ms": 18.0, "max_ms": 35.0, "mean_ms": 21.0},
            "outputs": {"y": 1.0},
        }
        cand_bench = {
            "project": {"id": "p", "name": "Demo", "version": "1", "content_sha256": "abc"},
            "benchmark": {"median_ms": 10.0, "p95_ms": 32.54, "min_ms": 9.0, "max_ms": 34.0, "mean_ms": 11.0},
            "outputs": {"y": 1.0},
        }
        rendered = format_diff_report(compare_reports(base_bench, cand_bench))
        self.assertIn("(median 2.00x speedup)", rendered)

    def test_bundled_house_price_example_checks_and_evaluates(self):
        from aether.cli import _load_spec
        from aether.targets import check_spec

        root = Path(__file__).resolve().parents[1]
        app_spec = _load_spec(root / "examples/house_price/app.py")
        report = check_spec(app_spec)
        self.assertTrue(report["compatible"])
        self.assertEqual(report["runtime"]["id"], "onnx")

        checks = app_spec.check()
        self.assertEqual(len(checks), 3)
        self.assertTrue(all(item["passed"] for item in checks))

        eval_report = app_spec.evaluate()
        self.assertEqual(eval_report["rows_evaluated"], 908)
        self.assertEqual(eval_report["rows_failed"], 0)
        self.assertGreater(eval_report["metrics"]["price"]["r2"], 0.80)

    def test_example_tolerance_separates_abs_and_rel(self):
        from aether import Example
        from aether.pipeline import _match

        with self.assertRaises(SpecError):
            Example("too-loose", {"x": 1.0}, {"y": 500000.0}, tolerance=5.0)

        ex_abs = Example("abs-only", {"x": 1.0}, {"y": 500000.0}, abs_tol=5.0)
        rel_tol, abs_tol = ex_abs.resolved_tolerances()
        self.assertEqual(rel_tol, 0.0)
        self.assertEqual(abs_tol, 5.0)
        self.assertTrue(_match({"y": 500004.5}, {"y": 500000.0}, ex_abs.tolerance, rel_tol=rel_tol, abs_tol=abs_tol))
        self.assertFalse(_match({"y": 0.0}, {"y": 500000.0}, ex_abs.tolerance, rel_tol=rel_tol, abs_tol=abs_tol))
        self.assertFalse(_match({"y": 500010.0}, {"y": 500000.0}, ex_abs.tolerance, rel_tol=rel_tol, abs_tol=abs_tol))

    def test_check_reports_distinct_error_details_for_missing_syntax_and_missing_app(self):
        from contextlib import redirect_stdout
        import io
        from aether.cli import main as cli_main

        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            missing = work / "does_not_exist.py"
            bad_syntax = work / "bad_syntax_spec.py"
            bad_syntax.write_text("from aether import AppSpec\napp = AppSpec(\n", encoding="utf-8")
            missing_app = work / "missing_app_spec.py"
            missing_app.write_text("x = 42\n", encoding="utf-8")

            reports = []
            for path in (missing, bad_syntax, missing_app):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli_main(["check", str(path), "--json"])
                self.assertEqual(rc, 1)
                reports.append(json.loads(buf.getvalue()))

            details = [r["findings"][0].get("detail", "") for r in reports]
            self.assertEqual(len(set(details)), 3)
            self.assertIn("SpecError", details[0])
            self.assertIn("SyntaxError", details[1])
            self.assertIn("line 2", details[1])
            self.assertIn("AppSpec", details[2])

            human_buf = io.StringIO()
            with redirect_stdout(human_buf):
                rc = cli_main(["check", str(bad_syntax)])
            self.assertEqual(rc, 1)
            self.assertIn("Detail: SyntaxError:", human_buf.getvalue())
