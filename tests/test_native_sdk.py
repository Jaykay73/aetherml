"""Comprehensive host tests for Aether 0.8 native ONNX + LiteRT SDK, bundle, and compatibility."""

from contextlib import redirect_stdout
from http.client import HTTPSConnection
from io import StringIO
from ipaddress import IPv4Address
import json
from pathlib import Path
import ssl
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic
import unittest
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
import tensorflow as tf
import torch
from torch import nn

from aether import (
    AffineValues, Classify, Example, ExtractScalar, ImagePreprocess, Input,
    LiteRTModel, MathTransform, OneHotEncode, OnnxModel, Output, Pipeline,
    PipelineError, TabularFeatures, read_manifest,
)
from aether.android_profile import parse_manifest
from aether.cli import main
from aether.compatibility import TARGET, load_contract
from aether.preview import _PreviewServer, _certificate, _requests, render_terminal_qr, serve
from aether.targets import check_bundle, check_pipeline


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
