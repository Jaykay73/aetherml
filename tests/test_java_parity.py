"""Cross-language JVM parity tests for StrictJson, CanonicalJson, CompatibilityChecker, and NativeOps."""

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
import tensorflow as tf

from aether import (
    AffineValues, Classify, ExtractScalar, ImagePreprocess, Input,
    LiteRTModel, MathTransform, OneHotEncode, OnnxModel, Output, Pipeline,
    TabularFeatures, read_manifest,
)
from aether.android_profile import content_fingerprint
from aether.compatibility import load_contract


ROOT = Path(__file__).resolve().parents[1]
JDK_BIN = Path(r"C:\Users\Admin\AppData\Local\AetherPhase0\jdk-17.0.21.1+2\bin")


def _jdk_tool(name):
    home = Path(os.environ.get("JAVA_HOME", ""))
    suffix = ".exe" if os.name == "nt" else ""
    candidates = [
        shutil.which(name),
        home / "bin" / (name + suffix),
        JDK_BIN / (name + suffix),
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return str(cand)
    return None


class JavaParityTests(unittest.TestCase):
    def test_java_strict_json_compatibility_and_native_ops_parity(self):
        javac = _jdk_tool("javac")
        java = _jdk_tool("java")
        if not javac or not java:
            self.skipTest("JDK 17 tools required for cross-language JVM parity tests.")

        from skl2onnx.common.data_types import FloatTensorType

        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            classes_dir = work / "classes"
            classes_dir.mkdir()

            android_src = ROOT / "android/src"
            java_files = [
                android_src / "main/java/dev/aether/mobile/StrictJson.java",
                android_src / "main/java/dev/aether/mobile/CanonicalJson.java",
                android_src / "main/java/dev/aether/mobile/CompatibilityChecker.java",
                android_src / "main/java/dev/aether/mobile/DeviceSpecFormat.java",
                android_src / "main/java/dev/aether/mobile/TensorValue.java",
                android_src / "main/java/dev/aether/mobile/NativeOps.java",
                android_src / "main/java/dev/aether/mobile/NumericText.java",
                android_src / "main/java/dev/aether/mobile/ProjectActivation.java",
                android_src / "main/java/dev/aether/mobile/RunTiming.java",
                android_src / "test/java/dev/aether/mobile/StrictJsonAndContractTest.java",
                android_src / "test/java/dev/aether/mobile/DeviceSpecFormatTest.java",
                android_src / "test/java/dev/aether/mobile/NativeOpsParityTest.java",
                android_src / "test/java/dev/aether/mobile/NumericTextTest.java",
                android_src / "test/java/dev/aether/mobile/ProjectActivationTest.java",
                android_src / "test/java/dev/aether/mobile/RunTimingTest.java",
            ]
            subprocess.run([javac, "-d", str(classes_dir), *map(str, java_files)], check=True)

            # Build tricky JSON and real manifests for StrictJsonAndContractTest.
            (work / "contract.json").write_text(json.dumps(load_contract()), encoding="utf-8")
            clf = LogisticRegression().fit([[0.0, 1.0], [2.0, 3.0]], [0, 1])
            onnx_step = OnnxModel.from_sklearn(
                clf, "clf.onnx", [("features", FloatTensorType([None, 2]))],
                root=work, inputs={"features": "features"}, outputs={"probabilities": "probs"},
            )
            onnx_pipe = Pipeline(
                TabularFeatures(("a", "b")),
                onnx_step,
                Classify("probs", ("no", "yes")),
                name="Parity ONNX", project_id="parity-onnx", version="1", root=work,
                inputs=[Input("a", float, default=1.0), Input("b", float, default=2.0)],
                outputs=[Output.label("prediction")],
            )
            onnx_manifest = read_manifest(onnx_pipe.package(work / "onnx.aether"))

            # Tiny Keras LiteRT model
            inp = tf.keras.Input(shape=(8, 8, 3), batch_size=1, dtype=tf.float32)
            x = tf.keras.layers.GlobalAveragePooling2D()(inp)
            out = tf.keras.layers.Dense(2)(x)
            keras_model = tf.keras.Model(inp, out)
            (work / "tiny.tflite").write_bytes(tf.lite.TFLiteConverter.from_keras_model(keras_model).convert())
            litert_pipe = Pipeline(
                ImagePreprocess("image", "pixels", size=(8, 8), scale=1 / 255.0),
                LiteRTModel("tiny.tflite", "pixels", "logits"),
                Classify("logits", ("c0", "c1"), scores_output="scores", softmax=True),
                name="Parity LiteRT", project_id="parity-litert", version="1", root=work,
                inputs=[Input("image", "image")],
                outputs=[Output.label("prediction"), Output("scores", "scores")],
                min_android_api=28,
            )
            litert_manifest = read_manifest(litert_pipe.package(work / "litert.aether"))

            tricky = {
                "zero": 0.0, "neg_zero": -0.0, "small": 1e-4, "sci_small": 1e-5,
                "inv255": 1.0 / 255.0, "norm": 0.485, "mid": 1e12, "large": 1e16,
                "int_val": 42, "one_float": 1.0, "text": "café \u2603 \n\t\"\\",
                "nested": [True, False, None, {"z": 1, "a": 2}],
            }
            rejected_schema = copy.deepcopy(onnx_manifest)
            rejected_schema["schema_version"] = 1
            rejected_cap = copy.deepcopy(onnx_manifest)
            rejected_cap["compatibility"]["declarations"]["capabilities"] = ["unknown-cap>=1"]
            rejected_mismatch = copy.deepcopy(onnx_manifest)
            rejected_mismatch["compatibility"]["capabilities"].pop()

            manifests_payload = {
                "tricky_json": json.dumps(tricky),
                "tricky_canonical": json.dumps(tricky, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False),
                "valid_manifests": [
                    {"manifest_json": json.dumps(onnx_manifest), "fingerprint": content_fingerprint(onnx_manifest), "runtime": "onnx"},
                    {"manifest_json": json.dumps(litert_manifest), "fingerprint": content_fingerprint(litert_manifest), "runtime": "litert"},
                ],
                "rejected_manifests": [
                    {"manifest_json": json.dumps(rejected_schema), "code": "bundle.schema_unsupported", "api": 35, "abis": ["arm64-v8a"]},
                    {"manifest_json": json.dumps(rejected_cap), "code": "capability.missing", "api": 35, "abis": ["arm64-v8a"]},
                    {"manifest_json": json.dumps(rejected_mismatch), "code": "contract.requirements_mismatch", "api": 35, "abis": ["arm64-v8a"]},
                    {"manifest_json": json.dumps(litert_manifest), "code": "android.api_conflict", "api": 27, "abis": ["arm64-v8a"]},
                    {"manifest_json": json.dumps(litert_manifest), "code": "android.abi_conflict", "api": 35, "abis": ["x86_64"]},
                ],
            }
            (work / "manifests.json").write_text(json.dumps(manifests_payload), encoding="utf-8")

            # Generate NativeOps vectors.
            rng = np.random.default_rng(123)
            rgb = rng.integers(0, 256, size=(13, 19, 3), dtype=np.uint8)
            argb = [
                int((0xFF << 24) | (int(r) << 16) | (int(g) << 8) | int(b))
                for r, g, b in rgb.reshape(-1, 3)
            ]
            pil_img = Image.fromarray(rgb)
            img_configs = [
                ("rgb_bilinear_nhwc_f32", ImagePreprocess(size=(7, 11), color="rgb", resize="bilinear", layout="NHWC", scale=1 / 255.0, dtype="float32")),
                ("rgb_bilinear_nchw_norm", ImagePreprocess(size=(9, 9), color="rgb", resize="bilinear", layout="NCHW", scale=1 / 255.0, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), dtype="float32")),
                ("gray_nearest_nhwc_u8", ImagePreprocess(size=(5, 8), color="grayscale", resize="nearest", layout="NHWC", dtype="uint8")),
                ("rgb_bilinear_nchw_i8", ImagePreprocess(size=(6, 6), color="rgb", resize="bilinear", layout="NCHW", scale=0.5, mean=(64.0, 64.0, 64.0), std=(1.0, 1.0, 1.0), dtype="int8")),
            ]
            image_vectors = []
            for cname, op in img_configs:
                out_arr = op.execute({"image": pil_img})
                image_vectors.append({
                    "name": cname, "src_w": 19, "src_h": 13, "argb": argb,
                    "step": op.manifest(), "expected_flat": out_arr.reshape(-1).tolist(),
                })

            tf_op = TabularFeatures(("x", "flag"), dtype="float32", rank=2)
            aff_op = AffineValues("aff", {"km": ("m", 0.001, 2.0), "flag_n": ("flag", 1.0, 0.0)})
            math_op = MathTransform("m", {"a": ("x", "log"), "b": ("y", "log1p"), "c": ("z", "sqrt"), "d": ("w", "abs"), "e": ("w", "clip", -1.5, 1.5)})
            oh_full = OneHotEncode("country", ["France", "Germany", "Spain"], ["fr", "de", "es"])
            oh_drop = OneHotEncode("country", ["France", "Germany", "Spain"], ["de", "es"])
            cls_soft = Classify("logits", ["cat", "dog", "bird"], scores_output="scores", softmax=True)
            cls_tie = Classify("logits", ["cat", "dog", "bird"], softmax=False)
            ex_op = ExtractScalar("tensor", "val", index=2)

            vectors = {
                "images": image_vectors,
                "tabular_features": {
                    "step": tf_op.manifest(), "args": {"x": 3.5, "flag": True},
                    "expected": tf_op.execute({"x": 3.5, "flag": True}).reshape(-1).tolist(),
                },
                "affine_values": {
                    "step": aff_op.manifest(), "args": {"km": 2500.0, "flag_n": True},
                    "expected": list(aff_op.execute({"km": 2500.0, "flag_n": True}).values()),
                },
                "math_transform": {
                    "step": math_op.manifest(), "args": {"a": 10.0, "b": 0.5, "c": 9.0, "d": -4.0, "e": -4.0},
                    "expected": list(math_op.execute({"a": 10.0, "b": 0.5, "c": 9.0, "d": -4.0, "e": -4.0}).values()),
                },
                "one_hot": [
                    {"step": oh_full.manifest(), "args": {"value": "Germany"}, "expected": list(oh_full.execute({"value": "Germany"}).values())},
                    {"step": oh_drop.manifest(), "args": {"value": "France"}, "expected": list(oh_drop.execute({"value": "France"}).values())},
                ],
                "classify": [
                    {
                        "step": cls_soft.manifest(), "logits": [0.2, 1.8, -0.4],
                        "expected_label": cls_soft.execute({"value": np.array([[0.2, 1.8, -0.4]], dtype=np.float32)})["prediction"],
                        "expected_scores": cls_soft.execute({"value": np.array([[0.2, 1.8, -0.4]], dtype=np.float32)})["scores"],
                    },
                    {
                        "step": cls_tie.manifest(), "logits": [1.0, 1.0, 0.5],
                        "expected_label": cls_tie.execute({"value": np.array([[1.0, 1.0, 0.5]], dtype=np.float32)}),
                    },
                ],
                "extract_scalar": {
                    "step": ex_op.manifest(), "tensor": [1.5, 2.5, 7.25],
                    "expected": ex_op.execute({"value": np.array([[1.5, 2.5, 7.25]], dtype=np.float32)}),
                },
            }
            (work / "vectors.json").write_text(json.dumps(vectors), encoding="utf-8")

            subprocess.run([java, "-ea", "-cp", str(classes_dir), "dev.aether.mobile.StrictJsonAndContractTest", str(work)], check=True)
            subprocess.run([java, "-ea", "-cp", str(classes_dir), "dev.aether.mobile.NativeOpsParityTest", str(work)], check=True)
            subprocess.run([java, "-ea", "-cp", str(classes_dir), "dev.aether.mobile.NumericTextTest"], check=True)
            subprocess.run([java, "-ea", "-cp", str(classes_dir), "dev.aether.mobile.DeviceSpecFormatTest"], check=True)
            subprocess.run([java, "-ea", "-cp", str(classes_dir), "dev.aether.mobile.RunTimingTest"], check=True)
            act_dir = work / "activation"
            act_dir.mkdir()
            subprocess.run([java, "-ea", "-cp", str(classes_dir), "dev.aether.mobile.ProjectActivationTest", str(act_dir), "capability.missing"], check=True)
