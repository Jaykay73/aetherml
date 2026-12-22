"""Cross-language JVM parity tests for StrictJson, CanonicalJson, CompatibilityChecker, and NativeOps."""

import base64
import copy
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
import tensorflow as tf

from aether import (
    AffineValues, AudioPreprocess, CTCDecode, Classify, CombineValues, Dequantize,
    DetectBoxes, DetectKeypoints, ExtractScalar, ImagePreprocess, Input,
    LiteRTModel, MathTransform, OneHotEncode, OnnxModel, OrdinalEncode, Output, Pipeline,
    Quantize, SegmentMask, TabularFeatures, TextTokenize, TokenClassify, read_manifest,
)
from aether.eval import compute_classification, compute_latency, compute_regression
from aether.native_ops import preprocess_audio_bytes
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
                android_src / "main/java/dev/aether/mobile/ApkV2Signer.java",
                android_src / "main/java/dev/aether/mobile/AxmlPatcher.java",
                android_src / "main/java/dev/aether/mobile/StrictJson.java",
                android_src / "main/java/dev/aether/mobile/CanonicalJson.java",
                android_src / "main/java/dev/aether/mobile/BenchmarkStats.java",
                android_src / "main/java/dev/aether/mobile/CsvTable.java",
                android_src / "main/java/dev/aether/mobile/CompatibilityChecker.java",
                android_src / "main/java/dev/aether/mobile/DeviceSpecFormat.java",
                android_src / "main/java/dev/aether/mobile/EvalMetrics.java",
                android_src / "main/java/dev/aether/mobile/TensorValue.java",
                android_src / "main/java/dev/aether/mobile/NativeOps.java",
                android_src / "main/java/dev/aether/mobile/NumericText.java",
                android_src / "main/java/dev/aether/mobile/ProjectActivation.java",
                android_src / "main/java/dev/aether/mobile/RunTiming.java",
                android_src / "main/java/dev/aether/mobile/RunTimingBreakdown.java",
                android_src / "main/java/dev/aether/mobile/StandaloneTheme.java",
                android_src / "test/java/dev/aether/mobile/ApkExportTest.java",
                android_src / "test/java/dev/aether/mobile/StrictJsonAndContractTest.java",
                android_src / "test/java/dev/aether/mobile/BenchmarkStatsTest.java",
                android_src / "test/java/dev/aether/mobile/DeviceSpecFormatTest.java",
                android_src / "test/java/dev/aether/mobile/EvalMetricsTest.java",
                android_src / "test/java/dev/aether/mobile/NativeOpsParityTest.java",
                android_src / "test/java/dev/aether/mobile/NumericTextTest.java",
                android_src / "test/java/dev/aether/mobile/ProjectActivationTest.java",
                android_src / "test/java/dev/aether/mobile/RunTimingTest.java",
                android_src / "test/java/dev/aether/mobile/RunTimingBreakdownTest.java",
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

            # Chained two-model ONNX manifest (Linear/Logistic -> Logistic).
            stage1_step = OnnxModel.from_sklearn(
                clf, "stage1.onnx", [("features", FloatTensorType([None, 2]))],
                root=work, name="stage1", inputs={"features": "features"}, outputs={"probabilities": "s1_probs"},
            )
            stage2_step = OnnxModel.from_sklearn(
                clf, "stage2.onnx", [("features", FloatTensorType([None, 2]))],
                root=work, name="stage2", inputs={"features": "s1_probs"}, outputs={"probabilities": "s2_probs"},
            )
            chained_pipe = Pipeline(
                TabularFeatures(("a", "b")),
                stage1_step,
                stage2_step,
                Classify("s2_probs", ("no", "yes")),
                name="Chained ONNX", project_id="chained-onnx", version="1", root=work,
                inputs=[Input("a", float, default=1.0), Input("b", float, default=2.0)],
                outputs=[Output.label("prediction")],
            )
            chained_manifest = read_manifest(chained_pipe.package(work / "chained.aether"))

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
            rejected_opt_no_default = copy.deepcopy(onnx_manifest)
            rejected_opt_no_default["inputs"][0]["required"] = False
            rejected_opt_no_default["inputs"][0].pop("default", None)
            from aether.compatibility import assess
            py_opt_report, _ = assess(rejected_opt_no_default, load_contract())
            self.assertFalse(py_opt_report["compatible"])
            self.assertTrue(any(f["code"] == "adapter.validation_failed" for f in py_opt_report["findings"]))

            # PY-7: Python and Java must agree on rejecting non-portable PEP 440 operators & underscore capability names.
            rejected_tilde = copy.deepcopy(onnx_manifest)
            rejected_tilde["compatibility"]["declarations"]["runtime_version"] = "~=1.20"
            rejected_wild = copy.deepcopy(onnx_manifest)
            rejected_wild["compatibility"]["declarations"]["runtime_version"] = "==1.20.*"
            rejected_cap_underscore = copy.deepcopy(onnx_manifest)
            rejected_cap_underscore["compatibility"]["declarations"]["capabilities"] = ["image_preprocess>=1"]
            for bad_manifest, expected_code in (
                (rejected_tilde, "runtime.invalid_version"),
                (rejected_wild, "runtime.invalid_version"),
                (rejected_cap_underscore, "capability.invalid"),
            ):
                py_rep, _ = assess(bad_manifest, load_contract())
                self.assertFalse(py_rep["compatible"])
                self.assertTrue(
                    any(f["code"] == expected_code for f in py_rep["findings"]),
                    f"Expected {expected_code}, got {py_rep['findings']}",
                )

            manifests_payload = {
                "tricky_json": json.dumps(tricky),
                "tricky_canonical": json.dumps(tricky, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False),
                "valid_manifests": [
                    {"manifest_json": json.dumps(onnx_manifest), "fingerprint": content_fingerprint(onnx_manifest), "runtime": "onnx"},
                    {"manifest_json": json.dumps(litert_manifest), "fingerprint": content_fingerprint(litert_manifest), "runtime": "litert"},
                    {"manifest_json": json.dumps(chained_manifest), "fingerprint": content_fingerprint(chained_manifest), "runtime": "onnx"},
                ],
                "rejected_manifests": [
                    {"manifest_json": json.dumps(rejected_schema), "code": "bundle.schema_unsupported", "api": 35, "abis": ["arm64-v8a"]},
                    {"manifest_json": json.dumps(rejected_cap), "code": "capability.missing", "api": 35, "abis": ["arm64-v8a"]},
                    {"manifest_json": json.dumps(rejected_mismatch), "code": "contract.requirements_mismatch", "api": 35, "abis": ["arm64-v8a"]},
                    {"manifest_json": json.dumps(rejected_opt_no_default), "code": "adapter.validation_failed", "api": 35, "abis": ["arm64-v8a"]},
                    {"manifest_json": json.dumps(rejected_tilde), "code": "runtime.invalid_version", "api": 35, "abis": ["arm64-v8a"]},
                    {"manifest_json": json.dumps(rejected_wild), "code": "runtime.invalid_version", "api": 35, "abis": ["arm64-v8a"]},
                    {"manifest_json": json.dumps(rejected_cap_underscore), "code": "capability.invalid", "api": 35, "abis": ["arm64-v8a"]},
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
                ("bgr_bilinear_nhwc_f32", ImagePreprocess(size=(7, 11), color="bgr", resize="bilinear", layout="NHWC", scale=1 / 255.0, dtype="float32")),
                ("rgb_center_crop_nchw", ImagePreprocess(size=(8, 8), color="rgb", fit="center_crop", layout="NCHW", scale=1 / 255.0, meta_output="meta")),
                ("rgb_letterbox_nhwc", ImagePreprocess(size=(12, 12), color="rgb", fit="letterbox", pad_value=114.0, layout="NHWC", meta_output="meta")),
            ]
            image_vectors = []
            for cname, op in img_configs:
                res = op.execute({"image": pil_img})
                if isinstance(res, dict):
                    out_arr = res[op.output]
                    meta_list = res[op.meta_output].reshape(-1).tolist()
                else:
                    out_arr = res
                    meta_list = None
                entry = {
                    "name": cname, "src_w": 19, "src_h": 13, "argb": argb,
                    "step": op.manifest(), "expected_flat": out_arr.reshape(-1).tolist(),
                }
                if meta_list is not None:
                    entry["expected_meta"] = meta_list
                image_vectors.append(entry)

            tf_op = TabularFeatures(("x", "flag"), dtype="float32", rank=2)
            aff_op = AffineValues("aff", {"km": ("m", 0.001, 2.0), "flag_n": ("flag", 1.0, 0.0)})
            math_op = MathTransform("m", {
                "a": ("x", "log"), "b": ("y", "log1p"), "c": ("z", "sqrt"),
                "d": ("w", "abs"), "e": ("w", "clip", -1.5, 1.5),
                "f": ("y", "exp"), "g": ("y", "expm1"), "h": ("w", "sigmoid"),
                "i": ("y", "tanh"), "j": ("z", "pow", 1.5),
            })
            comb_op = CombineValues("comb", {"s": ("a", "add", "b"), "d": ("a", "div", "b"), "m": ("a", "max", "b")})
            ord_op = OrdinalEncode("cat", ["alpha", "beta", "gamma"], unknown_index=-1, start=1)
            q_op = Quantize("x", "xq", scale=0.1, zero_point=128, dtype="uint8")
            dq_op = Dequantize("xq", "xf", scale=0.1, zero_point=128)
            oh_full = OneHotEncode("country", ["France", "Germany", "Spain"], ["fr", "de", "es"])
            oh_drop = OneHotEncode("country", ["France", "Germany", "Spain"], ["de", "es"])
            cls_soft = Classify("logits", ["cat", "dog", "bird"], scores_output="scores", softmax=True)
            cls_tie = Classify("logits", ["cat", "dog", "bird"], softmax=False)
            cls_bin = Classify("logits", ["neg", "pos"], scores_output="scores", activation="sigmoid", threshold=0.6)
            cls_ml = Classify("logits", ["a", "b", "c"], scores_output="scores", activation="sigmoid", threshold=0.5, multi_label=True)
            cls_topk = Classify("logits", ["a", "b", "c", "d"], scores_output="scores", softmax=True, top_k=2)
            ex_op = ExtractScalar("tensor", "val", index=2)

            box_op_sc = DetectBoxes(
                "det", ("person", "car", "dog"),
                box_format="xyxy", score_threshold=0.3, iou_threshold=0.5, max_detections=5, score_mode="score_class",
            )
            box_tensor_sc = np.array([[
                [10.0, 10.0, 50.0, 50.0, 0.90, 0.0],
                [12.0, 12.0, 52.0, 52.0, 0.80, 0.0],   # high IoU with above -> suppressed
                [12.0, 12.0, 52.0, 52.0, 0.75, 1.0],   # different class -> kept
                [0.0, 0.0, 5.0, 5.0, 0.10, 2.0],       # below threshold -> skipped
            ]], dtype=np.float32)

            box_op_cs = DetectBoxes(
                "det", ("box_a", "box_b"),
                box_format="cxcywh", score_threshold=0.4, iou_threshold=0.5, max_detections=3, score_mode="class_scores",
            )
            box_tensor_cs = np.array([
                [0.5, 0.5, 0.4, 0.4, 0.85, 0.10],
                [0.52, 0.5, 0.4, 0.4, 0.60, 0.72],
            ], dtype=np.float32)

            wp_vocab = {
                "[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3,
                "aether": 4, "run": 5, "##s": 6, "!": 7, "fast": 8,
            }
            tok_wp = TextTokenize(
                "text", wp_vocab, output="ids", mask_output="mask",
                max_length=8, lowercase=True, mode="wordpiece", cls_id=2, sep_id=3, dtype="int64",
            )
            tok_ws = TextTokenize(
                "text", wp_vocab, output="ids",
                max_length=6, lowercase=False, mode="whitespace", dtype="int32",
            )

            # Build synthetic PCM16 16kHz and stereo 8kHz (resampled) WAV buffers.
            t_16k = [int(16000 * math.sin(2.0 * math.pi * 440.0 * n / 16000.0)) for n in range(1024)]
            pcm_mono = struct.pack("<" + "h" * len(t_16k), *t_16k)
            wav_16k = (
                b"RIFF" + struct.pack("<I", 36 + len(pcm_mono)) + b"WAVE"
                + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
                + b"data" + struct.pack("<I", len(pcm_mono)) + pcm_mono
            )
            t_8k_stereo = []
            for n in range(512):
                s = int(12000 * math.cos(2.0 * math.pi * 880.0 * n / 8000.0))
                t_8k_stereo.extend((s, s // 2))
            pcm_stereo = struct.pack("<" + "h" * len(t_8k_stereo), *t_8k_stereo)
            wav_8k_stereo = (
                b"RIFF" + struct.pack("<I", 36 + len(pcm_stereo)) + b"WAVE"
                + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 2, 8000, 32000, 4, 16)
                + b"data" + struct.pack("<I", len(pcm_stereo)) + pcm_stereo
            )
            # >3.1s at 44.1kHz resampled to 16kHz (140000 * 16000 > INT32_MAX, guards against Java int overflow).
            n_44k = 140_000
            t_44k = (12000.0 * np.sin(2.0 * math.pi * 440.0 * np.arange(n_44k, dtype=np.float64) / 44100.0)).astype("<i2")
            pcm_44k = t_44k.tobytes()
            wav_44k_long = (
                b"RIFF" + struct.pack("<I", 36 + len(pcm_44k)) + b"WAVE"
                + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 44100, 88200, 2, 16)
                + b"data" + struct.pack("<I", len(pcm_44k)) + pcm_44k
            )

            audio_mel = AudioPreprocess(
                sample_rate=16000, max_samples=1024, frame_length=256, frame_step=128, n_mels=16, layout="NTC",
            )
            audio_lin = AudioPreprocess(
                sample_rate=16000, max_samples=1024, frame_length=256, frame_step=256, n_mels=None, log_offset=None, layout="NHWC",
            )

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
                    "step": math_op.manifest(),
                    "args": {"a": 10.0, "b": 0.5, "c": 9.0, "d": -4.0, "e": -4.0, "f": 0.5, "g": 0.5, "h": -4.0, "i": 0.5, "j": 9.0},
                    "expected": list(math_op.execute({"a": 10.0, "b": 0.5, "c": 9.0, "d": -4.0, "e": -4.0, "f": 0.5, "g": 0.5, "h": -4.0, "i": 0.5, "j": 9.0}).values()),
                },
                "combine_values": {
                    "step": comb_op.manifest(),
                    "args": {"s_l": 3.0, "s_r": 2.0, "d_l": 3.0, "d_r": 2.0, "m_l": 3.0, "m_r": 2.0},
                    "expected": list(comb_op.execute({"s_l": 3.0, "s_r": 2.0, "d_l": 3.0, "d_r": 2.0, "m_l": 3.0, "m_r": 2.0}).values()),
                },
                "ordinal_encode": [
                    {"step": ord_op.manifest(), "args": {"value": "beta"}, "expected": ord_op.execute({"value": "beta"})},
                    {"step": ord_op.manifest(), "args": {"value": "missing"}, "expected": ord_op.execute({"value": "missing"})},
                ],
                "quantize": {
                    "step": q_op.manifest(),
                    "tensor": [0.0, 1.2, -12.8, 20.0],
                    "expected": q_op.execute({"value": np.array([[0.0, 1.2, -12.8, 20.0]], dtype=np.float32)}).reshape(-1).tolist(),
                },
                "dequantize": {
                    "step": dq_op.manifest(),
                    "tensor": [128, 140, 0, 255],
                    "expected": dq_op.execute({"value": np.array([[128, 140, 0, 255]], dtype=np.uint8)}).reshape(-1).tolist(),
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
                    {
                        "step": cls_bin.manifest(), "logits": [1.0],
                        "expected_label": cls_bin.execute({"value": np.array([[1.0]], dtype=np.float32)})["prediction"],
                        "expected_scores": cls_bin.execute({"value": np.array([[1.0]], dtype=np.float32)})["scores"],
                    },
                    {
                        "step": cls_ml.manifest(), "logits": [2.0, 1.0, -3.0],
                        "expected_label": cls_ml.execute({"value": np.array([[2.0, 1.0, -3.0]], dtype=np.float32)})["prediction"],
                        "expected_scores": cls_ml.execute({"value": np.array([[2.0, 1.0, -3.0]], dtype=np.float32)})["scores"],
                    },
                    {
                        "step": cls_topk.manifest(), "logits": [0.1, 3.0, 0.2, 1.5],
                        "expected_label": cls_topk.execute({"value": np.array([[0.1, 3.0, 0.2, 1.5]], dtype=np.float32)})["prediction"],
                        "expected_scores": cls_topk.execute({"value": np.array([[0.1, 3.0, 0.2, 1.5]], dtype=np.float32)})["scores"],
                    },
                ],
                "extract_scalar": {
                    "step": ex_op.manifest(), "tensor": [1.5, 2.5, 7.25],
                    "expected": ex_op.execute({"value": np.array([[1.5, 2.5, 7.25]], dtype=np.float32)}),
                },
                "detect_boxes": [
                    {
                        "name": "score_class_xyxy",
                        "step": box_op_sc.manifest(),
                        "shape": list(box_tensor_sc.shape),
                        "tensor": box_tensor_sc.reshape(-1).tolist(),
                        "expected": box_op_sc.execute({"value": box_tensor_sc}),
                    },
                    {
                        "name": "class_scores_cxcywh",
                        "step": box_op_cs.manifest(),
                        "shape": list(box_tensor_cs.shape),
                        "tensor": box_tensor_cs.reshape(-1).tolist(),
                        "expected": box_op_cs.execute({"value": box_tensor_cs}),
                    },
                ],
                "text_tokenize": [
                    {
                        "name": "wordpiece_mask",
                        "step": tok_wp.manifest(),
                        "args": {"text": "Aether runs! unknown"},
                        "expected_ids": tok_wp.execute({"text": "Aether runs! unknown"})["ids"].reshape(-1).tolist(),
                        "expected_mask": tok_wp.execute({"text": "Aether runs! unknown"})["mask"].reshape(-1).tolist(),
                    },
                    {
                        "name": "whitespace_no_mask",
                        "step": tok_ws.manifest(),
                        "args": {"text": "fast aether"},
                        "expected_ids": tok_ws.execute({"text": "fast aether"}).reshape(-1).tolist(),
                    },
                ],
                "audio_preprocess": [
                    {
                        "name": "mono_log_mel_ntc",
                        "step": audio_mel.manifest(),
                        "wav_b64": base64.b64encode(wav_16k).decode("ascii"),
                        "expected_flat": preprocess_audio_bytes(
                            wav_16k, sample_rate=16000, max_samples=1024, frame_length=256, frame_step=128, n_mels=16, layout="NTC"
                        ).reshape(-1).tolist(),
                    },
                    {
                        "name": "stereo_resampled_linear_nhwc",
                        "step": audio_lin.manifest(),
                        "wav_b64": base64.b64encode(wav_8k_stereo).decode("ascii"),
                        "expected_flat": preprocess_audio_bytes(
                            wav_8k_stereo, sample_rate=16000, max_samples=1024, frame_length=256, frame_step=256, n_mels=None, log_offset=None, layout="NHWC"
                        ).reshape(-1).tolist(),
                    },
                    {
                        "name": "long_44k_resampled_16k_no_int32_overflow",
                        "step": audio_mel.manifest(),
                        "wav_b64": base64.b64encode(wav_44k_long).decode("ascii"),
                        "expected_flat": preprocess_audio_bytes(
                            wav_44k_long, sample_rate=16000, max_samples=1024, frame_length=256, frame_step=128, n_mels=16, layout="NTC"
                        ).reshape(-1).tolist(),
                    },
                    {
                        "name": "mono_mfcc_ntc",
                        "step": AudioPreprocess(
                            sample_rate=16000, max_samples=1024, frame_length=256, frame_step=128, n_mels=24, n_mfcc=13, layout="NTC",
                        ).manifest(),
                        "wav_b64": base64.b64encode(wav_16k).decode("ascii"),
                        "expected_flat": preprocess_audio_bytes(
                            wav_16k, sample_rate=16000, max_samples=1024, frame_length=256, frame_step=128, n_mels=24, n_mfcc=13, layout="NTC"
                        ).reshape(-1).tolist(),
                    },
                ],
                "text_tokenize_bpe": {
                    "step": TextTokenize(
                        "text",
                        {"[PAD]": 0, "[UNK]": 1, "h": 2, "e": 3, "l": 4, "o": 5, "he": 6, "ll": 7, "lo": 8, "hell": 9, "hello": 10},
                        mode="bpe", merges=["h e", "l l", "he ll", "hell o"], max_length=6,
                    ).manifest(),
                    "args": {"text": "hello he"},
                    "expected_ids": [10, 6, 0, 0, 0, 0],
                },
                "segment_mask": {
                    "step": SegmentMask("logits", ("bg", "fg", "edge"), layout="NCHW", activation="argmax").manifest(),
                    "shape": [1, 3, 2, 3],
                    "tensor": [
                        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                        0.0, 5.0, 5.0, 0.0, 0.0, 0.0,
                        0.0, 0.0, 0.0, 0.0, 0.0, 5.0,
                    ],
                    "expected_rle": [0, 1, 1, 2, 0, 2, 2, 1],
                },
                "detect_keypoints": {
                    "step": DetectKeypoints("hm", ("p0", "p1"), format="heatmap_nchw", score_threshold=0.5, skeleton=[(0, 1)]).manifest(),
                    "shape": [1, 2, 2, 2],
                    "tensor": [0.1, 0.9, 0.2, 0.3, 0.0, 0.1, 0.8, 0.2],
                    "expected": DetectKeypoints("hm", ("p0", "p1"), format="heatmap_nchw", score_threshold=0.5, skeleton=[(0, 1)]).execute({
                        "value": np.array([[[[0.1, 0.9], [0.2, 0.3]], [[0.0, 0.1], [0.8, 0.2]]]], dtype=np.float32)
                    }),
                },
                "detect_boxes_letterbox": {
                    "step": DetectBoxes("det", ("cat",), image_meta="meta", normalized_input=False).manifest(),
                    "shape": [1, 1, 6],
                    "tensor": [4.0, 4.0, 12.0, 12.0, 0.9, 0.0],
                    "meta": [24.0, 12.0, 16.0, 16.0, 0.0, 4.0, 16.0, 8.0],
                    "expected": DetectBoxes("det", ("cat",), image_meta="meta", normalized_input=False).execute({
                        "value": np.array([[[4.0, 4.0, 12.0, 12.0, 0.9, 0.0]]], dtype=np.float32),
                        "image_meta": np.array([24.0, 12.0, 16.0, 16.0, 0.0, 4.0, 16.0, 8.0], dtype=np.float32),
                    }),
                },
                "ctc_decode": {
                    "step": CTCDecode("logits", ("_", "a", "b", "c"), blank_id=0).manifest(),
                    "shape": [1, 5, 4],
                    "tensor": [
                        0.0, 5.0, 0.0, 0.0,
                        0.0, 5.0, 0.0, 0.0,
                        5.0, 0.0, 0.0, 0.0,
                        0.0, 5.0, 0.0, 0.0,
                        0.0, 0.0, 5.0, 0.0,
                    ],
                    "expected": "aab",
                },
                "token_classify": {
                    "step": TokenClassify("logits", ("O", "B-PER", "B-LOC"), has_cls=True).manifest(),
                    "text": "Alice in Lagos",
                    "shape": [1, 4, 3],
                    "tensor": [
                        0.0, 0.0, 0.0,
                        0.0, 5.0, 0.0,
                        5.0, 0.0, 0.0,
                        0.0, 0.0, 5.0,
                    ],
                    "expected": TokenClassify("logits", ("O", "B-PER", "B-LOC"), has_cls=True).execute({
                        "value": np.array([[[0, 0, 0], [0, 5, 0], [5, 0, 0], [0, 0, 5]]], dtype=np.float32),
                        "text": "Alice in Lagos",
                    }),
                },
            }
            (work / "vectors.json").write_text(json.dumps(vectors), encoding="utf-8")

            # Build evaluation parity vectors (manifest eval_set + regression + classification + latency).
            eval_csv_path = work / "parity_eval.csv"
            eval_csv_path.write_text("a,b,prediction\n1.0,2.0,yes\n0.0,1.0,no\n", encoding="utf-8")
            eval_pipe = Pipeline(
                TabularFeatures(("a", "b")),
                onnx_step,
                Classify("probs", ("no", "yes")),
                name="Parity Eval", project_id="parity-eval", version="1", root=work,
                inputs=[Input("a", float, default=1.0), Input("b", float, default=2.0)],
                outputs=[Output.label("prediction")],
                eval_set="parity_eval.csv",
            )
            valid_eval_manifest = read_manifest(eval_pipe.package(work / "eval.aether"))
            bad_missing = copy.deepcopy(valid_eval_manifest)
            bad_missing["eval_set"] = {"format": "csv", "asset": "assets/missing.csv"}
            bad_ext = copy.deepcopy(valid_eval_manifest)
            bad_ext["eval_set"] = {"format": "csv", "asset": "assets/clf.onnx"}
            bad_media = copy.deepcopy(litert_manifest)
            bad_media["eval_set"] = {"format": "csv", "asset": "assets/tiny.tflite"}

            reg_csv_text = "\ufeffa,y\n1,10.0\n2,15.0\n3,20.0\n4,25.0\n5,30.0\n6,35.0\n"
            reg_preds = [11.5, 13.0, 20.0, 29.0, 27.5, 34.0]
            reg_samples = [(i + 1, y, p) for i, (y, p) in enumerate(zip([10.0, 15.0, 20.0, 25.0, 30.0, 35.0], reg_preds))]

            clf_csv_text = "x,label\n1,cat\n2,dog\n3,bird\n4,cat\n5,dog\n6,cat\n7,bird\n"
            clf_preds = ["cat", "cat", "bird", "dog", "dog", "cat", "cat"]
            clf_confs = [0.95, 0.88, 0.90, 0.72, 0.80, 0.99, 0.92]
            clf_samples = [(i + 1, e, p, c) for i, (e, p, c) in enumerate(
                zip(["cat", "dog", "bird", "cat", "dog", "cat", "bird"], clf_preds, clf_confs)
            )]

            durations_ms = [1.25, 2.5, 1.8, 3.1, 1.4, 2.2, 4.9]
            eval_vectors = {
                "valid_eval_manifest": json.dumps(valid_eval_manifest),
                "invalid_eval_manifests": [json.dumps(bad_missing), json.dumps(bad_ext), json.dumps(bad_media)],
                "reg_csv": reg_csv_text,
                "reg_predictions": reg_preds,
                "reg_expected": compute_regression(reg_samples),
                "clf_csv": clf_csv_text,
                "clf_predictions": clf_preds,
                "clf_confidences": clf_confs,
                "clf_expected": compute_classification(clf_samples),
                "durations_ms": durations_ms,
                "latency_expected": compute_latency(durations_ms),
            }
            (work / "eval_vectors.json").write_text(json.dumps(eval_vectors), encoding="utf-8")

            subprocess.run([java, "-ea", "-cp", str(classes_dir), "dev.aether.mobile.StrictJsonAndContractTest", str(work)], check=True)
            subprocess.run([java, "-ea", "-cp", str(classes_dir), "dev.aether.mobile.EvalMetricsTest", str(work)], check=True)
            subprocess.run([java, "-ea", "-cp", str(classes_dir), "dev.aether.mobile.NativeOpsParityTest", str(work)], check=True)
            subprocess.run([java, "-ea", "-cp", str(classes_dir), "dev.aether.mobile.BenchmarkStatsTest"], check=True)
            subprocess.run([java, "-ea", "-cp", str(classes_dir), "dev.aether.mobile.NumericTextTest"], check=True)
            subprocess.run([java, "-ea", "-cp", str(classes_dir), "dev.aether.mobile.DeviceSpecFormatTest"], check=True)
            subprocess.run([java, "-ea", "-cp", str(classes_dir), "dev.aether.mobile.RunTimingTest"], check=True)
            subprocess.run([java, "-ea", "-cp", str(classes_dir), "dev.aether.mobile.RunTimingBreakdownTest"], check=True)
            act_dir = work / "activation"
            act_dir.mkdir()
            subprocess.run([java, "-ea", "-cp", str(classes_dir), "dev.aether.mobile.ProjectActivationTest", str(act_dir), "capability.missing"], check=True)
            subprocess.run([java, "-ea", "-cp", str(classes_dir), "dev.aether.mobile.ApkExportTest", str(work)], check=True)
            apksigner = Path(r"C:\Users\Admin\AppData\Local\AetherPhase0\sdk\build-tools\35.0.0\apksigner.bat")
            if apksigner.is_file():
                apksigner_env = os.environ.copy()
                apksigner_env.setdefault("JAVA_HOME", str(Path(java).resolve().parent.parent))
                subprocess.run(
                    [str(apksigner), "verify", "--verbose", "--min-sdk-version", "24", str(work / "java_test_signed.apk")],
                    env=apksigner_env,
                    check=True,
                )
