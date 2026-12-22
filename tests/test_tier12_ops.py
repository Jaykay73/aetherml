"""Unit, validation, and end-to-end packaging tests for Tier 1 and Tier 2 native ops."""

import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
from skl2onnx.common.data_types import FloatTensorType
from sklearn.linear_model import LogisticRegression

from aether import (
    AppSpec, Asset, AudioPreprocess, CTCDecode, Classify, CombineValues, Dequantize,
    DetectBoxes, DetectKeypoints, Example, ExtractScalar, ImagePreprocess, Input,
    MathTransform, OnnxModel, OrdinalEncode, Output, PipelineError, Quantize,
    SegmentMask, TabularFeatures, TextTokenize, TokenClassify, read_manifest,
)
from aether.compatibility import assess, load_contract
from aether.native_ops import preprocess_audio_bytes, preprocess_image_with_meta


def _write_test_wav(path: Path, sample_rate=16000, n_samples=1024):
    samples = [int(14000 * math.sin(2.0 * math.pi * 440.0 * n / sample_rate)) for n in range(n_samples)]
    pcm = struct.pack("<" + "h" * len(samples), *samples)
    wav = (
        b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE"
        + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
        + b"data" + struct.pack("<I", len(pcm)) + pcm
    )
    path.write_bytes(wav)
    return wav


class Tier12NativeOpsTests(unittest.TestCase):
    def test_image_preprocess_bgr_center_crop_letterbox_and_meta(self):
        rng = np.random.default_rng(7)
        rgb = rng.integers(0, 256, size=(12, 24, 3), dtype=np.uint8)
        pil_img = Image.fromarray(rgb)

        # BGR channel reversal
        bgr_op = ImagePreprocess(size=(12, 24), color="bgr", layout="NHWC", dtype="float32")
        bgr_out = bgr_op.execute({"image": pil_img})
        self.assertEqual(bgr_out.shape, (1, 12, 24, 3))
        np.testing.assert_allclose(bgr_out[0, :, :, 0], rgb[:, :, 2].astype(np.float32))
        np.testing.assert_allclose(bgr_out[0, :, :, 2], rgb[:, :, 0].astype(np.float32))

        # center_crop aspect preservation (24x12 -> 8x8 crops middle 12x12)
        crop_op = ImagePreprocess(size=(8, 8), color="rgb", fit="center_crop", meta_output="meta")
        crop_res = crop_op.execute({"image": pil_img})
        self.assertEqual(crop_res["pixels"].shape, (1, 8, 8, 3))
        np.testing.assert_allclose(crop_res["meta"], [24, 12, 8, 8, 0, 0, 8, 8])

        # letterbox padding + DetectBoxes un-letterbox
        lb_op = ImagePreprocess(size=(16, 16), color="rgb", fit="letterbox", pad_value=114.0, meta_output="meta")
        lb_res = lb_op.execute({"image": pil_img})
        self.assertEqual(lb_res["pixels"].shape, (1, 16, 16, 3))
        # Top border row (y=0) is pure pad value 114.0
        np.testing.assert_allclose(lb_res["pixels"][0, 0, :, :], 114.0)
        # Meta for 24x12 -> 16x16: r = 16/24 -> new_w=16, new_h=8, pad_x=0, pad_y=4
        np.testing.assert_allclose(lb_res["meta"], [24, 12, 16, 16, 0, 4, 16, 8])

        det_op = DetectBoxes("dets", ("cat",), image_meta="meta", normalized_input=False)
        raw_box = np.array([[4.0, 4.0, 12.0, 12.0, 0.9, 0.0]], dtype=np.float32)
        boxes = det_op.execute({"value": raw_box, "image_meta": lb_res["meta"]})
        self.assertEqual(len(boxes), 1)
        np.testing.assert_allclose(boxes[0]["box"], [0.25, 0.0, 0.75, 1.0], atol=1e-5)

        # Backwards compatibility: default stretch omits fit & pad_value
        stretch_manifest = ImagePreprocess(size=(8, 8)).manifest()
        self.assertNotIn("fit", stretch_manifest)
        self.assertNotIn("pad_value", stretch_manifest)

    def test_classify_sigmoid_binary_multilabel_and_topk(self):
        # 1-logit binary sigmoid (e.g. breast cancer risk)
        bin_op = Classify("logit", ("benign", "malignant"), scores_output="scores", activation="sigmoid", threshold=0.6)
        res_pos = bin_op.execute({"value": np.array([[1.0]], dtype=np.float32)})
        self.assertEqual(res_pos["prediction"], "malignant")
        self.assertAlmostEqual(sum(res_pos["scores"]), 1.0, places=6)
        res_neg = bin_op.execute({"value": np.array([[0.0]], dtype=np.float32)})
        self.assertEqual(res_neg["prediction"], "benign")  # 0.5 < 0.6

        # Multi-label sigmoid
        ml_op = Classify(
            "logits", ("effusion", "nodule", "normal"),
            scores_output="scores", activation="sigmoid", threshold=0.5, multi_label=True,
        )
        res_ml = ml_op.execute({"value": np.array([[2.0, 1.0, -3.0]], dtype=np.float32)})
        self.assertEqual(res_ml["prediction"], "effusion, nodule")
        res_none = ml_op.execute({"value": np.array([[-2.0, -1.0, -3.0]], dtype=np.float32)})
        self.assertEqual(res_none["prediction"], "None")

        # Top-K softmax
        tk_op = Classify("logits", ("a", "b", "c", "d"), scores_output="scores", softmax=True, top_k=2)
        res_tk = tk_op.execute({"value": np.array([[0.1, 3.0, 0.2, 1.5]], dtype=np.float32)})
        self.assertEqual(res_tk["prediction"], "b")
        self.assertEqual(len(res_tk["scores"]), 2)
        self.assertGreater(res_tk["scores"][0], res_tk["scores"][1])

        # Default manifest omits new keys
        legacy_m = Classify("logits", ("a", "b"), softmax=True).manifest()
        for k in ("activation", "threshold", "multi_label", "top_k"):
            self.assertNotIn(k, legacy_m)

    def test_math_combine_ordinal_quantize_dequantize(self):
        m = MathTransform("m", {
            "e": ("x", "exp"),
            "em": ("x", "expm1"),
            "s": ("x", "sigmoid"),
            "t": ("x", "tanh"),
            "p": ("y", "pow", 2.0),
        })
        out = m.execute({"e": 1.0, "em": 1.0, "s": 0.0, "t": 0.5, "p": 3.0})
        self.assertAlmostEqual(out["e"], math.e, places=6)
        self.assertAlmostEqual(out["em"], math.e - 1.0, places=6)
        self.assertAlmostEqual(out["s"], 0.5, places=6)
        self.assertAlmostEqual(out["t"], math.tanh(0.5), places=6)
        self.assertAlmostEqual(out["p"], 9.0, places=6)

        with self.assertRaises(ValueError):
            MathTransform("bad", {"p": ("x", "pow", 0.5)}).execute({"p": -2.0})

        comb = CombineValues("c", {
            "sum_ab": ("a", "add", "b"),
            "diff_ab": ("a", "sub", "b"),
            "prod_ab": ("a", "mul", "b"),
            "ratio_ab": ("a", "div", "b"),
            "lo": ("a", "min", "b"),
            "hi": ("a", "max", "b"),
        })
        c_out = comb.execute({
            "sum_ab_l": 10.0, "sum_ab_r": 2.0,
            "diff_ab_l": 10.0, "diff_ab_r": 2.0,
            "prod_ab_l": 10.0, "prod_ab_r": 2.0,
            "ratio_ab_l": 10.0, "ratio_ab_r": 2.0,
            "lo_l": 10.0, "lo_r": 2.0,
            "hi_l": 10.0, "hi_r": 2.0,
        })
        self.assertEqual(c_out, {"sum_ab": 12.0, "diff_ab": 8.0, "prod_ab": 20.0, "ratio_ab": 5.0, "lo": 2.0, "hi": 10.0})

        with self.assertRaises(ValueError):
            CombineValues("div0", {"r": ("a", "div", "b")}).execute({"r_l": 1.0, "r_r": 0.0})

        ord_op = OrdinalEncode("city", ("Seattle", "Bellevue", "Redmond"), unknown_index=99, start=1)
        self.assertEqual(ord_op.execute({"value": "Bellevue"}), 2)
        self.assertEqual(ord_op.execute({"value": "Tacoma"}), 99)

        q_op = Quantize("x", "xq", scale=0.1, zero_point=128, dtype="uint8")
        dq_op = Dequantize("xq", "xf", scale=0.1, zero_point=128)
        xq = q_op.execute({"value": np.array([[0.0, 1.2, -12.8, 20.0]], dtype=np.float32)})
        self.assertEqual(xq.dtype, np.uint8)
        self.assertEqual(xq.tolist(), [[128, 140, 0, 255]])
        xf = dq_op.execute({"value": xq})
        self.assertEqual(xf.dtype, np.float32)
        np.testing.assert_allclose(xf, [[0.0, 1.2, -12.8, 12.7]], atol=1e-5)

    def test_segment_mask_keypoints_ctc_bpe_token_classify(self):
        # SegmentMask argmax NCHW
        seg_arg = SegmentMask("logits", ("bg", "tumor", "edge"), layout="NCHW", activation="argmax")
        logits = np.zeros((1, 3, 2, 3), dtype=np.float32)
        logits[0, 1, 0, 1] = 5.0
        logits[0, 1, 0, 2] = 5.0
        logits[0, 2, 1, 2] = 5.0
        mask = seg_arg.execute({"value": logits})
        self.assertEqual(mask["width"], 3)
        self.assertEqual(mask["height"], 2)
        self.assertEqual(mask["rle"], [0, 1, 1, 2, 0, 2, 2, 1])
        self.assertAlmostEqual(mask["coverage"]["tumor"], 2 / 6, places=6)
        Output("mask", "mask").validate(mask)

        # SegmentMask binary sigmoid
        seg_bin = SegmentMask("logits", ("bg", "lesion"), layout="NHWC", activation="sigmoid", threshold=0.5)
        bin_logits = np.array([[[[-2.0], [3.0]], [[4.0], [-1.0]]]], dtype=np.float32)
        bin_mask = seg_bin.execute({"value": bin_logits})
        self.assertEqual(bin_mask["rle"], [0, 1, 1, 2, 0, 1])

        # DetectKeypoints coordinate + heatmap
        kp_coord = DetectKeypoints("kp", ("nose", "eye"), format="yx_score", score_threshold=0.5, skeleton=[(0, 1)])
        kp_out = kp_coord.execute({"value": np.array([[[0.2, 0.3, 0.9], [0.8, 0.7, 0.1]]], dtype=np.float32)})
        self.assertTrue(kp_out["points"][0]["visible"])
        self.assertFalse(kp_out["points"][1]["visible"])
        self.assertAlmostEqual(kp_out["points"][0]["x"], 0.3)
        Output("kp", "keypoints").validate(kp_out)

        kp_hm = DetectKeypoints("hm", ("p0",), format="heatmap_nchw", score_threshold=0.4)
        hm = np.zeros((1, 1, 4, 4), dtype=np.float32)
        hm[0, 0, 2, 1] = 0.95
        hm_out = kp_hm.execute({"value": hm})
        self.assertAlmostEqual(hm_out["points"][0]["x"], 1.5 / 4.0)
        self.assertAlmostEqual(hm_out["points"][0]["y"], 2.5 / 4.0)

        # CTCDecode
        ctc = CTCDecode("logits", ("_", "h", "i", " "), blank_id=0)
        ctc_logits = np.zeros((1, 6, 4), dtype=np.float32)
        for t, cid in enumerate((1, 1, 0, 1, 2, 2)):
            ctc_logits[0, t, cid] = 10.0
        self.assertEqual(ctc.execute({"value": ctc_logits}), "hhi")

        # TextTokenize BPE
        bpe = TextTokenize(
            "text",
            {"[PAD]": 0, "[UNK]": 1, "h": 2, "e": 3, "l": 4, "o": 5, "he": 6, "ll": 7, "lo": 8, "hell": 9, "hello": 10},
            mode="bpe", merges=["h e", "l l", "he ll", "hell o"], max_length=6,
        )
        bpe_ids = bpe.execute({"text": "hello"})
        self.assertEqual(bpe_ids.tolist(), [[10, 0, 0, 0, 0, 0]])

        # TokenClassify
        tc = TokenClassify("logits", ("O", "B-PER", "B-LOC"), mode="wordpiece", has_cls=True)
        tc_logits = np.zeros((1, 5, 3), dtype=np.float32)
        tc_logits[0, 1, 1] = 5.0  # "alice" -> B-PER
        tc_logits[0, 2, 0] = 5.0  # "in" -> O (skipped)
        tc_logits[0, 3, 2] = 5.0  # "lagos" -> B-LOC
        entities = tc.execute({"value": tc_logits, "text": "Alice in Lagos"})
        self.assertEqual([e["token"] for e in entities], ["alice", "lagos"])
        self.assertEqual([e["label"] for e in entities], ["B-PER", "B-LOC"])
        Output("entities", "tokens").validate(entities)

    def test_audio_mfcc_and_end_to_end_packaging_contract(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            wav_bytes = _write_test_wav(work / "sample.wav")
            mfcc = preprocess_audio_bytes(
                wav_bytes, sample_rate=16000, max_samples=1024, frame_length=256, frame_step=128,
                n_mels=24, n_mfcc=13, layout="NTC",
            )
            self.assertEqual(mfcc.shape, (1, 7, 13))
            self.assertTrue(np.all(np.isfinite(mfcc)))

            op = AudioPreprocess(
                sample_rate=16000, max_samples=1024, frame_length=256, frame_step=128,
                n_mels=24, n_mfcc=13,
            )
            self.assertEqual(op.output_shape(), [1, 7, 13])

            # Ensure new tabular ops package cleanly and pass android-0.8 contract assessment
            clf = LogisticRegression().fit([[1.0, 2.0, 0.0], [5.0, 1.0, 1.0]], [0, 1])
            onnx_step = OnnxModel.from_sklearn(
                clf, "clf.onnx", [("features", FloatTensorType([None, 3]))],
                root=work, inputs={"features": "features"}, outputs={"probabilities": "probs"},
            )
            spec = AppSpec(
                CombineValues("comb", {"ratio": ("a", "div", "b")}),
                MathTransform("mt", {"log_r": ("ratio", "expm1")}),
                OrdinalEncode("cat", ("low", "high"), output="cat_id"),
                TabularFeatures(("a", "log_r", "cat_id")),
                onnx_step,
                Classify("probs", ("neg", "pos"), scores_output="scores", softmax=False, top_k=2),
                name="Tier 12 Smoke",
                project_id="tier12-smoke",
                version="1.0",
                root=work,
                inputs=[
                    Input("a", float, default=1.0),
                    Input("b", float, default=2.0),
                    Input("cat", choices=("low", "high"), default="low"),
                ],
                outputs=[Output.label("prediction"), Output("scores", "scores")],
                examples=[Example("basic", {"a": 1.0, "b": 2.0, "cat": "low"})],
            )
            bundle = spec.package(work / "tier12.aether")
            manifest = read_manifest(bundle)
            report, _ = assess(manifest, load_contract())
            self.assertTrue(report["compatible"], report)

            # Confirm house_price.aether still stays 100% compatible with updated contract
            hp = Path(__file__).resolve().parents[1] / "benchmarks/bundles/house_price.aether"
            if hp.is_file():
                hp_report, _ = assess(read_manifest(hp), load_contract())
                self.assertTrue(hp_report["compatible"], hp_report)

            # Sanity-check preprocess_image_with_meta rejects invalid pad_value
            with self.assertRaises(PipelineError):
                ImagePreprocess(size=(8, 8), fit="letterbox", pad_value=300.0)
            # And unused Asset import guard
            self.assertEqual(Asset("sample.wav").path, "sample.wav")
            # And ExtractScalar stays exported
            self.assertEqual(ExtractScalar("x").index, 0)
            # And ImagePreprocess meta shape check matches preprocess_image_with_meta
            arr, meta = preprocess_image_with_meta(np.zeros((10, 20, 3), dtype=np.uint8), size=(10, 10), fit="letterbox")
            self.assertEqual(arr.shape, (1, 10, 10, 3))
            self.assertEqual(meta.tolist(), [20.0, 10.0, 10.0, 10.0, 0.0, 2.0, 10.0, 5.0])
