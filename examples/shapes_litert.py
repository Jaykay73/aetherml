"""Keras CNN shape classifier exported to LiteRT (.tflite) with NHWC preprocessing."""

from PIL import Image

from aether import Asset, Classify, Example, ImagePreprocess, Input, LiteRTModel, Output, Pipeline
from examples.train_models import MODELS_DIR, SHAPE_LABELS, ensure_models


ensure_models(MODELS_DIR)

_preprocess = ImagePreprocess(
    "image", "pixels",
    size=(32, 32), color="rgb", resize="bilinear", layout="NHWC",
    scale=1.0 / 255.0, dtype="float32",
    label="Resize & scale NHWC",
)
_model_step = LiteRTModel("shapes_cnn.tflite", "pixels", "probs", label="Run Keras LiteRT CNN")
_classify = Classify("probs", SHAPE_LABELS, scores_output="scores", softmax=False, label="Select top shape")


def _expected(filename):
    with Image.open(MODELS_DIR / filename) as img:
        pixels = _preprocess.execute({"image": img})
    probs = _model_step.execute({"in_0": pixels}, MODELS_DIR / "shapes_cnn.tflite")
    return _classify.execute({"value": probs})


pipeline = Pipeline(
    _preprocess,
    _model_step,
    _classify,
    name="Shape classifier (LiteRT)",
    project_id="shapes-keras-litert",
    version="1",
    root=MODELS_DIR,
    inputs=[Input("image", "image", "Shape photo", orientation="preserve")],
    outputs=[
        Output.label("prediction", "Predicted shape"),
        Output("scores", "scores", "Class probabilities"),
    ],
    examples=[
        Example(name, {"image": Asset(f"{name}.png")}, _expected(f"{name}.png"), tolerance=1e-4)
        for name in SHAPE_LABELS
    ],
)
