"""PyTorch CNN shape classifier exported to ONNX with NCHW preprocessing."""

from PIL import Image

from aether import Asset, Classify, Example, ImagePreprocess, Input, OnnxModel, Output, Pipeline
from examples.train_models import MODELS_DIR, SHAPE_LABELS, ensure_models


ensure_models(MODELS_DIR)

_preprocess = ImagePreprocess(
    "image", "pixels",
    size=(32, 32), color="rgb", resize="bilinear", layout="NCHW",
    scale=1.0 / 255.0, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), dtype="float32",
    label="Resize & normalize NCHW",
)
_model_step = OnnxModel("shapes_cnn.onnx", "pixels", "logits", label="Run PyTorch ONNX CNN")
_classify = Classify("logits", SHAPE_LABELS, scores_output="scores", softmax=True, label="Softmax class scores")


def _expected(filename):
    with Image.open(MODELS_DIR / filename) as img:
        pixels = _preprocess.execute({"image": img})
    logits = _model_step.execute({"in_0": pixels}, MODELS_DIR / "shapes_cnn.onnx")
    return _classify.execute({"value": logits})


pipeline = Pipeline(
    _preprocess,
    _model_step,
    _classify,
    name="Shape classifier (ONNX)",
    project_id="shapes-pytorch-onnx",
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
