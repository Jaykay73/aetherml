"""Generate starter AetherML project skeletons for `aether init`."""

from pathlib import Path

from .schema import PipelineError


_TABULAR_TRAIN_ONNX = """\"\"\"Train and export a starter ONNX tabular classifier.\"\"\"

from pathlib import Path
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
X = [[0.2, 0.3], [0.4, 0.1], [2.5, 2.8], [3.1, 2.2]]
y = [0, 0, 1, 1]

clf = LogisticRegression().fit(X, y)
onnx_bytes = convert_sklearn(
    clf,
    initial_types=[("features", FloatTensorType([None, 2]))],
    options={"zipmap": False},
).SerializeToString()
(ROOT / "model.onnx").write_bytes(onnx_bytes)
print("Wrote", ROOT / "model.onnx")
"""

_TABULAR_APP_ONNX = """\"\"\"Starter AetherML tabular pipeline (ONNX).\"\"\"

from pathlib import Path
from aether import Classify, Example, Input, OnnxModel, Output, Pipeline, TabularFeatures

pipeline = Pipeline(
    TabularFeatures(("feature_a", "feature_b"), output="features"),
    OnnxModel(
        "model.onnx",
        inputs={"features": "features"},
        outputs={"probabilities": "probs"},
    ),
    Classify("probs", ("class_zero", "class_one"), scores_output="scores"),
    name="__PROJECT_NAME__",
    project_id="__PROJECT_ID__",
    version="0.1",
    root=Path(__file__).resolve().parent,
    inputs=[
        Input("feature_a", float, label="Feature A", default=0.3),
        Input("feature_b", float, label="Feature B", default=0.2),
    ],
    outputs=[
        Output.label("prediction", label="Prediction"),
        Output("scores", "scores", label="Class scores"),
    ],
    examples=[
        Example("low", {"feature_a": 0.2, "feature_b": 0.3}, {"prediction": "class_zero", "scores": [0.75, 0.25]}, tolerance=0.25),
    ],
)
"""

_IMAGE_TRAIN_ONNX = """\"\"\"Export a starter PyTorch image classifier to ONNX.\"\"\"

from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent


class TinyColorNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(3, 2)
        with torch.no_grad():
            self.head.weight.copy_(torch.tensor([[3.0, -2.0, -2.0], [-2.0, 3.0, -2.0]]))
            self.head.bias.zero_()

    def forward(self, x):
        pooled = x.mean(dim=(2, 3))
        return self.head(pooled)


model = TinyColorNet().eval()
torch.onnx.export(
    model,
    torch.zeros(1, 3, 16, 16),
    str(ROOT / "model.onnx"),
    input_names=["image"],
    output_names=["logits"],
    opset_version=17,
    dynamo=False,
)
Image.new("RGB", (16, 16), (220, 40, 40)).save(ROOT / "red_sample.png")
print("Wrote", ROOT / "model.onnx", "and", ROOT / "red_sample.png")
"""

_IMAGE_APP_ONNX = """\"\"\"Starter AetherML vision pipeline (ONNX).\"\"\"

from pathlib import Path
from aether import Classify, Example, ImagePreprocess, Input, OnnxModel, Output, Pipeline

pipeline = Pipeline(
    ImagePreprocess("image", "pixels", size=(16, 16), layout="NCHW", scale=1 / 255.0),
    OnnxModel("model.onnx", inputs="pixels", outputs="logits"),
    Classify("logits", ("red", "green"), scores_output="scores", softmax=True),
    name="__PROJECT_NAME__",
    project_id="__PROJECT_ID__",
    version="0.1",
    root=Path(__file__).resolve().parent,
    inputs=[Input("image", "image", label="Sample image")],
    outputs=[
        Output.label("prediction", label="Predicted color"),
        Output("scores", "scores", label="Confidence"),
    ],
    examples=[
        Example("red_card", {"image": "red_sample.png"}, {"prediction": "red", "scores": [0.98, 0.02]}, tolerance=0.05),
    ],
)
"""

_TABULAR_TRAIN_LITERT = """\"\"\"Train and export a starter LiteRT (.tflite) tabular classifier.\"\"\"

from pathlib import Path
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
inp = tf.keras.Input(shape=(2,), dtype=tf.float32)
layer = tf.keras.layers.Dense(2)
model = tf.keras.Model(inp, layer(inp))
layer.set_weights([np.array([[-2.0, 2.0], [-2.0, 2.0]], dtype=np.float32), np.array([1.5, -1.5], dtype=np.float32)])
(ROOT / "model.tflite").write_bytes(tf.lite.TFLiteConverter.from_keras_model(model).convert())
print("Wrote", ROOT / "model.tflite")
"""

_TABULAR_APP_LITERT = """\"\"\"Starter AetherML tabular pipeline (LiteRT).\"\"\"

from pathlib import Path
from aether import Classify, Example, Input, LiteRTModel, Output, Pipeline, TabularFeatures

pipeline = Pipeline(
    TabularFeatures(("feature_a", "feature_b"), output="features"),
    LiteRTModel("model.tflite", inputs="features", outputs="logits"),
    Classify("logits", ("low", "high"), scores_output="scores", softmax=True),
    name="__PROJECT_NAME__",
    project_id="__PROJECT_ID__",
    version="0.1",
    root=Path(__file__).resolve().parent,
    inputs=[
        Input("feature_a", float, label="Feature A", default=0.1),
        Input("feature_b", float, label="Feature B", default=0.1),
    ],
    outputs=[
        Output.label("prediction", label="Prediction"),
        Output("scores", "scores", label="Confidence"),
    ],
    examples=[
        Example("low_case", {"feature_a": 0.1, "feature_b": 0.1}, {"prediction": "low", "scores": [0.9, 0.1]}, tolerance=0.15),
    ],
)
"""

_IMAGE_TRAIN_LITERT = """\"\"\"Export a starter Keras image classifier to LiteRT (.tflite).\"\"\"

from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
inp = tf.keras.Input(shape=(16, 16, 3), batch_size=1, dtype=tf.float32)
pooled = tf.keras.layers.GlobalAveragePooling2D()(inp)
head = tf.keras.layers.Dense(2)
model = tf.keras.Model(inp, head(pooled))
head.set_weights([np.array([[3.0, -2.0], [-2.0, 3.0], [-2.0, -2.0]], dtype=np.float32), np.zeros(2, dtype=np.float32)])
(ROOT / "model.tflite").write_bytes(tf.lite.TFLiteConverter.from_keras_model(model).convert())
Image.new("RGB", (16, 16), (220, 40, 40)).save(ROOT / "red_sample.png")
print("Wrote", ROOT / "model.tflite", "and", ROOT / "red_sample.png")
"""

_IMAGE_APP_LITERT = """\"\"\"Starter AetherML vision pipeline (LiteRT).\"\"\"

from pathlib import Path
from aether import Classify, Example, ImagePreprocess, Input, LiteRTModel, Output, Pipeline

pipeline = Pipeline(
    ImagePreprocess("image", "pixels", size=(16, 16), layout="NHWC", scale=1 / 255.0),
    LiteRTModel("model.tflite", inputs="pixels", outputs="logits"),
    Classify("logits", ("red", "green"), scores_output="scores", softmax=True),
    name="__PROJECT_NAME__",
    project_id="__PROJECT_ID__",
    version="0.1",
    root=Path(__file__).resolve().parent,
    inputs=[Input("image", "image", label="Sample image")],
    outputs=[
        Output.label("prediction", label="Predicted color"),
        Output("scores", "scores", label="Confidence"),
    ],
    examples=[
        Example("red_card", {"image": "red_sample.png"}, {"prediction": "red", "scores": [0.98, 0.02]}, tolerance=0.05),
    ],
)
"""

_README_TEMPLATE = """# {project_name}

Starter AetherML project (`{runtime}`, `{kind}`).

```bash
python train.py
aether check app.py
aether serve app.py --app-url https://jaykay73.github.io/aetherml/open.html
```
"""

_TEMPLATES = {
    ("onnx", "tabular"): (_TABULAR_TRAIN_ONNX, _TABULAR_APP_ONNX),
    ("onnx", "image"): (_IMAGE_TRAIN_ONNX, _IMAGE_APP_ONNX),
    ("litert", "tabular"): (_TABULAR_TRAIN_LITERT, _TABULAR_APP_LITERT),
    ("litert", "image"): (_IMAGE_TRAIN_LITERT, _IMAGE_APP_LITERT),
}


def init_project(directory, *, runtime="onnx", kind="tabular", force=False):
    """Create a starter train.py, app.py, and README.md inside directory."""
    if runtime not in ("onnx", "litert"):
        raise PipelineError("Choose runtime 'onnx' or 'litert'.")
    if kind not in ("tabular", "image"):
        raise PipelineError("Choose starter kind 'tabular' or 'image'.")
    target_dir = Path(directory).resolve()
    raw_name = target_dir.name or "aether-starter"
    project_id = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in raw_name.lower()).strip("-_") or "aether-starter"
    project_id = project_id[:80]
    project_name = raw_name.replace("-", " ").replace("_", " ").strip().title() or "Aether Starter"

    targets = {
        "train.py": _TEMPLATES[(runtime, kind)][0],
        "app.py": (
            _TEMPLATES[(runtime, kind)][1]
            .replace("__PROJECT_NAME__", project_name[:80])
            .replace("__PROJECT_ID__", project_id)
        ),
        "README.md": _README_TEMPLATE.format(project_name=project_name[:80], runtime=runtime, kind=kind),
    }
    if not force:
        existing = [name for name in targets if (target_dir / name).exists()]
        if existing:
            raise PipelineError(f"Refusing to overwrite existing file(s): {', '.join(existing)}. Pass --force to replace.")
    target_dir.mkdir(parents=True, exist_ok=True)
    created = []
    for name, body in targets.items():
        path = target_dir / name
        path.write_text(body, encoding="utf-8")
        created.append(path)
    return created
