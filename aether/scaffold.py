"""Generate starter AetherML project skeletons for `aether init`."""

from importlib.util import find_spec
import keyword
from pathlib import Path
import re
import shutil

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

_TABULAR_APP_ONNX = """\"\"\"Starter AetherML tabular app spec (ONNX).\"\"\"

from pathlib import Path
from aether import AppSpec, Classify, Example, Input, OnnxModel, Output, TabularFeatures

app = AppSpec(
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

_IMAGE_APP_ONNX = """\"\"\"Starter AetherML vision app spec (ONNX).\"\"\"

from pathlib import Path
from aether import AppSpec, Classify, Example, ImagePreprocess, Input, OnnxModel, Output

app = AppSpec(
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

_TABULAR_APP_LITERT = """\"\"\"Starter AetherML tabular app spec (LiteRT).\"\"\"

from pathlib import Path
from aether import AppSpec, Classify, Example, Input, LiteRTModel, Output, TabularFeatures

app = AppSpec(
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

_IMAGE_APP_LITERT = """\"\"\"Starter AetherML vision app spec (LiteRT).\"\"\"

from pathlib import Path
from aether import AppSpec, Classify, Example, ImagePreprocess, Input, LiteRTModel, Output

app = AppSpec(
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
aether serve app.py
```
"""

_WRAP_README_TEMPLATE = """# {project_name}

Auto-generated AetherML app spec wrapping `{model_name}` (`{runtime}`).

```bash
aether check app.py
aether serve app.py
```

Review the `# TODO` comments in `app.py` to customize input labels, class names, and preprocessing.
"""

_TEMPLATES = {
    ("onnx", "tabular"): (_TABULAR_TRAIN_ONNX, _TABULAR_APP_ONNX),
    ("onnx", "image"): (_IMAGE_TRAIN_ONNX, _IMAGE_APP_ONNX),
    ("litert", "tabular"): (_TABULAR_TRAIN_LITERT, _TABULAR_APP_LITERT),
    ("litert", "image"): (_IMAGE_TRAIN_LITERT, _IMAGE_APP_LITERT),
}

_ONNX_TYPE_MAP = {
    "tensor(float)": "float32",
    "tensor(int32)": "int32",
    "tensor(int64)": "int64",
    "tensor(uint8)": "uint8",
    "tensor(int8)": "int8",
    "tensor(string)": "string",
}


def check_template_dependencies(runtime="onnx", kind="tabular"):
    """Return list of (package_name, pip_install_command) missing for a starter template."""
    missing = []
    if runtime == "onnx":
        if find_spec("onnxruntime") is None:
            missing.append(("onnxruntime", 'pip install "aether-mobile[onnx]"'))
        if kind == "tabular":
            if find_spec("sklearn") is None or find_spec("skl2onnx") is None:
                missing.append(("scikit-learn + skl2onnx", 'pip install "aether-mobile[sklearn]"'))
        else:
            if find_spec("torch") is None:
                missing.append(("torch", "pip install torch"))
    elif runtime == "litert":
        has_litert = find_spec("ai_edge_litert") is not None
        has_tf = find_spec("tensorflow") is not None
        if not has_tf:
            missing.append(("tensorflow (needed by train.py)", "pip install tensorflow"))
        elif not has_litert and not has_tf:
            missing.append(("ai-edge-litert", "pip install ai-edge-litert"))
    return missing


def _sanitize_identifier(raw, fallback, used):
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw)).strip("_").lower()
    if not cleaned or cleaned[0].isdigit() or keyword.iskeyword(cleaned):
        cleaned = fallback if not cleaned else f"in_{cleaned}"
    if keyword.iskeyword(cleaned) or cleaned[0].isdigit():
        cleaned = fallback
    candidate = cleaned
    suffix = 2
    while candidate in used:
        candidate = f"{cleaned}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _inspect_model(model_path: Path):
    suffix = model_path.suffix.lower()
    if suffix == ".onnx":
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise PipelineError(
                'Install onnxruntime to inspect .onnx models: pip install "aether-mobile[onnx]"'
            ) from error
        try:
            session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        except Exception as error:
            raise PipelineError(f"Could not load ONNX model '{model_path.name}': {error}") from error
        inputs = []
        for node in session.get_inputs():
            dtype = _ONNX_TYPE_MAP.get(node.type)
            if dtype is None:
                raise PipelineError(f"ONNX input '{node.name}' uses unsupported type {node.type}.")
            shape = [int(d) if type(d) is int and d > 0 else None for d in node.shape]
            inputs.append({"name": node.name, "shape": shape, "dtype": dtype})
        outputs = []
        for node in session.get_outputs():
            if node.type.startswith(("seq(", "map(")):
                raise PipelineError(
                    f"ONNX output '{node.name}' uses {node.type} (ZipMap), which Android cannot execute. "
                    "Re-export with options={'zipmap': False}."
                )
            dtype = _ONNX_TYPE_MAP.get(node.type)
            if dtype is None:
                raise PipelineError(f"ONNX output '{node.name}' uses unsupported type {node.type}.")
            shape = [int(d) if type(d) is int and d > 0 else None for d in node.shape]
            outputs.append({"name": node.name, "shape": shape, "dtype": dtype})
        return "onnx", inputs, outputs

    if suffix == ".tflite":
        import numpy as np

        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            try:
                import tensorflow as tf
            except ImportError as error:
                raise PipelineError(
                    "Install ai-edge-litert or TensorFlow to inspect .tflite models: pip install ai-edge-litert"
                ) from error
            Interpreter = tf.lite.Interpreter
        litert_dtypes = {
            np.dtype("float32"): "float32",
            np.dtype("uint8"): "uint8",
            np.dtype("int8"): "int8",
            np.dtype("int32"): "int32",
            np.dtype("int64"): "int64",
        }
        try:
            interp = Interpreter(model_path=str(model_path), num_threads=1)
            interp.allocate_tensors()
        except Exception as error:
            raise PipelineError(f"Could not load LiteRT model '{model_path.name}': {error}") from error
        inputs = []
        for detail in interp.get_input_details():
            dtype = litert_dtypes.get(np.dtype(detail["dtype"]))
            if dtype is None:
                raise PipelineError(f"LiteRT input '{detail['name']}' uses unsupported dtype {detail['dtype']}.")
            shape = [int(d) if int(d) > 0 else None for d in detail["shape"]]
            inputs.append({"name": detail["name"], "shape": shape, "dtype": dtype})
        outputs = []
        for detail in interp.get_output_details():
            dtype = litert_dtypes.get(np.dtype(detail["dtype"]))
            if dtype is None:
                raise PipelineError(f"LiteRT output '{detail['name']}' uses unsupported dtype {detail['dtype']}.")
            shape = [int(d) if int(d) > 0 else None for d in detail["shape"]]
            outputs.append({"name": detail["name"], "shape": shape, "dtype": dtype})
        return "litert", inputs, outputs

    raise PipelineError("Supply a .onnx or .tflite model file to --from-model.")


def _human_label(name: str) -> str:
    return name.replace("_", " ").replace("-", " ").strip().title() or name


def _format_literal(value):
    if isinstance(value, float):
        return repr(round(value, 6))
    if isinstance(value, list):
        return "[" + ", ".join(_format_literal(v) for v in value) + "]"
    return repr(value)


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


def _render_wrapped_app(
    *,
    project_name,
    project_id,
    model_name,
    runtime,
    imports,
    step_lines,
    input_lines,
    output_lines,
    example_line=None,
    notes=(),
):
    lines = ['"""Auto-generated AetherML app spec."""', "", "from pathlib import Path"]
    lines.append("from aether import " + ", ".join(sorted(set(imports))))
    lines.append("")
    if notes:
        for note in notes:
            lines.append(f"# TODO: {note}")
        lines.append("")
    lines.append("app = AppSpec(")
    for line in step_lines:
        lines.append(f"    {line},")
    lines.append(f"    name={project_name!r},")
    lines.append(f"    project_id={project_id!r},")
    lines.append('    version="0.1",')
    lines.append("    root=Path(__file__).resolve().parent,")
    lines.append("    inputs=[")
    for line in input_lines:
        lines.append(f"        {line},")
    lines.append("    ],")
    lines.append("    outputs=[")
    for line in output_lines:
        lines.append(f"        {line},")
    lines.append("    ],")
    if example_line is not None:
        lines.append("    examples=[")
        lines.append(f"        {example_line},")
        lines.append("    ],")
    lines.append(")")
    lines.append("")
    return "\n".join(lines)


def init_from_model(directory, model_path, *, force=False):
    """Inspect an existing .onnx or .tflite model and scaffold a ready-to-run app.py."""
    src_model = Path(model_path).resolve()
    if not src_model.is_file():
        raise PipelineError(f"Model file not found: {src_model}")
    runtime, in_specs, out_specs = _inspect_model(src_model)
    if not in_specs or not out_specs:
        raise PipelineError("Model must declare at least one input and one output tensor.")

    target_dir = Path(directory).resolve()
    app_file = target_dir / "app.py"
    readme_file = target_dir / "README.md"
    if not force:
        existing = [p.name for p in (app_file, readme_file) if p.exists()]
        if existing:
            raise PipelineError(f"Refusing to overwrite existing file(s): {', '.join(existing)}. Pass --force to replace.")

    target_dir.mkdir(parents=True, exist_ok=True)
    dst_model = target_dir / src_model.name
    created = []
    if src_model != dst_model:
        if dst_model.exists() and not force:
            raise PipelineError(f"Refusing to overwrite existing file: {dst_model.name}. Pass --force to replace.")
        shutil.copy2(src_model, dst_model)
        created.append(dst_model)

    raw_name = src_model.stem or target_dir.name or "model"
    project_id = re.sub(r"[^a-z0-9_-]+", "-", raw_name.lower()).strip("-_")[:80] or "wrapped-model"
    project_name = _human_label(raw_name)[:80] or "Wrapped Model"

    imports = {"AppSpec", "Example", "Input", "Output", "OnnxModel" if runtime == "onnx" else "LiteRTModel"}
    model_cls = "OnnxModel" if runtime == "onnx" else "LiteRTModel"
    step_lines = []
    input_lines = []
    default_example_inputs = {}
    model_in_bindings = {}
    notes = []
    used_vars = set()
    summary_parts = []

    # Input inference
    single_in = in_specs[0] if len(in_specs) == 1 else None
    in_shape = single_in["shape"] if single_in is not None else []
    in_dtype = single_in["dtype"] if single_in is not None else ""

    if single_in is not None and len(in_shape) == 4 and in_dtype in ("float32", "uint8", "int8"):
        # Detect NCHW vs NHWC image input
        if in_shape[1] in (1, 3):
            layout = "NCHW"
            channels, height, width = in_shape[1], in_shape[2] or 224, in_shape[3] or 224
        elif in_shape[3] in (1, 3):
            layout = "NHWC"
            height, width, channels = in_shape[1] or 224, in_shape[2] or 224, in_shape[3]
        else:
            raise PipelineError(
                f"Could not infer image layout (expected 1 or 3 channels) for input shape {in_shape}."
            )
        from PIL import Image

        color = "grayscale" if channels == 1 else "rgb"
        sample_png = target_dir / "sample.png"
        if not sample_png.exists() or force:
            Image.new("RGB", (width, height), (120, 160, 210)).save(sample_png)
            created.append(sample_png)
        imports.add("ImagePreprocess")
        scale_expr = "1 / 255.0" if in_dtype == "float32" else "1.0"
        step_lines.append(
            f'ImagePreprocess("image", "pixels", size=({height}, {width}), color={color!r}, '
            f'layout={layout!r}, scale={scale_expr}, dtype={in_dtype!r})'
        )
        input_lines.append('Input("image", "image", label="Input image")')
        model_in_bindings[single_in["name"]] = "pixels"
        default_example_inputs["image"] = "sample.png"
        if in_dtype == "float32":
            notes.append("Adjust ImagePreprocess mean/std/scale/fit if your model expects ImageNet or [-1, 1] normalization.")
        summary_parts.append(f"image {height}x{width} {color} {layout} ({in_dtype})")

    elif single_in is not None and len(in_shape) == 2 and in_dtype in ("float32", "int32", "int64") and in_shape[1] is not None and 1 <= in_shape[1] <= 64 and not any(
        tok in single_in["name"].lower() for tok in ("input_ids", "token_ids")
    ):
        n_feat = in_shape[1]
        imports.add("TabularFeatures")
        feat_names = [_sanitize_identifier(f"feature_{i + 1}", f"feature_{i + 1}", used_vars) for i in range(n_feat)]
        kind_py = "int" if in_dtype in ("int32", "int64") else "float"
        for idx, fname in enumerate(feat_names):
            default_val = 0 if kind_py == "int" else 0.0
            input_lines.append(f'Input({fname!r}, {kind_py}, label="Feature {idx + 1}", default={default_val!r})')
            default_example_inputs[fname] = default_val
        feat_tuple = "(" + ", ".join(repr(f) for f in feat_names) + (",)" if n_feat == 1 else ")")
        step_lines.append(f'TabularFeatures({feat_tuple}, output="features", dtype={in_dtype!r})')
        model_in_bindings[single_in["name"]] = "features"
        notes.append("Rename feature_1..feature_N and set realistic defaults matching your training data.")
        summary_parts.append(f"tabular {n_feat} features ({in_dtype})")

    elif (
        len(in_specs) in (1, 2)
        and in_specs[0]["dtype"] in ("int32", "int64")
        and len(in_specs[0]["shape"]) == 2
        and (in_specs[0]["shape"][1] or 0) >= 1
        and (len(in_specs) == 1 or "mask" in in_specs[1]["name"].lower())
    ):
        seq_len = in_specs[0]["shape"][1]
        imports.add("TextTokenize")
        mask_arg = ""
        if len(in_specs) == 2:
            mask_arg = ', mask_output="attention_mask"'
            model_in_bindings[in_specs[1]["name"]] = "attention_mask"
        step_lines.append(
            f'TextTokenize("text", {{"[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3}}, '
            f'output="input_ids"{mask_arg}, max_length={seq_len}, mode="whitespace", dtype={in_specs[0]["dtype"]!r})'
        )
        input_lines.append('Input("text", str, label="Input text", default="hello world")')
        model_in_bindings[in_specs[0]["name"]] = "input_ids"
        default_example_inputs["text"] = "hello world"
        notes.append("Replace the starter vocab dictionary in TextTokenize with your model's real vocabulary.")
        summary_parts.append(f"text sequence len={seq_len} ({in_specs[0]['dtype']})")

    else:
        for idx, spec in enumerate(in_specs):
            shape = spec["shape"]
            dtype = spec["dtype"]
            is_scalar = len(shape) == 0 or (len(shape) == 1 and shape[0] in (1, None)) or (
                len(shape) == 2 and shape[0] in (1, None) and shape[1] in (1, None)
            )
            if not is_scalar:
                raise PipelineError(
                    f"Input '{spec['name']}' has shape {shape} ({dtype}) which cannot be auto-wrapped yet. "
                    "Declare it manually in app.py using ImagePreprocess, AudioPreprocess, TextTokenize, or TabularFeatures."
                )
            var_name = _sanitize_identifier(spec["name"], f"input_{idx + 1}", used_vars)
            if dtype == "string":
                kind_py = "str"
                default_val = "example"
            elif dtype in ("int32", "int64", "uint8", "int8"):
                kind_py = "int"
                default_val = 0
            else:
                kind_py = "float"
                default_val = 0.0
            input_lines.append(f"Input({var_name!r}, {kind_py}, label={_human_label(var_name)!r}, default={default_val!r})")
            model_in_bindings[spec["name"]] = var_name
            default_example_inputs[var_name] = default_val
        summary_parts.append(f"{len(in_specs)} scalar input(s)")

    # Output bindings & post-processing inference
    model_out_bindings = {}
    out_vars = []
    for idx, spec in enumerate(out_specs):
        var = _sanitize_identifier(spec["name"], f"output_{idx + 1}", used_vars)
        model_out_bindings[spec["name"]] = var
        out_vars.append((spec, var))

    in_dict_expr = "{" + ", ".join(f"{k!r}: {v!r}" for k, v in model_in_bindings.items()) + "}"
    out_dict_expr = "{" + ", ".join(f"{k!r}: {v!r}" for k, v in model_out_bindings.items()) + "}"
    step_lines.append(f"{model_cls}({src_model.name!r}, inputs={in_dict_expr}, outputs={out_dict_expr})")

    # Pick the primary numeric output (prefer probabilities/probs/scores/logits when multi-output sklearn ONNX)
    primary_spec, primary_var = out_vars[0]
    if len(out_vars) > 1:
        preferred = next(
            ((s, v) for s, v in out_vars if s["dtype"] == "float32" and any(k in s["name"].lower() for k in ("prob", "score", "logit"))),
            None,
        )
        if preferred is not None:
            primary_spec, primary_var = preferred

    output_lines = []
    p_shape = primary_spec["shape"]
    p_dtype = primary_spec["dtype"]
    is_scalar_out = p_dtype in ("float32", "int32", "int64") and (
        len(p_shape) == 0
        or (len(p_shape) == 1 and p_shape[0] in (1, None))
        or (len(p_shape) == 2 and p_shape[0] in (1, None) and p_shape[1] == 1)
    )
    is_class_out = (
        p_dtype == "float32"
        and len(p_shape) == 2
        and p_shape[1] is not None
        and 2 <= p_shape[1] <= 1000
    )

    if is_scalar_out:
        imports.add("ExtractScalar")
        step_lines.append(f'ExtractScalar({primary_var!r}, output="prediction")')
        output_lines.append('Output("prediction", "score", label="Prediction")')
        summary_parts.append("scalar output")
    elif is_class_out:
        n_cls = p_shape[1]
        labels = tuple(f"class_{i}" for i in range(n_cls))
        already_probs = any(k in primary_spec["name"].lower() for k in ("prob", "score"))
        imports.add("Classify")
        step_lines.append(
            f'Classify({primary_var!r}, {labels!r}, scores_output="scores", softmax={not already_probs})'
        )
        output_lines.append('Output.label("prediction", label="Prediction")')
        output_lines.append('Output("scores", "scores", label="Scores")')
        notes.append(f"Replace class_0..class_{n_cls - 1} in Classify with your real class labels.")
        summary_parts.append(f"classifier ({n_cls} classes)")
    else:
        output_lines.append(f'Output({primary_var!r}, "json", label={_human_label(primary_var)!r})')
        notes.append("Choose a richer Output view (score, scores, boxes, mask, keypoints, tokens) if desired.")
        summary_parts.append(f"json output {p_shape}")

    # First write app.py without an example, run it once to capture real expected outputs, then embed Example.
    initial_code = _render_wrapped_app(
        project_name=project_name,
        project_id=project_id,
        model_name=src_model.name,
        runtime=runtime,
        imports=imports,
        step_lines=step_lines,
        input_lines=input_lines,
        output_lines=output_lines,
        example_line=None,
        notes=notes,
    )
    app_file.write_text(initial_code, encoding="utf-8")

    # Compute verified Example by executing the generated spec once
    example_line = None
    try:
        from .cli import _load_spec

        loaded = _load_spec(app_file)
        run_inputs = {
            k: (target_dir / v if k == "image" and isinstance(v, str) and (target_dir / v).is_file() else v)
            for k, v in default_example_inputs.items()
        }
        expected = loaded.run(run_inputs)["outputs"]
        example_line = (
            f'Example("sample", {default_example_inputs!r}, '
            f'expected={_format_literal(expected)}, tolerance=1e-4)'
        )
    except Exception:
        # Leave app.py valid without an auto-generated example if dummy forward pass fails
        notes.append("Add an Example(...) with real sample inputs and expected outputs.")

    final_code = _render_wrapped_app(
        project_name=project_name,
        project_id=project_id,
        model_name=src_model.name,
        runtime=runtime,
        imports=imports,
        step_lines=step_lines,
        input_lines=input_lines,
        output_lines=output_lines,
        example_line=example_line,
        notes=notes,
    )
    app_file.write_text(final_code, encoding="utf-8")
    created.append(app_file)

    readme_file.write_text(
        _WRAP_README_TEMPLATE.format(project_name=project_name, model_name=src_model.name, runtime=runtime),
        encoding="utf-8",
    )
    created.append(readme_file)
    return {
        "created": created,
        "runtime": runtime,
        "summary": ", ".join(summary_parts),
        "example_verified": example_line is not None,
    }
