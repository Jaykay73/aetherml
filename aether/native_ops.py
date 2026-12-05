"""Data-only preprocessing and postprocessing operations shared by desktop Python and Android Java."""

from collections.abc import Mapping
import math
import re

import numpy as np

from .schema import PipelineError, check_key, finite_number


NATIVE_EXECUTION = "native-pipeline-v1"
MAX_STEPS = 32
MAX_FIELDS = 64
MAX_CLASSES = 1024
MAX_EXAMPLES = 16
MAX_IMAGE_PIXELS = 12_000_000
MAX_IMAGE_DIM = 4096
MAX_NUMBER = 1e12
MIN_INTEGER, MAX_INTEGER = -(2**31), 2**31 - 1
SUPPORTED_TENSOR_DTYPES = ("float32", "int32", "int64", "uint8", "int8", "string")
MATH_OPS = ("log", "log1p", "sqrt", "abs", "clip")


def _text(value, limit=80):
    return (isinstance(value, str) and bool(value.strip()) and len(value) <= limit
            and not any(ord(ch) < 32 or 0xD800 <= ord(ch) <= 0xDFFF for ch in value))


def _key(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", value) is not None


def _number(value):
    return type(value) in (int, float) and -MAX_NUMBER <= value <= MAX_NUMBER


def _scalar_number(value, label="value"):
    if type(value) is bool:
        return 1.0 if value else 0.0
    if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > MAX_NUMBER:
        raise ValueError(f"{label} must be a finite number between -1e12 and 1e12.")
    return float(value)


def _check_finite(value):
    if not math.isfinite(value) or abs(value) > MAX_NUMBER:
        raise ValueError("The numeric operation exceeded its finite range.")
    return value


def _input_value(field, value, from_form=False):
    label = field["label"]
    kind = field["type"]
    if kind == "toggle":
        if type(value) is not bool:
            raise ValueError(f"Choose a value for {label}.")
        return value
    if kind == "choice":
        if not isinstance(value, str) or value not in field["choices"]:
            raise ValueError(f"Choose an option for {label}.")
        return value
    if kind == "text":
        if not isinstance(value, str):
            raise ValueError(f"Enter text for {label}.")
        if field.get("required") and not value.strip():
            raise ValueError(f"Enter text for {label}.")
        return value
    integer = kind == "integer"
    if from_form and isinstance(value, str):
        text = value.strip()
        pattern = r"[+-]?[0-9]+" if integer else r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
        if len(text) <= 128 and re.fullmatch(pattern, text):
            value = int(text) if integer else float(text)
    if integer and type(value) is not int:
        raise ValueError(f"Enter a whole number for {label}.")
    if type(value) not in (int, float):
        raise ValueError(f"Enter a number for {label}.")
    if integer and not MIN_INTEGER <= value <= MAX_INTEGER:
        raise ValueError(f"{label} must be between {MIN_INTEGER} and {MAX_INTEGER}.")
    if not _number(value):
        raise ValueError(f"{label} must be finite and between -1e12 and 1e12.")
    if "minimum" in field and value < field["minimum"]:
        raise ValueError(f"{label} must be at least {field['minimum']}.")
    if "maximum" in field and value > field["maximum"]:
        raise ValueError(f"{label} must be at most {field['maximum']}.")
    return value if integer else float(value)


def native_input_values(fields, values, from_form=False):
    result = {}
    for field in fields:
        name = field["name"]
        value = values.get(name)
        if field["type"] == "image":
            result[name] = value
        else:
            result[name] = _input_value(field, value, from_form)
    return result


def preprocess_image_array(rgb_uint8, *, size, color="rgb", resize="bilinear", layout="NHWC",
                           scale=1.0, mean=None, std=None, dtype="float32"):
    """Deterministically resize, normalize, and format an RGB uint8 [H, W, 3] image array."""
    if rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3:
        raise ValueError("Expected an RGB image array.")
    src_h, src_w, _ = rgb_uint8.shape
    if src_h < 1 or src_w < 1 or src_h * src_w > MAX_IMAGE_PIXELS:
        raise ValueError("Choose an image of 12 megapixels or less.")
    dst_h, dst_w = size
    pixels = rgb_uint8.astype(np.float32)
    if color == "grayscale":
        pixels = (
            pixels[:, :, 0:1] * np.float32(0.299)
            + pixels[:, :, 1:2] * np.float32(0.587)
            + pixels[:, :, 2:3] * np.float32(0.114)
        )
    if resize == "nearest":
        sy = np.floor((np.arange(dst_h, dtype=np.float32) + np.float32(0.5)) * (np.float32(src_h) / np.float32(dst_h)))
        sx = np.floor((np.arange(dst_w, dtype=np.float32) + np.float32(0.5)) * (np.float32(src_w) / np.float32(dst_w)))
        iy = np.clip(sy.astype(np.int32), 0, src_h - 1)
        ix = np.clip(sx.astype(np.int32), 0, src_w - 1)
        out = pixels[iy[:, None], ix[None, :], :]
    else:
        sy = (np.arange(dst_h, dtype=np.float32) + np.float32(0.5)) * (np.float32(src_h) / np.float32(dst_h)) - np.float32(0.5)
        sx = (np.arange(dst_w, dtype=np.float32) + np.float32(0.5)) * (np.float32(src_w) / np.float32(dst_w)) - np.float32(0.5)
        sy = np.clip(sy, np.float32(0.0), np.float32(src_h - 1))
        sx = np.clip(sx, np.float32(0.0), np.float32(src_w - 1))
        y0 = np.floor(sy).astype(np.int32)
        x0 = np.floor(sx).astype(np.int32)
        y1 = np.minimum(y0 + 1, src_h - 1)
        x1 = np.minimum(x0 + 1, src_w - 1)
        fy = (sy - y0.astype(np.float32))[:, None, None]
        fx = (sx - x0.astype(np.float32))[None, :, None]
        c00 = pixels[y0[:, None], x0[None, :], :]
        c01 = pixels[y0[:, None], x1[None, :], :]
        c10 = pixels[y1[:, None], x0[None, :], :]
        c11 = pixels[y1[:, None], x1[None, :], :]
        top = c00 * (np.float32(1.0) - fx) + c01 * fx
        bot = c10 * (np.float32(1.0) - fx) + c11 * fx
        out = top * (np.float32(1.0) - fy) + bot * fy
    if scale != 1.0:
        out = out * np.float32(scale)
    if mean is not None and std is not None:
        mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, -1)
        std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, -1)
        out = (out - mean_arr) / std_arr
    if dtype == "uint8":
        out = np.clip(np.floor(out + np.float32(0.5)), 0, 255).astype(np.uint8)
    elif dtype == "int8":
        out = np.clip(np.floor(out + np.float32(0.5)), -128, 127).astype(np.int8)
    else:
        out = out.astype(np.float32)
    if layout == "NCHW":
        out = np.transpose(out, (2, 0, 1))
    return np.ascontiguousarray(out[np.newaxis, ...])


class ImagePreprocess:
    """Decode, resize, normalize, and format an image input into a model tensor."""

    def __init__(
        self, input="image", output="pixels", *, size, color="rgb", resize="bilinear",
        layout="NHWC", scale=1.0, mean=None, std=None, dtype="float32",
        name="image_preprocess", label=None,
    ):
        for key in (input, output, name):
            check_key(key)
        if not isinstance(size, (tuple, list)) or len(size) != 2:
            raise PipelineError("ImagePreprocess needs size=(height, width).")
        height, width = size
        if (type(height) is not int or type(width) is not int
                or not 1 <= height <= MAX_IMAGE_DIM or not 1 <= width <= MAX_IMAGE_DIM
                or height * width > MAX_IMAGE_PIXELS):
            raise PipelineError(f"ImagePreprocess size dimensions must be between 1 and {MAX_IMAGE_DIM}.")
        if color not in ("rgb", "grayscale"):
            raise PipelineError("ImagePreprocess color must be 'rgb' or 'grayscale'.")
        if resize not in ("bilinear", "nearest"):
            raise PipelineError("ImagePreprocess resize must be 'bilinear' or 'nearest'.")
        if layout not in ("NHWC", "NCHW"):
            raise PipelineError("ImagePreprocess layout must be 'NHWC' or 'NCHW'.")
        if dtype not in ("float32", "uint8", "int8"):
            raise PipelineError("ImagePreprocess dtype must be 'float32', 'uint8', or 'int8'.")
        if not finite_number(scale) or scale <= 0:
            raise PipelineError("ImagePreprocess scale must be a positive finite number.")
        channels = 3 if color == "rgb" else 1
        norm_mean = None
        norm_std = None
        if mean is not None or std is not None:
            norm_mean = [0.0] * channels if mean is None else [float(x) for x in mean]
            norm_std = [1.0] * channels if std is None else [float(x) for x in std]
            if len(norm_mean) != channels or len(norm_std) != channels:
                raise PipelineError(f"ImagePreprocess mean/std must have {channels} value(s) for {color}.")
            if any(not finite_number(x) for x in norm_mean) or any(not finite_number(x) or x <= 0 for x in norm_std):
                raise PipelineError("ImagePreprocess mean must be finite and std must be positive finite.")
        self.input = input
        self.output = output
        self.size = (height, width)
        self.color = color
        self.resize = resize
        self.layout = layout
        self.scale = float(scale)
        self.mean = norm_mean
        self.std = norm_std
        self.dtype = dtype
        self.name = name
        self.label = label

    def output_shape(self):
        h, w = self.size
        c = 3 if self.color == "rgb" else 1
        return [1, h, w, c] if self.layout == "NHWC" else [1, c, h, w]

    def manifest(self):
        entry = {
            "kind": "image_preprocess",
            "name": self.name,
            "inputs": {"image": {"value": self.input}},
            "outputs": [self.output],
            "size": list(self.size),
            "color": self.color,
            "resize": self.resize,
            "layout": self.layout,
            "scale": self.scale,
            "dtype": self.dtype,
        }
        if self.mean is not None:
            entry["mean"] = list(self.mean)
            entry["std"] = list(self.std)
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        image = values["image"]
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        return preprocess_image_array(
            rgb, size=self.size, color=self.color, resize=self.resize, layout=self.layout,
            scale=self.scale, mean=self.mean, std=self.std, dtype=self.dtype,
        )


class TabularFeatures:
    """Pack named scalar inputs into a typed 1D or 2D tensor."""

    def __init__(self, fields, *, output="features", dtype="float32", rank=2, name="tabular_features", label=None):
        if not isinstance(fields, (list, tuple)) or not 1 <= len(fields) <= MAX_FIELDS:
            raise PipelineError(f"TabularFeatures needs 1 to {MAX_FIELDS} field names.")
        for item in (*fields, output, name):
            check_key(item)
        if len(set(fields)) != len(fields):
            raise PipelineError("TabularFeatures cannot repeat an input field.")
        if dtype not in ("float32", "int32", "int64"):
            raise PipelineError("TabularFeatures dtype must be 'float32', 'int32', or 'int64'.")
        if rank not in (1, 2):
            raise PipelineError("TabularFeatures rank must be 1 or 2.")
        self.fields = tuple(fields)
        self.output = output
        self.dtype = dtype
        self.rank = rank
        self.name = name
        self.label = label

    def output_shape(self):
        return [1, len(self.fields)] if self.rank == 2 else [len(self.fields)]

    def manifest(self):
        entry = {
            "kind": "tabular_features",
            "name": self.name,
            "order": list(self.fields),
            "dtype": self.dtype,
            "rank": self.rank,
            "inputs": {name: {"value": name} for name in self.fields},
            "outputs": [self.output],
        }
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        row = []
        for field in self.fields:
            raw = values[field]
            val = _scalar_number(raw, field)
            if self.dtype in ("int32", "int64"):
                if type(raw) not in (int, bool):
                    raise ValueError(f"Field '{field}' must be an integer for {self.dtype} packing.")
                val = int(raw)
                if self.dtype == "int32" and not MIN_INTEGER <= val <= MAX_INTEGER:
                    raise ValueError(f"Field '{field}' exceeds 32-bit integer range.")
            row.append(val)
        np_dtype = {"float32": np.float32, "int32": np.int32, "int64": np.int64}[self.dtype]
        arr = np.array(row, dtype=np_dtype)
        return arr.reshape(1, -1) if self.rank == 2 else arr


class AffineValues:
    """Map each named output to (input name, scale, offset). Toggles map to 0 or 1."""

    def __init__(self, name, transforms, *, label=None):
        check_key(name)
        if not isinstance(transforms, Mapping) or not transforms:
            raise PipelineError("Supply named (input, scale, offset) transforms.")
        self.name = name
        self.label = label
        self.bindings = {}
        self.rules = {}
        for output, transform in transforms.items():
            check_key(output)
            if not isinstance(transform, (list, tuple)) or len(transform) != 3:
                raise PipelineError("Supply each affine transform as (input, scale, offset).")
            source, scale, offset = transform
            check_key(source)
            if not _number(scale) or not _number(offset):
                raise PipelineError("AffineValues scale and offset must be finite numbers within +-1e12.")
            self.bindings[output] = source
            self.rules[output] = [float(scale), float(offset)]

    def manifest(self):
        entry = {
            "kind": "affine_values",
            "name": self.name,
            "inputs": {key: {"value": source} for key, source in self.bindings.items()},
            "outputs": list(self.bindings),
            "rules": self.rules,
        }
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        result = {}
        for out_name, (scale, offset) in self.rules.items():
            val = _scalar_number(values[out_name], out_name)
            result[out_name] = _check_finite(val * scale + offset)
        return next(iter(result.values())) if len(result) == 1 else result


class MathTransform:
    """Apply elementwise scalar transforms: log, log1p, sqrt, abs, or clip."""

    def __init__(self, name, transforms, *, label=None):
        check_key(name)
        if not isinstance(transforms, Mapping) or not transforms:
            raise PipelineError("Supply named math transforms.")
        self.name = name
        self.label = label
        self.bindings = {}
        self.rules = {}
        for output, spec in transforms.items():
            check_key(output)
            if not isinstance(spec, (list, tuple)) or len(spec) < 2:
                raise PipelineError("Supply each transform as (input, op) or (input, 'clip', min, max).")
            source, op = spec[0], spec[1]
            check_key(source)
            if op not in MATH_OPS:
                raise PipelineError(f"Unsupported MathTransform op '{op}'.")
            if op == "clip":
                if len(spec) != 4 or not _number(spec[2]) or not _number(spec[3]) or spec[2] > spec[3]:
                    raise PipelineError("Clip transform needs (input, 'clip', min, max) with min <= max.")
                self.rules[output] = ["clip", float(spec[2]), float(spec[3])]
            else:
                if len(spec) != 2:
                    raise PipelineError(f"Transform '{op}' takes (input, '{op}').")
                self.rules[output] = [op]
            self.bindings[output] = source

    def manifest(self):
        entry = {
            "kind": "math_transform",
            "name": self.name,
            "inputs": {key: {"value": source} for key, source in self.bindings.items()},
            "outputs": list(self.bindings),
            "rules": self.rules,
        }
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        result = {}
        for out_name, rule in self.rules.items():
            val = _scalar_number(values[out_name], out_name)
            op = rule[0]
            if op == "log":
                if val <= 0:
                    raise ValueError(f"Input for log '{out_name}' must be positive.")
                out = math.log(val)
            elif op == "log1p":
                if val <= -1:
                    raise ValueError(f"Input for log1p '{out_name}' must be greater than -1.")
                out = math.log1p(val)
            elif op == "sqrt":
                if val < 0:
                    raise ValueError(f"Input for sqrt '{out_name}' must be nonnegative.")
                out = math.sqrt(val)
            elif op == "abs":
                out = abs(val)
            else:
                out = min(max(val, rule[1]), rule[2])
            result[out_name] = _check_finite(out)
        return next(iter(result.values())) if len(result) == 1 else result


class OneHotEncode:
    """Encode a categorical choice string into numeric 0.0 / 1.0 outputs."""

    def __init__(self, input, choices, outputs, *, name=None, label=None):
        check_key(input)
        step_name = name or f"onehot_{input}"
        check_key(step_name)
        if not isinstance(choices, (list, tuple)) or len(choices) < 2 or any(not isinstance(c, str) for c in choices):
            raise PipelineError("OneHotEncode needs at least two text choices.")
        if len(set(choices)) != len(choices):
            raise PipelineError("OneHotEncode choices must be unique.")
        if not isinstance(outputs, (list, tuple)) or not outputs:
            raise PipelineError("OneHotEncode needs output names.")
        for out in outputs:
            check_key(out)
        if len(set(outputs)) != len(outputs):
            raise PipelineError("OneHotEncode output names must be unique.")
        if len(outputs) not in (len(choices), len(choices) - 1):
            raise PipelineError("OneHotEncode outputs must match choices length or choices length - 1 (drop first).")
        self.input = input
        self.choices = tuple(choices)
        self.outputs = tuple(outputs)
        self.name = step_name
        self.label = label

    def manifest(self):
        entry = {
            "kind": "one_hot_encode",
            "name": self.name,
            "inputs": {"value": {"value": self.input}},
            "outputs": list(self.outputs),
            "choices": list(self.choices),
        }
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        raw = values["value"]
        if not isinstance(raw, str) or raw not in self.choices:
            raise ValueError(f"Choice value {raw!r} is outside declared options.")
        active_choices = self.choices if len(self.outputs) == len(self.choices) else self.choices[1:]
        result = {out: (1.0 if raw == choice else 0.0) for out, choice in zip(self.outputs, active_choices, strict=True)}
        return next(iter(result.values())) if len(result) == 1 else result


class Classify:
    """Convert raw logits/probabilities into a predicted class label and optional scores list."""

    def __init__(self, input, labels, *, output="prediction", scores_output=None, softmax=False, name="classify", label=None):
        check_key(input)
        check_key(output)
        check_key(name)
        if scores_output is not None:
            check_key(scores_output)
            if scores_output == output:
                raise PipelineError("Classify output and scores_output must differ.")
        if not isinstance(labels, (list, tuple)) or not 1 <= len(labels) <= MAX_CLASSES:
            raise PipelineError(f"Classify needs 1 to {MAX_CLASSES} class labels.")
        if any(not _text(item, 160) for item in labels) or len(set(labels)) != len(labels):
            raise PipelineError("Classify labels must be unique non-empty strings.")
        if type(softmax) is not bool:
            raise PipelineError("Classify softmax must be True or False.")
        self.input = input
        self.labels = tuple(labels)
        self.output = output
        self.scores_output = scores_output
        self.softmax = softmax
        self.name = name
        self.label = label

    def manifest(self):
        outputs = [self.output] if self.scores_output is None else [self.output, self.scores_output]
        entry = {
            "kind": "classify",
            "name": self.name,
            "inputs": {"value": {"value": self.input}},
            "outputs": outputs,
            "labels": list(self.labels),
            "softmax": self.softmax,
        }
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        arr = np.asarray(values["value"])
        if arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr[0]
        elif arr.ndim != 1:
            raise ValueError("Classify expects a 1D vector or [1, C] tensor.")
        if arr.shape[0] != len(self.labels):
            raise ValueError(f"Classify expected {len(self.labels)} scores, got {arr.shape[0]}.")
        raw = [float(x) for x in arr.tolist()]
        if not all(math.isfinite(x) for x in raw):
            raise ValueError("Model output contains non-finite scores.")
        if self.softmax:
            peak = max(raw)
            exps = [math.exp(x - peak) for x in raw]
            total = math.fsum(exps)
            scores = [e / total for e in exps]
        else:
            scores = raw
        best = max(range(len(scores)), key=scores.__getitem__)
        winner = self.labels[best]
        if self.scores_output is None:
            return winner
        return {self.output: winner, self.scores_output: scores}


class ExtractScalar:
    """Extract a single scalar value from a model output tensor."""

    def __init__(self, input, output="value", *, index=0, name="extract_scalar", label=None):
        check_key(input)
        check_key(output)
        check_key(name)
        if type(index) is not int or index < 0:
            raise PipelineError("ExtractScalar index must be a non-negative integer.")
        self.input = input
        self.output = output
        self.index = index
        self.name = name
        self.label = label

    def manifest(self):
        entry = {
            "kind": "extract_scalar",
            "name": self.name,
            "inputs": {"value": {"value": self.input}},
            "outputs": [self.output],
            "index": self.index,
        }
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        raw = values["value"]
        if isinstance(raw, np.ndarray):
            flat = raw.reshape(-1)
            if self.index >= flat.size:
                raise ValueError(f"ExtractScalar index {self.index} out of range for size {flat.size}.")
            item = flat[self.index].item()
        elif isinstance(raw, (list, tuple)):
            if self.index >= len(raw):
                raise ValueError(f"ExtractScalar index {self.index} out of range.")
            item = raw[self.index]
        else:
            if self.index != 0:
                raise ValueError(f"ExtractScalar index {self.index} out of range for scalar.")
            item = raw
        if isinstance(item, bytes):
            return item.decode("utf-8")
        if isinstance(item, (bool, np.bool_)):
            return int(item)
        if isinstance(item, (int, np.integer)):
            return int(item)
        if isinstance(item, (float, np.floating)):
            val = float(item)
            if not math.isfinite(val):
                raise ValueError("Extracted scalar is not finite.")
            return val
        if isinstance(item, str):
            return item
        raise ValueError(f"Unsupported scalar type {type(item).__name__}.")


def _check_fields(items, output=False):
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_FIELDS:
        raise ValueError(f"Declare 1 to {MAX_FIELDS} {'output' if output else 'input'} fields.")
    found = {}
    for field in items:
        if not isinstance(field, dict):
            raise ValueError("Each field declaration must be an object.")
        kind = field.get("view" if output else "type")
        rendering = {"name", "label", "unit", "description"}
        if output:
            allowed = rendering | {"view"}
        else:
            allowed = rendering | {"type", "required", "default", "minimum", "maximum", "choices", "formats", "orientation"}
        if (field.keys() - allowed or not _key(field.get("name")) or not _text(field.get("label"))
                or any(key in field and not _text(field[key], 160) for key in ("unit", "description"))
                or field["name"] in found):
            raise ValueError("Use unique field IDs and valid display labels, units, and descriptions.")
        if output:
            if kind not in ("label", "score", "scores", "text", "json"):
                raise ValueError("Unsupported output view.")
        else:
            if type(field.get("required")) is not bool or kind not in ("image", "integer", "number", "choice", "toggle", "text"):
                raise ValueError("Unsupported input control type.")
            if kind == "image":
                formats = field.get("formats", [])
                if (field.get("required") is not True or not isinstance(formats, list)
                        or not 1 <= len(formats) <= 2 or any(fmt not in ("jpeg", "png") for fmt in formats)
                        or field.get("orientation") not in ("preserve", "exif") or "default" in field):
                    raise ValueError("Image inputs require JPEG/PNG formats and preserve/exif orientation.")
            elif kind == "choice":
                choices = field.get("choices")
                if (not isinstance(choices, list) or not choices or any(not isinstance(c, str) for c in choices)
                        or len(set(choices)) != len(choices)):
                    raise ValueError("Choice inputs require unique string options.")
                if "default" in field and field["default"] not in choices:
                    raise ValueError("Choice default must be one of the declared options.")
            else:
                minimum, maximum = field.get("minimum", -MAX_NUMBER), field.get("maximum", MAX_NUMBER)
                if not (_number(minimum) and _number(maximum) and minimum <= maximum) or (
                    kind not in ("integer", "number") and ("minimum" in field or "maximum" in field)
                ):
                    raise ValueError("A numeric input has an invalid range.")
                if "default" in field:
                    _input_value(field, field["default"])
        found[field["name"]] = kind
    return found


def _validate_tensor_specs(specs, label):
    if not isinstance(specs, list) or not specs:
        raise ValueError(f"Model step needs non-empty {label}.")
    for spec in specs:
        if (not isinstance(spec, dict) or not isinstance(spec.get("name"), str) or not spec["name"]
                or spec.get("dtype") not in SUPPORTED_TENSOR_DTYPES
                or not isinstance(spec.get("shape"), list)):
            raise ValueError(f"Invalid tensor spec in model {label}.")
        for dim in spec["shape"]:
            if dim is not None and (type(dim) is not int or dim < 1):
                raise ValueError("Tensor shape dimensions must be positive integers or null for dynamic dims.")


def validate_native_manifest(manifest, *, inventory=None):
    """Validate a native-pipeline-v1 manifest before packaging or Android activation."""
    if manifest.get("execution") != NATIVE_EXECUTION or manifest.get("requirements") != []:
        raise ValueError("Native bundles use native-pipeline-v1 with no phone Python requirements.")
    project = manifest.get("project")
    if (not isinstance(project, dict) or not _text(project.get("name")) or not _text(project.get("version"), 40)
            or not re.fullmatch(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", project.get("id", "")) or len(project["id"]) > 80):
        raise ValueError("Use a valid project ID, name, and version.")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("Native bundles must include at least one model file.")
    file_paths = {entry["path"] for entry in files if isinstance(entry, dict) and isinstance(entry.get("path"), str)}
    if inventory is not None and file_paths != set(inventory):
        raise ValueError("Bundle file list differs from manifest inventory.")
    if any(path.startswith("source/") for path in file_paths):
        raise ValueError("Native bundles cannot contain Python source files.")

    inputs = _check_fields(manifest["inputs"])
    outputs = _check_fields(manifest["outputs"], output=True)
    known = set(inputs)
    step_names = set()
    steps = manifest["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
        raise ValueError(f"Use an ordered sequence of 1 to {MAX_STEPS} steps.")
    model_steps = [step for step in steps if step.get("kind") in ("litert", "onnx")]
    if len(model_steps) != 1:
        raise ValueError("Declare exactly one LiteRT or ONNX model step per native pipeline.")

    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("Each pipeline step must be an object.")
        kind, name, bindings, produced = (step.get(k) for k in ("kind", "name", "inputs", "outputs"))
        if (not _key(name) or name in step_names or not isinstance(bindings, dict)
                or not isinstance(produced, list) or not produced
                or any(not _key(k) or k in known for k in produced) or len(set(produced)) != len(produced)):
            raise ValueError("Each step needs a unique ID and new output names.")
        if not _text(step.get("display_name", name)):
            raise ValueError("Step display names must be short plain text.")
        for arg, ref in bindings.items():
            if not _key(arg) or not isinstance(ref, dict) or set(ref) != {"value"} or ref["value"] not in known:
                raise ValueError(f"Step '{name}' references an unknown input value.")
        step_names.add(name)

        if kind == "image_preprocess":
            size = step.get("size")
            if (list(bindings.keys()) != ["image"] or len(produced) != 1
                    or inputs.get(bindings["image"]["value"]) != "image"
                    or not isinstance(size, list) or len(size) != 2
                    or any(type(d) is not int or not 1 <= d <= MAX_IMAGE_DIM for d in size)
                    or size[0] * size[1] > MAX_IMAGE_PIXELS
                    or step.get("color") not in ("rgb", "grayscale")
                    or step.get("resize") not in ("bilinear", "nearest")
                    or step.get("layout") not in ("NHWC", "NCHW")
                    or step.get("dtype") not in ("float32", "uint8", "int8")
                    or not _number(step.get("scale")) or step["scale"] <= 0):
                raise ValueError("Invalid image_preprocess configuration.")
            if "mean" in step or "std" in step:
                ch = 3 if step["color"] == "rgb" else 1
                mean, std = step.get("mean"), step.get("std")
                if (not isinstance(mean, list) or not isinstance(std, list)
                        or len(mean) != ch or len(std) != ch
                        or any(not _number(v) for v in mean) or any(not _number(v) or v <= 0 for v in std)):
                    raise ValueError("Invalid image_preprocess mean/std normalization.")
        elif kind == "tabular_features":
            order = step.get("order")
            if (not isinstance(order, list) or not 1 <= len(order) <= MAX_FIELDS or len(produced) != 1
                    or set(order) != set(bindings.keys())
                    or step.get("dtype") not in ("float32", "int32", "int64")
                    or step.get("rank") not in (1, 2)):
                raise ValueError("Invalid tabular_features configuration.")
        elif kind == "affine_values":
            rules = step.get("rules")
            if (not isinstance(rules, dict) or rules.keys() != set(bindings.keys()) or rules.keys() != set(produced)
                    or any(not isinstance(p, list) or len(p) != 2 or not all(_number(n) for n in p) for p in rules.values())):
                raise ValueError("Invalid affine_values rules.")
        elif kind == "math_transform":
            rules = step.get("rules")
            if not isinstance(rules, dict) or rules.keys() != set(bindings.keys()) or rules.keys() != set(produced):
                raise ValueError("Invalid math_transform rules.")
            for rule in rules.values():
                if not isinstance(rule, list) or not rule or rule[0] not in MATH_OPS:
                    raise ValueError("Unsupported math_transform operation.")
                if rule[0] == "clip":
                    if len(rule) != 3 or not _number(rule[1]) or not _number(rule[2]) or rule[1] > rule[2]:
                        raise ValueError("Invalid clip bounds in math_transform.")
                elif len(rule) != 1:
                    raise ValueError("Invalid math_transform rule arguments.")
        elif kind == "one_hot_encode":
            choices = step.get("choices")
            if (list(bindings.keys()) != ["value"] or not isinstance(choices, list) or len(choices) < 2
                    or len(set(choices)) != len(choices) or len(produced) not in (len(choices), len(choices) - 1)):
                raise ValueError("Invalid one_hot_encode configuration.")
        elif kind == "classify":
            labels = step.get("labels")
            if (list(bindings.keys()) != ["value"] or not 1 <= len(produced) <= 2
                    or not isinstance(labels, list) or not 1 <= len(labels) <= MAX_CLASSES
                    or any(not _text(lbl, 160) for lbl in labels) or len(set(labels)) != len(labels)
                    or type(step.get("softmax")) is not bool):
                raise ValueError("Invalid classify configuration.")
        elif kind == "extract_scalar":
            if list(bindings.keys()) != ["value"] or len(produced) != 1 or type(step.get("index")) is not int or step["index"] < 0:
                raise ValueError("Invalid extract_scalar configuration.")
        elif kind in ("litert", "onnx"):
            model_path = step.get("model")
            if not isinstance(model_path, str) or model_path not in file_paths:
                raise ValueError(f"Model asset '{model_path}' is missing from the bundle.")
            if kind == "litert" and not model_path.lower().endswith(".tflite"):
                raise ValueError("LiteRT step must point to a .tflite model.")
            if kind == "onnx" and not model_path.lower().endswith(".onnx"):
                raise ValueError("ONNX step must point to an .onnx model.")
            _validate_tensor_specs(step.get("input_specs"), "input_specs")
            _validate_tensor_specs(step.get("output_specs"), "output_specs")
            if len(step["input_specs"]) != len(bindings) or len(step["output_specs"]) != len(produced):
                raise ValueError("Model bindings must match declared model input_specs and output_specs.")
        else:
            raise ValueError(f"Unsupported native operation '{kind}'.")
        known.update(produced)

    if not set(outputs) <= known:
        raise ValueError("Every declared output must be produced by the pipeline.")

    examples = manifest.get("examples", [])
    if not isinstance(examples, list) or len(examples) > MAX_EXAMPLES:
        raise ValueError(f"Use up to {MAX_EXAMPLES} reference examples.")
    seen_names = set()
    for example in examples:
        ename, einputs, expected, tolerance = (example[k] for k in ("name", "inputs", "expected", "tolerance"))
        if (not _text(ename) or ename in seen_names or not isinstance(einputs, dict)
                or einputs.keys() != inputs.keys() or not _number(tolerance) or tolerance < 0):
            raise ValueError("Each reference example needs a unique name, all inputs, and a finite nonnegative tolerance.")
        seen_names.add(ename)
        for fname, fkind in inputs.items():
            val = einputs[fname]
            if fkind == "image":
                if not isinstance(val, dict) or set(val) != {"asset"} or val["asset"] not in file_paths:
                    raise ValueError("Example image asset is missing from the bundle.")
            else:
                field_obj = next(item for item in manifest["inputs"] if item["name"] == fname)
                _input_value(field_obj, val)
        if expected is not None:
            if not isinstance(expected, dict) or expected.keys() != outputs.keys():
                raise ValueError("Example expected outputs must match declared outputs.")
            for out_name, view in outputs.items():
                val = expected[out_name]
                if view in ("label", "text") and not isinstance(val, str):
                    raise ValueError(f"Expected output '{out_name}' must be text.")
                elif view == "score" and not _number(val):
                    raise ValueError(f"Expected output '{out_name}' must be a finite number.")
                elif view == "scores" and (not isinstance(val, list) or not all(_number(x) for x in val)):
                    raise ValueError(f"Expected output '{out_name}' must be a list of finite numbers.")
