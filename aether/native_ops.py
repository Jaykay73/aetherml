"""Data-only preprocessing and postprocessing operations shared by desktop Python and Android Java."""

from collections.abc import Mapping
import math
from pathlib import Path
import re
import struct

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
MAX_VOCAB = 8192
MAX_SEQ_LENGTH = 512
MAX_AUDIO_BYTES = 32 * 1024 * 1024
MAX_AUDIO_SAMPLES = 480_000
MAX_DETECTIONS = 200
MAX_MASK_PIXELS = 262_144
MAX_MERGES = 16_384
MAX_KEYPOINTS = 256
SUPPORTED_TENSOR_DTYPES = ("float32", "int32", "int64", "uint8", "int8", "string")
IMAGE_COLORS = ("rgb", "bgr", "grayscale")
IMAGE_FITS = ("stretch", "center_crop", "letterbox")
MATH_OPS = ("log", "log1p", "exp", "expm1", "sqrt", "abs", "sigmoid", "tanh", "pow", "clip")
COMBINE_OPS = ("add", "sub", "mul", "div", "min", "max")
CLASSIFY_ACTIVATIONS = ("none", "softmax", "sigmoid")
BOX_FORMATS = ("xyxy", "cxcywh")
SCORE_MODES = ("auto", "score_class", "class_scores")
TOKENIZE_MODES = ("wordpiece", "whitespace", "bpe")
AUDIO_LAYOUTS = ("NTC", "NHWC")
MASK_LAYOUTS = ("NCHW", "NHWC")
MASK_ACTIVATIONS = ("argmax", "sigmoid")
KEYPOINT_FORMATS = ("yx_score", "xy_score", "heatmap_nchw", "heatmap_nhwc")
_ASCII_PUNCTUATION = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")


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
        if field["type"] in ("image", "audio"):
            result[name] = value
        else:
            result[name] = _input_value(field, value, from_form)
    return result


def _sigmoid(x):
    if x >= 0.0:
        z = math.exp(-x) if x < 709.0 else 0.0
        return 1.0 / (1.0 + z)
    z = math.exp(x) if x > -709.0 else 0.0
    return z / (1.0 + z)


def _resize_pixels(pixels, *, dst_h, dst_w, resize):
    src_h, src_w, _ = pixels.shape
    if resize == "nearest":
        sy = np.floor((np.arange(dst_h, dtype=np.float32) + np.float32(0.5)) * (np.float32(src_h) / np.float32(dst_h)))
        sx = np.floor((np.arange(dst_w, dtype=np.float32) + np.float32(0.5)) * (np.float32(src_w) / np.float32(dst_w)))
        iy = np.clip(sy.astype(np.int32), 0, src_h - 1)
        ix = np.clip(sx.astype(np.int32), 0, src_w - 1)
        return pixels[iy[:, None], ix[None, :], :]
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
    return top * (np.float32(1.0) - fy) + bot * fy


def preprocess_image_with_meta(
    rgb_uint8, *, size, color="rgb", resize="bilinear", layout="NHWC",
    scale=1.0, mean=None, std=None, dtype="float32", fit="stretch", pad_value=114.0,
):
    """Deterministically crop/letterbox, resize, normalize, and format an RGB uint8 [H, W, 3] image."""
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
    elif color == "bgr":
        pixels = pixels[:, :, ::-1]

    pad_x = 0
    pad_y = 0
    new_w = dst_w
    new_h = dst_h
    if fit == "center_crop":
        if src_w * dst_h > dst_w * src_h:
            crop_h = src_h
            crop_w = max(1, min(src_w, int(math.floor(src_h * (dst_w / float(dst_h)) + 0.5))))
            x_off = (src_w - crop_w) // 2
            y_off = 0
        else:
            crop_w = src_w
            crop_h = max(1, min(src_h, int(math.floor(src_w * (dst_h / float(dst_w)) + 0.5))))
            x_off = 0
            y_off = (src_h - crop_h) // 2
        pixels = pixels[y_off : y_off + crop_h, x_off : x_off + crop_w, :]
        out = _resize_pixels(pixels, dst_h=dst_h, dst_w=dst_w, resize=resize)
    elif fit == "letterbox":
        r = min(dst_w / float(src_w), dst_h / float(src_h))
        new_w = max(1, min(dst_w, int(math.floor(src_w * r + 0.5))))
        new_h = max(1, min(dst_h, int(math.floor(src_h * r + 0.5))))
        pad_x = (dst_w - new_w) // 2
        pad_y = (dst_h - new_h) // 2
        resized_inner = _resize_pixels(pixels, dst_h=new_h, dst_w=new_w, resize=resize)
        out = np.full((dst_h, dst_w, pixels.shape[2]), np.float32(pad_value), dtype=np.float32)
        out[pad_y : pad_y + new_h, pad_x : pad_x + new_w, :] = resized_inner
    else:
        out = _resize_pixels(pixels, dst_h=dst_h, dst_w=dst_w, resize=resize)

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
    meta = np.asarray([src_w, src_h, dst_w, dst_h, pad_x, pad_y, new_w, new_h], dtype=np.float32)
    return np.ascontiguousarray(out[np.newaxis, ...]), meta


def preprocess_image_array(rgb_uint8, *, size, color="rgb", resize="bilinear", layout="NHWC",
                           scale=1.0, mean=None, std=None, dtype="float32", fit="stretch", pad_value=114.0):
    """Deterministically resize, normalize, and format an RGB uint8 [H, W, 3] image array."""
    tensor, _ = preprocess_image_with_meta(
        rgb_uint8, size=size, color=color, resize=resize, layout=layout,
        scale=scale, mean=mean, std=std, dtype=dtype, fit=fit, pad_value=pad_value,
    )
    return tensor


class ImagePreprocess:
    """Decode, resize (stretch/center_crop/letterbox), normalize, and format an image input."""

    def __init__(
        self, input="image", output="pixels", *, size, color="rgb", resize="bilinear",
        layout="NHWC", scale=1.0, mean=None, std=None, dtype="float32",
        fit="stretch", pad_value=114.0, meta_output=None,
        name="image_preprocess", label=None,
    ):
        for key in (input, output, name):
            check_key(key)
        if meta_output is not None:
            check_key(meta_output)
            if meta_output == output:
                raise PipelineError("ImagePreprocess output and meta_output must differ.")
        if not isinstance(size, (tuple, list)) or len(size) != 2:
            raise PipelineError("ImagePreprocess needs size=(height, width).")
        height, width = size
        if (type(height) is not int or type(width) is not int
                or not 1 <= height <= MAX_IMAGE_DIM or not 1 <= width <= MAX_IMAGE_DIM
                or height * width > MAX_IMAGE_PIXELS):
            raise PipelineError(f"ImagePreprocess size dimensions must be between 1 and {MAX_IMAGE_DIM}.")
        if color not in IMAGE_COLORS:
            raise PipelineError("ImagePreprocess color must be 'rgb', 'bgr', or 'grayscale'.")
        if resize not in ("bilinear", "nearest"):
            raise PipelineError("ImagePreprocess resize must be 'bilinear' or 'nearest'.")
        if fit not in IMAGE_FITS:
            raise PipelineError("ImagePreprocess fit must be 'stretch', 'center_crop', or 'letterbox'.")
        if not finite_number(pad_value) or not 0.0 <= pad_value <= 255.0:
            raise PipelineError("ImagePreprocess pad_value must be between 0 and 255.")
        if layout not in ("NHWC", "NCHW"):
            raise PipelineError("ImagePreprocess layout must be 'NHWC' or 'NCHW'.")
        if dtype not in ("float32", "uint8", "int8"):
            raise PipelineError("ImagePreprocess dtype must be 'float32', 'uint8', or 'int8'.")
        if not finite_number(scale) or scale <= 0:
            raise PipelineError("ImagePreprocess scale must be a positive finite number.")
        channels = 1 if color == "grayscale" else 3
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
        self.fit = fit
        self.pad_value = float(pad_value)
        self.meta_output = meta_output
        self.name = name
        self.label = label

    def output_shape(self):
        h, w = self.size
        c = 1 if self.color == "grayscale" else 3
        return [1, h, w, c] if self.layout == "NHWC" else [1, c, h, w]

    def manifest(self):
        outputs = [self.output] if self.meta_output is None else [self.output, self.meta_output]
        entry = {
            "kind": "image_preprocess",
            "name": self.name,
            "inputs": {"image": {"value": self.input}},
            "outputs": outputs,
            "size": list(self.size),
            "color": self.color,
            "resize": self.resize,
            "layout": self.layout,
            "scale": self.scale,
            "dtype": self.dtype,
        }
        if self.fit != "stretch":
            entry["fit"] = self.fit
            if self.fit == "letterbox":
                entry["pad_value"] = self.pad_value
        if self.mean is not None:
            entry["mean"] = list(self.mean)
            entry["std"] = list(self.std)
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        image = values["image"]
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        tensor, meta = preprocess_image_with_meta(
            rgb, size=self.size, color=self.color, resize=self.resize, layout=self.layout,
            scale=self.scale, mean=self.mean, std=self.std, dtype=self.dtype,
            fit=self.fit, pad_value=self.pad_value,
        )
        if self.meta_output is None:
            return tensor
        return {self.output: tensor, self.meta_output: meta}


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
    """Apply elementwise scalar transforms: log, log1p, exp, expm1, sqrt, abs, sigmoid, tanh, pow, or clip."""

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
                raise PipelineError("Supply each transform as (input, op), (input, 'pow', exp), or (input, 'clip', min, max).")
            source, op = spec[0], spec[1]
            check_key(source)
            if op not in MATH_OPS:
                raise PipelineError(f"Unsupported MathTransform op '{op}'.")
            if op == "clip":
                if len(spec) != 4 or not _number(spec[2]) or not _number(spec[3]) or spec[2] > spec[3]:
                    raise PipelineError("Clip transform needs (input, 'clip', min, max) with min <= max.")
                self.rules[output] = ["clip", float(spec[2]), float(spec[3])]
            elif op == "pow":
                if len(spec) != 3 or not _number(spec[2]):
                    raise PipelineError("Pow transform needs (input, 'pow', exponent).")
                self.rules[output] = ["pow", float(spec[2])]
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
            elif op == "exp":
                if val > 709.0:
                    raise ValueError(f"Input for exp '{out_name}' overflows float64.")
                out = math.exp(val)
            elif op == "expm1":
                if val > 709.0:
                    raise ValueError(f"Input for expm1 '{out_name}' overflows float64.")
                out = math.expm1(val)
            elif op == "sqrt":
                if val < 0:
                    raise ValueError(f"Input for sqrt '{out_name}' must be nonnegative.")
                out = math.sqrt(val)
            elif op == "abs":
                out = abs(val)
            elif op == "sigmoid":
                out = _sigmoid(val)
            elif op == "tanh":
                out = math.tanh(val)
            elif op == "pow":
                exp = rule[1]
                if val < 0.0 and not float(exp).is_integer():
                    raise ValueError(f"Pow base '{out_name}' cannot be negative for fractional exponent.")
                if val == 0.0 and exp < 0.0:
                    raise ValueError(f"Pow base '{out_name}' cannot be zero for negative exponent.")
                try:
                    out = math.pow(val, exp)
                except (OverflowError, ValueError) as error:
                    raise ValueError(f"Pow operation '{out_name}' exceeded its finite range.") from error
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


class CombineValues:
    """Combine pairs of scalar inputs using add, sub, mul, div, min, or max."""

    def __init__(self, name, expressions, *, label=None):
        check_key(name)
        if not isinstance(expressions, Mapping) or not expressions:
            raise PipelineError("CombineValues needs named (left, op, right) expressions.")
        self.name = name
        self.label = label
        self.rules = {}
        self.input_refs = {}
        for output, spec in expressions.items():
            check_key(output)
            if not isinstance(spec, (list, tuple)) or len(spec) != 3:
                raise PipelineError("Supply each CombineValues expression as (left, op, right).")
            left, op, right = spec
            check_key(left)
            check_key(right)
            if op not in COMBINE_OPS:
                raise PipelineError(f"Unsupported CombineValues op '{op}'.")
            l_arg = f"{output}_l"
            r_arg = f"{output}_r"
            self.input_refs[l_arg] = left
            self.input_refs[r_arg] = right
            self.rules[output] = [l_arg, op, r_arg]

    def manifest(self):
        entry = {
            "kind": "combine_values",
            "name": self.name,
            "inputs": {arg: {"value": src} for arg, src in self.input_refs.items()},
            "outputs": list(self.rules),
            "rules": self.rules,
        }
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        result = {}
        for out_name, (l_arg, op, r_arg) in self.rules.items():
            a = _scalar_number(values[l_arg], l_arg)
            b = _scalar_number(values[r_arg], r_arg)
            if op == "add":
                out = a + b
            elif op == "sub":
                out = a - b
            elif op == "mul":
                out = a * b
            elif op == "div":
                if b == 0.0:
                    raise ValueError(f"Division by zero in CombineValues '{out_name}'.")
                out = a / b
            elif op == "min":
                out = min(a, b)
            else:
                out = max(a, b)
            result[out_name] = _check_finite(out)
        return next(iter(result.values())) if len(result) == 1 else result


class OrdinalEncode:
    """Encode a categorical string into a deterministic integer ID."""

    def __init__(self, input, categories, *, output=None, unknown_index=None, start=0, name=None, label=None):
        check_key(input)
        out_name = output or f"{input}_id"
        step_name = name or f"ordinal_{input}"
        check_key(out_name)
        check_key(step_name)
        if not isinstance(categories, (list, tuple)) or not categories or any(not isinstance(c, str) for c in categories):
            raise PipelineError("OrdinalEncode needs a non-empty list of string categories.")
        if len(set(categories)) != len(categories):
            raise PipelineError("OrdinalEncode categories must be unique.")
        if type(start) is not int or not MIN_INTEGER <= start <= MAX_INTEGER:
            raise PipelineError("OrdinalEncode start must be a 32-bit integer.")
        if unknown_index is not None and (type(unknown_index) is not int or not MIN_INTEGER <= unknown_index <= MAX_INTEGER):
            raise PipelineError("OrdinalEncode unknown_index must be None or a 32-bit integer.")
        self.input = input
        self.categories = tuple(categories)
        self.output = out_name
        self.unknown_index = unknown_index
        self.start = start
        self.name = step_name
        self.label = label

    def manifest(self):
        entry = {
            "kind": "ordinal_encode",
            "name": self.name,
            "inputs": {"value": {"value": self.input}},
            "outputs": [self.output],
            "categories": list(self.categories),
            "start": self.start,
        }
        if self.unknown_index is not None:
            entry["unknown_index"] = self.unknown_index
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        raw = values["value"]
        if not isinstance(raw, str):
            raise ValueError("OrdinalEncode input must be text.")
        try:
            idx = self.categories.index(raw)
        except ValueError:
            if self.unknown_index is not None:
                return int(self.unknown_index)
            raise ValueError(f"Category {raw!r} is outside declared options.")
        return int(self.start + idx)


class Quantize:
    """Affine-quantize a float tensor into int8 or uint8 using scale and zero_point."""

    def __init__(self, input, output="quantized", *, scale, zero_point=0, dtype="int8", name="quantize", label=None):
        check_key(input)
        check_key(output)
        check_key(name)
        if not finite_number(scale) or scale <= 0:
            raise PipelineError("Quantize scale must be a positive finite number.")
        if dtype not in ("int8", "uint8"):
            raise PipelineError("Quantize dtype must be 'int8' or 'uint8'.")
        min_q, max_q = (-128, 127) if dtype == "int8" else (0, 255)
        if type(zero_point) is not int or not min_q <= zero_point <= max_q:
            raise PipelineError(f"Quantize zero_point must be an integer between {min_q} and {max_q} for {dtype}.")
        self.input = input
        self.output = output
        self.scale = float(scale)
        self.zero_point = zero_point
        self.dtype = dtype
        self.name = name
        self.label = label

    def manifest(self):
        entry = {
            "kind": "quantize",
            "name": self.name,
            "inputs": {"value": {"value": self.input}},
            "outputs": [self.output],
            "scale": self.scale,
            "zero_point": self.zero_point,
            "dtype": self.dtype,
        }
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        arr = np.asarray(values["value"], dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Quantize input contains non-finite values.")
        min_q, max_q = (-128, 127) if self.dtype == "int8" else (0, 255)
        np_dtype = np.int8 if self.dtype == "int8" else np.uint8
        q = np.clip(np.floor(arr / self.scale + self.zero_point + 0.5), min_q, max_q).astype(np_dtype)
        return np.ascontiguousarray(q)


class Dequantize:
    """Affine-dequantize an integer or numeric tensor into float32 using scale and zero_point."""

    def __init__(self, input, output="dequantized", *, scale, zero_point=0, name="dequantize", label=None):
        check_key(input)
        check_key(output)
        check_key(name)
        if not finite_number(scale) or scale <= 0:
            raise PipelineError("Dequantize scale must be a positive finite number.")
        if type(zero_point) is not int or not -256 <= zero_point <= 256:
            raise PipelineError("Dequantize zero_point must be an integer between -256 and 256.")
        self.input = input
        self.output = output
        self.scale = float(scale)
        self.zero_point = zero_point
        self.name = name
        self.label = label

    def manifest(self):
        entry = {
            "kind": "dequantize",
            "name": self.name,
            "inputs": {"value": {"value": self.input}},
            "outputs": [self.output],
            "scale": self.scale,
            "zero_point": self.zero_point,
        }
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        arr = np.asarray(values["value"], dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Dequantize input contains non-finite values.")
        out = ((arr - float(self.zero_point)) * self.scale).astype(np.float32)
        return np.ascontiguousarray(out)


class Classify:
    """Convert raw logits/probabilities into predicted label(s) and optional score vector."""

    def __init__(
        self, input, labels, *, output="prediction", scores_output=None,
        softmax=False, activation=None, threshold=0.5, multi_label=False,
        top_k=None, name="classify", label=None,
    ):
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
        if activation is None:
            resolved_act = "softmax" if softmax else "none"
        else:
            if activation not in CLASSIFY_ACTIVATIONS:
                raise PipelineError("Classify activation must be 'none', 'softmax', or 'sigmoid'.")
            resolved_act = activation
        if not finite_number(threshold) or not 0.0 <= threshold <= 1.0:
            raise PipelineError("Classify threshold must be between 0 and 1.")
        if type(multi_label) is not bool:
            raise PipelineError("Classify multi_label must be True or False.")
        if top_k is not None and (type(top_k) is not int or not 1 <= top_k <= len(labels)):
            raise PipelineError("Classify top_k must be None or between 1 and len(labels).")
        self.input = input
        self.labels = tuple(labels)
        self.output = output
        self.scores_output = scores_output
        self.softmax = (resolved_act == "softmax")
        self.activation = resolved_act
        self.threshold = float(threshold)
        self.multi_label = multi_label
        self.top_k = top_k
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
        if self.activation != ("softmax" if self.softmax else "none"):
            entry["activation"] = self.activation
        if self.threshold != 0.5:
            entry["threshold"] = self.threshold
        if self.multi_label:
            entry["multi_label"] = True
        if self.top_k is not None:
            entry["top_k"] = self.top_k
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        arr = np.asarray(values["value"])
        if arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr[0]
        elif arr.ndim != 1:
            raise ValueError("Classify expects a 1D vector or [1, C] tensor.")
        raw = [float(x) for x in arr.tolist()]
        if not all(math.isfinite(x) for x in raw):
            raise ValueError("Model output contains non-finite scores.")
        binary_one_logit = (self.activation == "sigmoid" and len(self.labels) == 2 and len(raw) == 1)
        if not binary_one_logit and len(raw) != len(self.labels):
            raise ValueError(f"Classify expected {len(self.labels)} scores, got {len(raw)}.")
        if self.activation == "softmax":
            peak = max(raw)
            exps = [math.exp(x - peak) for x in raw]
            total = math.fsum(exps)
            scores = [e / total for e in exps]
        elif self.activation == "sigmoid":
            if binary_one_logit:
                p = _sigmoid(raw[0])
                scores = [1.0 - p, p]
            else:
                scores = [_sigmoid(x) for x in raw]
        else:
            scores = raw
        if binary_one_logit:
            winner = self.labels[1] if scores[1] >= self.threshold else self.labels[0]
        elif self.multi_label and self.activation == "sigmoid":
            active = sorted((i for i, s in enumerate(scores) if s >= self.threshold), key=lambda i: (-scores[i], i))
            winner = ", ".join(self.labels[i] for i in active) if active else "None"
        else:
            best = max(range(len(scores)), key=scores.__getitem__)
            winner = self.labels[best]
        if self.scores_output is None:
            return winner
        if self.top_k is not None:
            ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[: self.top_k]
            out_scores = [scores[i] for i in ranked]
        else:
            out_scores = scores
        return {self.output: winner, self.scores_output: out_scores}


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


def _box_iou(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def detect_boxes_from_tensor(
    raw, labels, *, box_format="xyxy", score_threshold=0.25, iou_threshold=0.45,
    max_detections=20, score_mode="auto", image_meta=None, normalized_input=False,
):
    """Filter object detection tensors by confidence, optionally un-letterbox, and run per-class NMS."""
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim != 2:
        raise ValueError("DetectBoxes expects a 2D [N, M] or 3D [1, N, M] detection tensor.")
    rows, cols = arr.shape
    num_classes = len(labels)
    if score_mode == "score_class":
        if cols != 6:
            raise ValueError("DetectBoxes score_class mode expects 6 columns [box(4), score, class_id].")
        mode = "score_class"
    elif score_mode == "class_scores":
        if cols != 4 + num_classes:
            raise ValueError(f"DetectBoxes class_scores mode expects {4 + num_classes} columns.")
        mode = "class_scores"
    else:
        if num_classes != 2 and cols == 4 + num_classes:
            mode = "class_scores"
        elif cols == 6:
            mode = "score_class"
        elif cols == 4 + num_classes:
            mode = "class_scores"
        else:
            raise ValueError(
                f"DetectBoxes expected 6 columns or {4 + num_classes} class-score columns, got {cols}."
            )

    meta_vals = None
    if image_meta is not None:
        m = np.asarray(image_meta, dtype=np.float64).reshape(-1)
        if m.size != 8 or not np.all(np.isfinite(m)) or m[6] <= 0 or m[7] <= 0:
            raise ValueError("DetectBoxes image_meta must be an 8-element tensor [src_w, src_h, dst_w, dst_h, pad_x, pad_y, new_w, new_h].")
        meta_vals = m.tolist()

    candidates = []
    cand_order = 0
    for r in range(rows):
        row = arr[r]
        if not np.all(np.isfinite(row)):
            raise ValueError("Detection tensor contains non-finite values.")
        b0, b1, b2, b3 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        if box_format == "cxcywh":
            x1, y1, x2, y2 = b0 - b2 * 0.5, b1 - b3 * 0.5, b0 + b2 * 0.5, b1 + b3 * 0.5
        else:
            x1, y1, x2, y2 = b0, b1, b2, b3
        if meta_vals is not None:
            _, _, dst_w, dst_h, pad_x, pad_y, new_w, new_h = meta_vals
            if normalized_input:
                x1, x2 = x1 * dst_w, x2 * dst_w
                y1, y2 = y1 * dst_h, y2 * dst_h
            x1 = min(max((x1 - pad_x) / new_w, 0.0), 1.0)
            y1 = min(max((y1 - pad_y) / new_h, 0.0), 1.0)
            x2 = min(max((x2 - pad_x) / new_w, 0.0), 1.0)
            y2 = min(max((y2 - pad_y) / new_h, 0.0), 1.0)
        box = [x1, y1, x2, y2]
        if mode == "score_class":
            score = float(row[4])
            if score < score_threshold:
                continue
            cid_raw = float(row[5])
            cid = round(cid_raw)
            if abs(cid_raw - cid) > 1e-3 or not 0 <= cid < num_classes:
                raise ValueError(f"DetectBoxes class index {cid_raw} out of range for {num_classes} labels.")
            candidates.append((score, cid, box, cand_order))
            cand_order += 1
        else:
            for cid in range(num_classes):
                score = float(row[4 + cid])
                if score >= score_threshold:
                    candidates.append((score, cid, box, cand_order))
                    cand_order += 1

    candidates.sort(key=lambda item: (-item[0], item[3]))
    kept_by_class = {}
    results = []
    for score, cid, box, _ in candidates:
        prior = kept_by_class.setdefault(cid, [])
        if any(_box_iou(box, prev) > iou_threshold for prev in prior):
            continue
        prior.append(box)
        results.append({
            "label": labels[cid],
            "score": float(score),
            "box": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
        })
        if len(results) >= max_detections:
            break
    return results


class DetectBoxes:
    """Decode object detection tensors and run deterministic per-class NMS."""

    def __init__(
        self, input="detections", labels=(), *, output="boxes", box_format="xyxy",
        score_threshold=0.25, iou_threshold=0.45, max_detections=20, score_mode="auto",
        image_meta=None, normalized_input=False,
        name="detect_boxes", label=None,
    ):
        check_key(input)
        check_key(output)
        check_key(name)
        if image_meta is not None:
            check_key(image_meta)
        if type(normalized_input) is not bool:
            raise PipelineError("DetectBoxes normalized_input must be True or False.")
        if not isinstance(labels, (list, tuple)) or not 1 <= len(labels) <= MAX_CLASSES:
            raise PipelineError(f"DetectBoxes needs 1 to {MAX_CLASSES} class labels.")
        if any(not _text(item, 160) for item in labels) or len(set(labels)) != len(labels):
            raise PipelineError("DetectBoxes labels must be unique non-empty strings.")
        if box_format not in BOX_FORMATS:
            raise PipelineError("DetectBoxes box_format must be 'xyxy' or 'cxcywh'.")
        if score_mode not in SCORE_MODES:
            raise PipelineError("DetectBoxes score_mode must be 'auto', 'score_class', or 'class_scores'.")
        if not finite_number(score_threshold) or not 0.0 <= score_threshold <= MAX_NUMBER:
            raise PipelineError("DetectBoxes score_threshold must be nonnegative and finite.")
        if not finite_number(iou_threshold) or not 0.0 < iou_threshold <= 1.0:
            raise PipelineError("DetectBoxes iou_threshold must be between 0 and 1.")
        if type(max_detections) is not int or not 1 <= max_detections <= MAX_DETECTIONS:
            raise PipelineError(f"DetectBoxes max_detections must be between 1 and {MAX_DETECTIONS}.")
        self.input = input
        self.labels = tuple(labels)
        self.output = output
        self.box_format = box_format
        self.score_threshold = float(score_threshold)
        self.iou_threshold = float(iou_threshold)
        self.max_detections = max_detections
        self.score_mode = score_mode
        self.image_meta = image_meta
        self.normalized_input = normalized_input
        self.name = name
        self.label = label

    def manifest(self):
        inputs = {"value": {"value": self.input}}
        if self.image_meta is not None:
            inputs["image_meta"] = {"value": self.image_meta}
        entry = {
            "kind": "detect_boxes",
            "name": self.name,
            "inputs": inputs,
            "outputs": [self.output],
            "labels": list(self.labels),
            "box_format": self.box_format,
            "score_threshold": self.score_threshold,
            "iou_threshold": self.iou_threshold,
            "max_detections": self.max_detections,
            "score_mode": self.score_mode,
        }
        if self.image_meta is not None and self.normalized_input:
            entry["normalized_input"] = True
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        return detect_boxes_from_tensor(
            values["value"], self.labels,
            box_format=self.box_format,
            score_threshold=self.score_threshold,
            iou_threshold=self.iou_threshold,
            max_detections=self.max_detections,
            score_mode=self.score_mode,
            image_meta=values.get("image_meta"),
            normalized_input=self.normalized_input,
        )


def segment_mask_from_tensor(raw, labels, *, layout="NCHW", activation="argmax", threshold=0.5):
    """Convert segmentation logits into a run-length-encoded mask dict with class coverage."""
    arr = np.asarray(raw, dtype=np.float64)
    num_classes = len(labels)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Segmentation tensor contains non-finite values.")
    if activation == "sigmoid":
        if num_classes != 2:
            raise ValueError("SegmentMask sigmoid activation requires exactly 2 labels [background, foreground].")
        if arr.ndim == 4 and arr.shape[0] == 1:
            if layout == "NCHW" and arr.shape[1] == 1:
                prob_map = arr[0, 0]
            elif layout == "NHWC" and arr.shape[3] == 1:
                prob_map = arr[0, :, :, 0]
            else:
                raise ValueError("SegmentMask sigmoid expects 1 channel.")
        elif arr.ndim == 3 and arr.shape[0] == 1:
            prob_map = arr[0]
        elif arr.ndim == 2:
            prob_map = arr
        else:
            raise ValueError("SegmentMask sigmoid expects [1,1,H,W], [1,H,W,1], [1,H,W], or [H,W].")
        height, width = prob_map.shape
        if height * width > MAX_MASK_PIXELS:
            raise ValueError(f"SegmentMask spatial size exceeds {MAX_MASK_PIXELS} pixels.")
        class_ids = np.vectorize(lambda x: 1 if _sigmoid(float(x)) >= threshold else 0, otypes=[np.int32])(prob_map).reshape(-1)
    else:
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        elif arr.ndim != 3:
            raise ValueError("SegmentMask argmax expects [1,C,H,W], [C,H,W], [1,H,W,C], or [H,W,C].")
        if layout == "NCHW":
            channels, height, width = arr.shape
            if channels != num_classes:
                raise ValueError(f"SegmentMask expected {num_classes} channels, got {channels}.")
            if height * width > MAX_MASK_PIXELS:
                raise ValueError(f"SegmentMask spatial size exceeds {MAX_MASK_PIXELS} pixels.")
            class_ids = np.argmax(arr, axis=0).astype(np.int32).reshape(-1)
        else:
            height, width, channels = arr.shape
            if channels != num_classes:
                raise ValueError(f"SegmentMask expected {num_classes} channels, got {channels}.")
            if height * width > MAX_MASK_PIXELS:
                raise ValueError(f"SegmentMask spatial size exceeds {MAX_MASK_PIXELS} pixels.")
            class_ids = np.argmax(arr, axis=2).astype(np.int32).reshape(-1)

    total = height * width
    counts = [0] * num_classes
    rle = []
    cur = int(class_ids[0])
    run = 1
    counts[cur] += 1
    for i in range(1, total):
        cid = int(class_ids[i])
        counts[cid] += 1
        if cid == cur:
            run += 1
        else:
            rle.extend((cur, run))
            cur = cid
            run = 1
    rle.extend((cur, run))
    coverage = {labels[c]: float(counts[c]) / float(total) for c in range(num_classes)}
    return {"width": int(width), "height": int(height), "labels": list(labels), "rle": rle, "coverage": coverage}


class SegmentMask:
    """Decode semantic segmentation logits into an RLE mask and per-class coverage map."""

    def __init__(
        self, input="logits", labels=(), *, output="mask", layout="NCHW",
        activation="argmax", threshold=0.5, name="segment_mask", label=None,
    ):
        check_key(input)
        check_key(output)
        check_key(name)
        if not isinstance(labels, (list, tuple)) or not 2 <= len(labels) <= MAX_CLASSES:
            raise PipelineError(f"SegmentMask needs 2 to {MAX_CLASSES} labels.")
        if any(not _text(item, 160) for item in labels) or len(set(labels)) != len(labels):
            raise PipelineError("SegmentMask labels must be unique non-empty strings.")
        if layout not in MASK_LAYOUTS:
            raise PipelineError("SegmentMask layout must be 'NCHW' or 'NHWC'.")
        if activation not in MASK_ACTIVATIONS:
            raise PipelineError("SegmentMask activation must be 'argmax' or 'sigmoid'.")
        if activation == "sigmoid" and len(labels) != 2:
            raise PipelineError("SegmentMask sigmoid activation requires exactly 2 labels.")
        if not finite_number(threshold) or not 0.0 <= threshold <= 1.0:
            raise PipelineError("SegmentMask threshold must be between 0 and 1.")
        self.input = input
        self.labels = tuple(labels)
        self.output = output
        self.layout = layout
        self.activation = activation
        self.threshold = float(threshold)
        self.name = name
        self.label = label

    def manifest(self):
        entry = {
            "kind": "segment_mask",
            "name": self.name,
            "inputs": {"value": {"value": self.input}},
            "outputs": [self.output],
            "labels": list(self.labels),
            "layout": self.layout,
            "activation": self.activation,
            "threshold": self.threshold,
        }
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        return segment_mask_from_tensor(
            values["value"], self.labels,
            layout=self.layout, activation=self.activation, threshold=self.threshold,
        )


def detect_keypoints_from_tensor(
    raw, labels, *, format="yx_score", score_threshold=0.2, skeleton=(),
):
    """Decode keypoint coordinates or heatmaps into normalized points + skeleton edges."""
    arr = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Keypoint tensor contains non-finite values.")
    num_k = len(labels)
    points = []
    if format in ("yx_score", "xy_score"):
        if arr.ndim == 4 and arr.shape[0] == 1 and arr.shape[1] == 1:
            arr = arr[0, 0]
        elif arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        elif arr.ndim != 2:
            raise ValueError("DetectKeypoints expects [1,1,K,3], [1,K,3], or [K,3] for coordinate formats.")
        if arr.shape != (num_k, 3):
            raise ValueError(f"DetectKeypoints expected shape ({num_k}, 3), got {arr.shape}.")
        for k in range(num_k):
            a, b, sc = float(arr[k, 0]), float(arr[k, 1]), float(arr[k, 2])
            if format == "yx_score":
                y, x = a, b
            else:
                x, y = a, b
            points.append({
                "label": labels[k],
                "x": x,
                "y": y,
                "score": sc,
                "visible": sc >= score_threshold,
            })
    elif format == "heatmap_nchw":
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        elif arr.ndim != 3:
            raise ValueError("DetectKeypoints heatmap_nchw expects [1,K,H,W] or [K,H,W].")
        if arr.shape[0] != num_k:
            raise ValueError(f"DetectKeypoints expected {num_k} heatmaps, got {arr.shape[0]}.")
        _, h, w = arr.shape
        for k in range(num_k):
            flat = arr[k].reshape(-1)
            best = int(np.argmax(flat))
            by, bx = divmod(best, w)
            sc = float(flat[best])
            points.append({
                "label": labels[k],
                "x": (bx + 0.5) / float(w),
                "y": (by + 0.5) / float(h),
                "score": sc,
                "visible": sc >= score_threshold,
            })
    else:
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        elif arr.ndim != 3:
            raise ValueError("DetectKeypoints heatmap_nhwc expects [1,H,W,K] or [H,W,K].")
        h, w, k_dim = arr.shape
        if k_dim != num_k:
            raise ValueError(f"DetectKeypoints expected {num_k} heatmaps, got {k_dim}.")
        for k in range(num_k):
            flat = arr[:, :, k].reshape(-1)
            best = int(np.argmax(flat))
            by, bx = divmod(best, w)
            sc = float(flat[best])
            points.append({
                "label": labels[k],
                "x": (bx + 0.5) / float(w),
                "y": (by + 0.5) / float(h),
                "score": sc,
                "visible": sc >= score_threshold,
            })
    return {"points": points, "skeleton": [[int(a), int(b)] for a, b in skeleton]}


class DetectKeypoints:
    """Decode pose/landmark coordinates or heatmaps into normalized keypoints and skeleton edges."""

    def __init__(
        self, input="keypoints", labels=(), *, output="keypoints", format="yx_score",
        score_threshold=0.2, skeleton=(), name="detect_keypoints", label=None,
    ):
        check_key(input)
        check_key(output)
        check_key(name)
        if not isinstance(labels, (list, tuple)) or not 1 <= len(labels) <= MAX_KEYPOINTS:
            raise PipelineError(f"DetectKeypoints needs 1 to {MAX_KEYPOINTS} keypoint labels.")
        if any(not _text(item, 80) for item in labels) or len(set(labels)) != len(labels):
            raise PipelineError("DetectKeypoints labels must be unique non-empty strings.")
        if format not in KEYPOINT_FORMATS:
            raise PipelineError(f"DetectKeypoints format must be one of {KEYPOINT_FORMATS}.")
        if not finite_number(score_threshold) or not 0.0 <= score_threshold <= 1.0:
            raise PipelineError("DetectKeypoints score_threshold must be between 0 and 1.")
        norm_skel = []
        for edge in skeleton:
            if (not isinstance(edge, (list, tuple)) or len(edge) != 2
                    or type(edge[0]) is not int or type(edge[1]) is not int
                    or not 0 <= edge[0] < len(labels) or not 0 <= edge[1] < len(labels)):
                raise PipelineError("DetectKeypoints skeleton edges must be valid pairs of label indices.")
            norm_skel.append([edge[0], edge[1]])
        self.input = input
        self.labels = tuple(labels)
        self.output = output
        self.format = format
        self.score_threshold = float(score_threshold)
        self.skeleton = norm_skel
        self.name = name
        self.label = label

    def manifest(self):
        entry = {
            "kind": "detect_keypoints",
            "name": self.name,
            "inputs": {"value": {"value": self.input}},
            "outputs": [self.output],
            "labels": list(self.labels),
            "format": self.format,
            "score_threshold": self.score_threshold,
            "skeleton": list(self.skeleton),
        }
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        return detect_keypoints_from_tensor(
            values["value"], self.labels,
            format=self.format, score_threshold=self.score_threshold, skeleton=self.skeleton,
        )


def _split_basic_tokens(text, mode):
    if mode == "whitespace":
        return text.split()
    tokens = []
    for chunk in text.split():
        buf = []
        for ch in chunk:
            if ch in _ASCII_PUNCTUATION:
                if buf:
                    tokens.append("".join(buf))
                    buf = []
                tokens.append(ch)
            else:
                buf.append(ch)
        if buf:
            tokens.append("".join(buf))
    return tokens


def _bpe_word_tokens(word, merge_ranks):
    symbols = list(word)
    if len(symbols) <= 1:
        return symbols
    while len(symbols) >= 2:
        best_rank = None
        best_pair = None
        for i in range(len(symbols) - 1):
            pair = f"{symbols[i]} {symbols[i + 1]}"
            rank = merge_ranks.get(pair)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_pair = (symbols[i], symbols[i + 1])
        if best_pair is None:
            break
        merged = []
        i = 0
        while i < len(symbols):
            if i + 1 < len(symbols) and symbols[i] == best_pair[0] and symbols[i + 1] == best_pair[1]:
                merged.append(best_pair[0] + best_pair[1])
                i += 2
            else:
                merged.append(symbols[i])
                i += 1
        symbols = merged
    return symbols


def tokenize_text_array(
    text, vocab, *, max_length=64, lowercase=True, mode="wordpiece",
    unk_token="[UNK]", pad_id=0, cls_id=None, sep_id=None, dtype="int64", merges=None,
):
    """Deterministically tokenize text into fixed-length [1, max_length] ID and mask arrays."""
    if not isinstance(text, str):
        raise ValueError("TextTokenize input must be text.")
    cleaned = text.lower() if lowercase else text
    unk_id = vocab[unk_token]
    ids = []
    if mode == "bpe":
        merge_ranks = {rule: idx for idx, rule in enumerate(merges or ())}
        for word in cleaned.split():
            for sym in _bpe_word_tokens(word, merge_ranks):
                ids.append(vocab.get(sym, unk_id))
    else:
        for basic in _split_basic_tokens(cleaned, mode):
            if mode == "whitespace":
                ids.append(vocab.get(basic, unk_id))
                continue
            if len(basic) > 100:
                ids.append(unk_id)
                continue
            start = 0
            sub_ids = []
            bad = False
            while start < len(basic):
                end = len(basic)
                found = None
                while start < end:
                    sub = basic[start:end] if start == 0 else "##" + basic[start:end]
                    if sub in vocab:
                        found = vocab[sub]
                        break
                    end -= 1
                if found is None:
                    bad = True
                    break
                sub_ids.append(found)
                start = end
            if bad:
                ids.append(unk_id)
            else:
                ids.extend(sub_ids)

    reserve = (1 if cls_id is not None else 0) + (1 if sep_id is not None else 0)
    limit = max(0, max_length - reserve)
    ids = ids[:limit]
    seq = []
    if cls_id is not None and len(seq) < max_length:
        seq.append(cls_id)
    seq.extend(ids[: max_length - len(seq) - (1 if sep_id is not None else 0)])
    if sep_id is not None and len(seq) < max_length:
        seq.append(sep_id)
    real_len = len(seq)
    while len(seq) < max_length:
        seq.append(pad_id)
    np_dtype = np.int64 if dtype == "int64" else np.int32
    id_arr = np.asarray(seq, dtype=np_dtype).reshape(1, max_length)
    mask_arr = np.asarray([1 if i < real_len else 0 for i in range(max_length)], dtype=np_dtype).reshape(1, max_length)
    return id_arr, mask_arr


def _normalize_vocab(vocab):
    if isinstance(vocab, Mapping):
        if not 1 <= len(vocab) <= MAX_VOCAB:
            raise PipelineError(f"TextTokenize vocab must have 1 to {MAX_VOCAB} tokens.")
        normalized = {}
        for tok, idx in vocab.items():
            if not isinstance(tok, str) or not tok or len(tok) > 128:
                raise PipelineError("TextTokenize vocab keys must be non-empty strings (<= 128 chars).")
            if type(idx) is not int or not 0 <= idx <= MAX_INTEGER:
                raise PipelineError("TextTokenize vocab IDs must be non-negative 32-bit integers.")
            normalized[tok] = idx
        return normalized
    if isinstance(vocab, (list, tuple)):
        if not 1 <= len(vocab) <= MAX_VOCAB:
            raise PipelineError(f"TextTokenize vocab must have 1 to {MAX_VOCAB} tokens.")
        normalized = {}
        for idx, tok in enumerate(vocab):
            if not isinstance(tok, str) or not tok or len(tok) > 128 or tok in normalized:
                raise PipelineError("TextTokenize vocab list must contain unique non-empty strings.")
            normalized[tok] = idx
        return normalized
    raise PipelineError("TextTokenize vocab must be a mapping or token list.")


class TextTokenize:
    """Tokenize a text input into fixed-shape integer token IDs and optional attention mask."""

    def __init__(
        self, input="text", vocab=None, *, output="input_ids", mask_output=None,
        max_length=64, lowercase=True, mode="wordpiece", unk_token="[UNK]",
        pad_id=0, cls_id=None, sep_id=None, dtype="int64", merges=None,
        name="text_tokenize", label=None,
    ):
        check_key(input)
        check_key(output)
        check_key(name)
        if mask_output is not None:
            check_key(mask_output)
            if mask_output == output:
                raise PipelineError("TextTokenize output and mask_output must differ.")
        norm_vocab = _normalize_vocab(vocab)
        if not isinstance(unk_token, str) or unk_token not in norm_vocab:
            raise PipelineError("TextTokenize unk_token must exist in vocab.")
        if type(max_length) is not int or not 1 <= max_length <= MAX_SEQ_LENGTH:
            raise PipelineError(f"TextTokenize max_length must be between 1 and {MAX_SEQ_LENGTH}.")
        if type(lowercase) is not bool:
            raise PipelineError("TextTokenize lowercase must be True or False.")
        if mode not in TOKENIZE_MODES:
            raise PipelineError("TextTokenize mode must be 'wordpiece', 'whitespace', or 'bpe'.")
        norm_merges = None
        if mode == "bpe":
            if not isinstance(merges, (list, tuple)) or not 1 <= len(merges) <= MAX_MERGES:
                raise PipelineError(f"TextTokenize BPE mode needs 1 to {MAX_MERGES} merge rules.")
            norm_merges = []
            for rule in merges:
                if isinstance(rule, (list, tuple)) and len(rule) == 2 and all(isinstance(p, str) and p and " " not in p for p in rule):
                    norm_merges.append(f"{rule[0]} {rule[1]}")
                elif isinstance(rule, str) and len(rule.split(" ")) == 2 and all(rule.split(" ")):
                    norm_merges.append(rule)
                else:
                    raise PipelineError("TextTokenize BPE merges must be 'a b' token pairs.")
        if dtype not in ("int64", "int32"):
            raise PipelineError("TextTokenize dtype must be 'int64' or 'int32'.")
        for label_id, val in (("pad_id", pad_id), ("cls_id", cls_id), ("sep_id", sep_id)):
            if label_id != "pad_id" and val is None:
                continue
            if type(val) is not int or not 0 <= val <= MAX_INTEGER:
                raise PipelineError(f"TextTokenize {label_id} must be a non-negative 32-bit integer.")
        self.input = input
        self.vocab = norm_vocab
        self.output = output
        self.mask_output = mask_output
        self.max_length = max_length
        self.lowercase = lowercase
        self.mode = mode
        self.unk_token = unk_token
        self.pad_id = pad_id
        self.cls_id = cls_id
        self.sep_id = sep_id
        self.dtype = dtype
        self.merges = norm_merges
        self.name = name
        self.label = label

    def output_shape(self):
        return [1, self.max_length]

    def manifest(self):
        outputs = [self.output] if self.mask_output is None else [self.output, self.mask_output]
        entry = {
            "kind": "text_tokenize",
            "name": self.name,
            "inputs": {"text": {"value": self.input}},
            "outputs": outputs,
            "vocab": dict(self.vocab),
            "max_length": self.max_length,
            "lowercase": self.lowercase,
            "mode": self.mode,
            "unk_token": self.unk_token,
            "pad_id": self.pad_id,
            "dtype": self.dtype,
        }
        if self.merges is not None:
            entry["merges"] = list(self.merges)
        if self.cls_id is not None:
            entry["cls_id"] = self.cls_id
        if self.sep_id is not None:
            entry["sep_id"] = self.sep_id
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        ids, mask = tokenize_text_array(
            values["text"], self.vocab,
            max_length=self.max_length, lowercase=self.lowercase, mode=self.mode,
            unk_token=self.unk_token, pad_id=self.pad_id, cls_id=self.cls_id,
            sep_id=self.sep_id, dtype=self.dtype, merges=self.merges,
        )
        if self.mask_output is None:
            return ids
        return {self.output: ids, self.mask_output: mask}


def token_classify_from_tensor(
    raw, text, labels, *, softmax=True, ignore_label="O", mode="wordpiece", lowercase=True, has_cls=False,
):
    """Align per-token logits to basic text tokens and return labeled token entities."""
    if not isinstance(text, str):
        raise ValueError("TokenClassify text input must be text.")
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim != 2:
        raise ValueError("TokenClassify expects a 2D [T, C] or 3D [1, T, C] logits tensor.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("TokenClassify logits contain non-finite values.")
    seq_len, num_classes = arr.shape
    if num_classes != len(labels):
        raise ValueError(f"TokenClassify expected {len(labels)} classes, got {num_classes}.")
    cleaned = text.lower() if lowercase else text
    tokens = _split_basic_tokens(cleaned, mode)
    offset = 1 if has_cls else 0
    results = []
    for idx, tok in enumerate(tokens):
        step_idx = idx + offset
        if step_idx >= seq_len:
            break
        row = arr[step_idx].tolist()
        if softmax:
            peak = max(row)
            exps = [math.exp(x - peak) for x in row]
            total = math.fsum(exps)
            scores = [e / total for e in exps]
        else:
            scores = row
        best = max(range(len(scores)), key=scores.__getitem__)
        lbl = labels[best]
        if ignore_label is not None and lbl == ignore_label:
            continue
        results.append({"token": tok, "label": lbl, "score": float(scores[best]), "index": idx})
    return results


class TokenClassify:
    """Decode per-token NER / PII classification logits aligned to input text tokens."""

    def __init__(
        self, input="logits", labels=(), *, text_input="text", output="entities",
        softmax=True, ignore_label="O", mode="wordpiece", lowercase=True, has_cls=False,
        name="token_classify", label=None,
    ):
        check_key(input)
        check_key(text_input)
        check_key(output)
        check_key(name)
        if not isinstance(labels, (list, tuple)) or not 1 <= len(labels) <= MAX_CLASSES:
            raise PipelineError(f"TokenClassify needs 1 to {MAX_CLASSES} labels.")
        if any(not _text(item, 80) for item in labels) or len(set(labels)) != len(labels):
            raise PipelineError("TokenClassify labels must be unique non-empty strings.")
        if mode not in ("wordpiece", "whitespace"):
            raise PipelineError("TokenClassify mode must be 'wordpiece' or 'whitespace'.")
        if type(softmax) is not bool or type(lowercase) is not bool or type(has_cls) is not bool:
            raise PipelineError("TokenClassify flags must be True or False.")
        if ignore_label is not None and not isinstance(ignore_label, str):
            raise PipelineError("TokenClassify ignore_label must be None or a string.")
        self.input = input
        self.text_input = text_input
        self.labels = tuple(labels)
        self.output = output
        self.softmax = softmax
        self.ignore_label = ignore_label
        self.mode = mode
        self.lowercase = lowercase
        self.has_cls = has_cls
        self.name = name
        self.label = label

    def manifest(self):
        entry = {
            "kind": "token_classify",
            "name": self.name,
            "inputs": {"value": {"value": self.input}, "text": {"value": self.text_input}},
            "outputs": [self.output],
            "labels": list(self.labels),
            "softmax": self.softmax,
            "mode": self.mode,
            "lowercase": self.lowercase,
            "has_cls": self.has_cls,
        }
        if self.ignore_label is not None:
            entry["ignore_label"] = self.ignore_label
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        return token_classify_from_tensor(
            values["value"], values["text"], self.labels,
            softmax=self.softmax, ignore_label=self.ignore_label,
            mode=self.mode, lowercase=self.lowercase, has_cls=self.has_cls,
        )


def decode_wav_pcm16(wav_bytes, target_sample_rate, max_samples):
    """Decode an uncompressed PCM16 WAV buffer into mono float32 samples padded/cropped to max_samples."""
    if len(wav_bytes) < 12 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        raise ValueError("Audio must be an uncompressed RIFF/WAVE file.")
    offset = 12
    fmt_info = None
    data_chunk = None
    while offset + 8 <= len(wav_bytes):
        chunk_id = wav_bytes[offset:offset + 4]
        chunk_size = struct.unpack_from("<I", wav_bytes, offset + 4)[0]
        body_start = offset + 8
        body_end = min(len(wav_bytes), body_start + chunk_size)
        if chunk_id == b"fmt " and chunk_size >= 16 and body_start + 16 <= body_end:
            audio_fmt, channels, src_rate, _, _, bits = struct.unpack_from("<HHIIHH", wav_bytes, body_start)
            fmt_info = (audio_fmt, channels, src_rate, bits)
        elif chunk_id == b"data":
            data_chunk = wav_bytes[body_start:body_end]
        offset = body_start + chunk_size + (chunk_size & 1)
    if fmt_info is None or data_chunk is None:
        raise ValueError("WAV file is missing fmt or data chunk.")
    audio_fmt, channels, src_rate, bits = fmt_info
    if audio_fmt != 1 or bits != 16 or channels < 1 or src_rate < 1:
        raise ValueError("Only 16-bit PCM WAV audio is supported.")
    frame_bytes = channels * 2
    n_frames = len(data_chunk) // frame_bytes
    if n_frames <= 0:
        raise ValueError("WAV file contains no audio samples.")
    pcm = np.frombuffer(data_chunk[: n_frames * frame_bytes], dtype="<i2").reshape(n_frames, channels)
    mono = pcm.astype(np.float64).mean(axis=1) / 32768.0
    if src_rate != target_sample_rate:
        ratio = src_rate / float(target_sample_rate)
        out_len = min(max_samples, max(1, int(round(n_frames * target_sample_rate / float(src_rate)))))
        resampled = np.zeros(max_samples, dtype=np.float32)
        for i in range(out_len):
            pos = i * ratio
            i0 = min(int(math.floor(pos)), n_frames - 1)
            i1 = min(i0 + 1, n_frames - 1)
            frac = pos - i0
            resampled[i] = np.float32(mono[i0] * (1.0 - frac) + mono[i1] * frac)
        return resampled
    out = np.zeros(max_samples, dtype=np.float32)
    take = min(n_frames, max_samples)
    out[:take] = mono[:take].astype(np.float32)
    return out


def _mel_filterbank(sample_rate, frame_length, n_mels):
    n_bins = frame_length // 2 + 1
    mel_min = 0.0
    mel_max = 2595.0 * math.log10(1.0 + (sample_rate * 0.5) / 700.0)
    mel_points = [mel_min + (mel_max - mel_min) * i / (n_mels + 1) for i in range(n_mels + 2)]
    hz_points = [700.0 * (10.0 ** (m / 2595.0) - 1.0) for m in mel_points]
    bin_freqs = [k * (sample_rate / float(frame_length)) for k in range(n_bins)]
    fb = np.zeros((n_bins, n_mels), dtype=np.float64)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        for k, f in enumerate(bin_freqs):
            if f_left < f <= f_center and f_center > f_left:
                fb[k, m] = (f - f_left) / (f_center - f_left)
            elif f_center < f < f_right and f_right > f_center:
                fb[k, m] = (f_right - f) / (f_right - f_center)
    return fb


def _dct2_matrix(n_mels, n_mfcc):
    mat = np.zeros((n_mels, n_mfcc), dtype=np.float64)
    scale0 = math.sqrt(1.0 / n_mels)
    scalek = math.sqrt(2.0 / n_mels)
    for k in range(n_mfcc):
        scale = scale0 if k == 0 else scalek
        for m in range(n_mels):
            mat[m, k] = scale * math.cos(math.pi * (m + 0.5) * k / n_mels)
    return mat


def preprocess_audio_bytes(
    wav_bytes, *, sample_rate=16000, max_samples=16000, frame_length=256, frame_step=128,
    n_mels=32, log_offset=1e-6, layout="NTC", n_mfcc=None,
):
    """Compute a deterministic STFT magnitude, log-mel spectrogram, or MFCC tensor from PCM16 WAV bytes."""
    samples = decode_wav_pcm16(wav_bytes, sample_rate, max_samples)
    num_frames = 1 + (max_samples - frame_length) // frame_step
    window = np.asarray(
        [0.5 * (1.0 - math.cos(2.0 * math.pi * n / frame_length)) for n in range(frame_length)],
        dtype=np.float64,
    )
    frames = np.stack(
        [samples[i * frame_step : i * frame_step + frame_length].astype(np.float64) * window for i in range(num_frames)],
        axis=0,
    )
    mag = np.abs(np.fft.rfft(frames, axis=1))
    if n_mels is not None:
        spec = mag @ _mel_filterbank(sample_rate, frame_length, n_mels)
    else:
        spec = mag
    if log_offset is not None:
        spec = np.log(spec + log_offset)
    if n_mfcc is not None:
        spec = spec @ _dct2_matrix(n_mels, n_mfcc)
    arr = spec.astype(np.float32)[np.newaxis, ...]
    if layout == "NHWC":
        arr = arr[..., np.newaxis]
    return np.ascontiguousarray(arr)


class AudioPreprocess:
    """Decode PCM16 WAV audio into a deterministic spectrogram, log-mel, or MFCC tensor."""

    def __init__(
        self, input="audio", output="spectrogram", *, sample_rate=16000, max_samples=16000,
        frame_length=256, frame_step=128, n_mels=32, log_offset=1e-6, layout="NTC",
        n_mfcc=None, name="audio_preprocess", label=None,
    ):
        check_key(input)
        check_key(output)
        check_key(name)
        if type(sample_rate) is not int or not 4000 <= sample_rate <= 48000:
            raise PipelineError("AudioPreprocess sample_rate must be an integer between 4000 and 48000.")
        if (type(frame_length) is not int or not 16 <= frame_length <= 2048
                or (frame_length & (frame_length - 1)) != 0):
            raise PipelineError("AudioPreprocess frame_length must be a power of 2 between 16 and 2048.")
        if type(frame_step) is not int or frame_step < 1:
            raise PipelineError("AudioPreprocess frame_step must be a positive integer.")
        if type(max_samples) is not int or not frame_length <= max_samples <= MAX_AUDIO_SAMPLES:
            raise PipelineError(
                f"AudioPreprocess max_samples must be between frame_length ({frame_length}) and {MAX_AUDIO_SAMPLES}."
            )
        if n_mels is not None and (type(n_mels) is not int or not 8 <= n_mels <= 128):
            raise PipelineError("AudioPreprocess n_mels must be None or between 8 and 128.")
        if log_offset is not None and (not finite_number(log_offset) or log_offset <= 0):
            raise PipelineError("AudioPreprocess log_offset must be None or positive finite.")
        if n_mfcc is not None:
            if n_mels is None or log_offset is None:
                raise PipelineError("AudioPreprocess n_mfcc requires both n_mels and log_offset.")
            if type(n_mfcc) is not int or not 1 <= n_mfcc <= n_mels:
                raise PipelineError(f"AudioPreprocess n_mfcc must be between 1 and n_mels ({n_mels}).")
        if layout not in AUDIO_LAYOUTS:
            raise PipelineError("AudioPreprocess layout must be 'NTC' or 'NHWC'.")
        self.input = input
        self.output = output
        self.sample_rate = sample_rate
        self.max_samples = max_samples
        self.frame_length = frame_length
        self.frame_step = frame_step
        self.n_mels = n_mels
        self.log_offset = float(log_offset) if log_offset is not None else None
        self.n_mfcc = n_mfcc
        self.layout = layout
        self.name = name
        self.label = label

    def output_shape(self):
        frames = 1 + (self.max_samples - self.frame_length) // self.frame_step
        if self.n_mfcc is not None:
            bins = self.n_mfcc
        elif self.n_mels is not None:
            bins = self.n_mels
        else:
            bins = self.frame_length // 2 + 1
        return [1, frames, bins, 1] if self.layout == "NHWC" else [1, frames, bins]

    def manifest(self):
        entry = {
            "kind": "audio_preprocess",
            "name": self.name,
            "inputs": {"audio": {"value": self.input}},
            "outputs": [self.output],
            "sample_rate": self.sample_rate,
            "max_samples": self.max_samples,
            "frame_length": self.frame_length,
            "frame_step": self.frame_step,
            "layout": self.layout,
        }
        if self.n_mels is not None:
            entry["n_mels"] = self.n_mels
        if self.log_offset is not None:
            entry["log_offset"] = self.log_offset
        if self.n_mfcc is not None:
            entry["n_mfcc"] = self.n_mfcc
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        raw = Path(values["audio"]).read_bytes()
        if len(raw) > MAX_AUDIO_BYTES:
            raise ValueError("Choose a WAV file of 32 MiB or less.")
        return preprocess_audio_bytes(
            raw, sample_rate=self.sample_rate, max_samples=self.max_samples,
            frame_length=self.frame_length, frame_step=self.frame_step,
            n_mels=self.n_mels, log_offset=self.log_offset, layout=self.layout,
            n_mfcc=self.n_mfcc,
        )


def ctc_decode_from_tensor(raw, vocab, *, blank_id=0, time_major=False, join_token=""):
    """Run greedy CTC decoding: argmax per timestep, collapse repeats, drop blanks, join vocab tokens."""
    arr = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("CTCDecode logits contain non-finite values.")
    if arr.ndim == 3:
        if time_major:
            if arr.shape[1] != 1:
                raise ValueError("CTCDecode time_major expects [T, 1, C].")
            arr = arr[:, 0, :]
        else:
            if arr.shape[0] != 1:
                raise ValueError("CTCDecode expects [1, T, C].")
            arr = arr[0]
    elif arr.ndim != 2:
        raise ValueError("CTCDecode expects a 2D [T, C] or 3D [1, T, C] / [T, 1, C] tensor.")
    if arr.shape[1] != len(vocab):
        raise ValueError(f"CTCDecode expected {len(vocab)} vocab classes, got {arr.shape[1]}.")
    prev = None
    tokens = []
    for t in range(arr.shape[0]):
        idx = int(np.argmax(arr[t]))
        if idx != prev and idx != blank_id:
            tokens.append(vocab[idx])
        prev = idx
    return join_token.join(tokens)


class CTCDecode:
    """Greedy CTC decoder for offline speech-to-text / sequence recognition logits."""

    def __init__(
        self, input="logits", vocab=(), *, output="transcript", blank_id=0,
        time_major=False, join_token="", name="ctc_decode", label=None,
    ):
        check_key(input)
        check_key(output)
        check_key(name)
        if not isinstance(vocab, (list, tuple)) or not 2 <= len(vocab) <= MAX_VOCAB:
            raise PipelineError(f"CTCDecode needs 2 to {MAX_VOCAB} vocabulary symbols.")
        if any(not isinstance(tok, str) for tok in vocab):
            raise PipelineError("CTCDecode vocab entries must be strings.")
        if type(blank_id) is not int or not 0 <= blank_id < len(vocab):
            raise PipelineError("CTCDecode blank_id must be a valid vocab index.")
        if type(time_major) is not bool:
            raise PipelineError("CTCDecode time_major must be True or False.")
        if not isinstance(join_token, str):
            raise PipelineError("CTCDecode join_token must be a string.")
        self.input = input
        self.vocab = tuple(vocab)
        self.output = output
        self.blank_id = blank_id
        self.time_major = time_major
        self.join_token = join_token
        self.name = name
        self.label = label

    def manifest(self):
        entry = {
            "kind": "ctc_decode",
            "name": self.name,
            "inputs": {"value": {"value": self.input}},
            "outputs": [self.output],
            "vocab": list(self.vocab),
            "blank_id": self.blank_id,
            "time_major": self.time_major,
            "join_token": self.join_token,
        }
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, values):
        return ctc_decode_from_tensor(
            values["value"], self.vocab,
            blank_id=self.blank_id, time_major=self.time_major, join_token=self.join_token,
        )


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
            if kind not in ("label", "score", "scores", "boxes", "mask", "keypoints", "tokens", "text", "json"):
                raise ValueError("Unsupported output view.")
        else:
            if type(field.get("required")) is not bool or kind not in ("image", "audio", "integer", "number", "choice", "toggle", "text"):
                raise ValueError("Unsupported input control type.")
            if field.get("required") is False and "default" not in field:
                raise ValueError(
                    f"Optional input '{field['name']}' must declare a default value for native Android pipelines."
                )
            if kind == "image":
                formats = field.get("formats", [])
                if (field.get("required") is not True or not isinstance(formats, list)
                        or not 1 <= len(formats) <= 2 or any(fmt not in ("jpeg", "png") for fmt in formats)
                        or field.get("orientation") not in ("preserve", "exif") or "default" in field):
                    raise ValueError("Image inputs require JPEG/PNG formats and preserve/exif orientation.")
            elif kind == "audio":
                formats = field.get("formats", [])
                if (field.get("required") is not True or not isinstance(formats, list)
                        or formats != ["wav"] or "default" in field):
                    raise ValueError("Audio inputs require WAV format.")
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
    if not model_steps:
        raise ValueError("Declare at least one LiteRT or ONNX model step per native pipeline.")
    if len({step.get("kind") for step in model_steps}) != 1:
        raise ValueError("Use either LiteRT (.tflite) or ONNX (.onnx) model steps per pipeline, not both.")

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
            fit = step.get("fit", "stretch")
            if (list(bindings.keys()) != ["image"] or not 1 <= len(produced) <= 2
                    or inputs.get(bindings["image"]["value"]) != "image"
                    or not isinstance(size, list) or len(size) != 2
                    or any(type(d) is not int or not 1 <= d <= MAX_IMAGE_DIM for d in size)
                    or size[0] * size[1] > MAX_IMAGE_PIXELS
                    or step.get("color") not in IMAGE_COLORS
                    or step.get("resize") not in ("bilinear", "nearest")
                    or fit not in IMAGE_FITS
                    or step.get("layout") not in ("NHWC", "NCHW")
                    or step.get("dtype") not in ("float32", "uint8", "int8")
                    or not _number(step.get("scale")) or step["scale"] <= 0):
                raise ValueError("Invalid image_preprocess configuration.")
            if "pad_value" in step and (not _number(step["pad_value"]) or not 0.0 <= step["pad_value"] <= 255.0):
                raise ValueError("Invalid image_preprocess pad_value.")
            if "mean" in step or "std" in step:
                ch = 1 if step["color"] == "grayscale" else 3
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
                elif rule[0] == "pow":
                    if len(rule) != 2 or not _number(rule[1]):
                        raise ValueError("Invalid pow exponent in math_transform.")
                elif len(rule) != 1:
                    raise ValueError("Invalid math_transform rule arguments.")
        elif kind == "combine_values":
            rules = step.get("rules")
            if not isinstance(rules, dict) or not rules or rules.keys() != set(produced):
                raise ValueError("Invalid combine_values rules.")
            used_args = set()
            for rule in rules.values():
                if (not isinstance(rule, list) or len(rule) != 3
                        or rule[0] not in bindings or rule[2] not in bindings
                        or rule[1] not in COMBINE_OPS):
                    raise ValueError("Invalid combine_values expression.")
                used_args.add(rule[0])
                used_args.add(rule[2])
            if used_args != set(bindings.keys()):
                raise ValueError("Invalid combine_values bindings.")
        elif kind == "ordinal_encode":
            cats = step.get("categories")
            start = step.get("start", 0)
            if (list(bindings.keys()) != ["value"] or len(produced) != 1
                    or not isinstance(cats, list) or not cats or any(not isinstance(c, str) for c in cats)
                    or len(set(cats)) != len(cats)
                    or type(start) is not int or not MIN_INTEGER <= start <= MAX_INTEGER
                    or ("unknown_index" in step and (type(step["unknown_index"]) is not int or not MIN_INTEGER <= step["unknown_index"] <= MAX_INTEGER))):
                raise ValueError("Invalid ordinal_encode configuration.")
        elif kind == "quantize":
            dt = step.get("dtype")
            min_q, max_q = (-128, 127) if dt == "int8" else (0, 255)
            zp = step.get("zero_point")
            if (list(bindings.keys()) != ["value"] or len(produced) != 1
                    or dt not in ("int8", "uint8")
                    or not _number(step.get("scale")) or step["scale"] <= 0
                    or type(zp) is not int or not min_q <= zp <= max_q):
                raise ValueError("Invalid quantize configuration.")
        elif kind == "dequantize":
            zp = step.get("zero_point")
            if (list(bindings.keys()) != ["value"] or len(produced) != 1
                    or not _number(step.get("scale")) or step["scale"] <= 0
                    or type(zp) is not int or not -256 <= zp <= 256):
                raise ValueError("Invalid dequantize configuration.")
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
                    or type(step.get("softmax")) is not bool
                    or ("activation" in step and step["activation"] not in CLASSIFY_ACTIVATIONS)
                    or ("threshold" in step and (not _number(step["threshold"]) or not 0.0 <= step["threshold"] <= 1.0))
                    or ("multi_label" in step and type(step["multi_label"]) is not bool)
                    or ("top_k" in step and (type(step["top_k"]) is not int or not 1 <= step["top_k"] <= len(labels)))):
                raise ValueError("Invalid classify configuration.")
        elif kind == "extract_scalar":
            if list(bindings.keys()) != ["value"] or len(produced) != 1 or type(step.get("index")) is not int or step["index"] < 0:
                raise ValueError("Invalid extract_scalar configuration.")
        elif kind == "detect_boxes":
            labels = step.get("labels")
            if (set(bindings.keys()) not in ({"value"}, {"value", "image_meta"}) or len(produced) != 1
                    or not isinstance(labels, list) or not 1 <= len(labels) <= MAX_CLASSES
                    or any(not _text(lbl, 160) for lbl in labels) or len(set(labels)) != len(labels)
                    or step.get("box_format") not in BOX_FORMATS
                    or step.get("score_mode") not in SCORE_MODES
                    or not _number(step.get("score_threshold")) or step["score_threshold"] < 0
                    or not _number(step.get("iou_threshold")) or not 0.0 < step["iou_threshold"] <= 1.0
                    or type(step.get("max_detections")) is not int
                    or not 1 <= step["max_detections"] <= MAX_DETECTIONS
                    or ("normalized_input" in step and type(step["normalized_input"]) is not bool)):
                raise ValueError("Invalid detect_boxes configuration.")
        elif kind == "segment_mask":
            labels = step.get("labels")
            act = step.get("activation")
            if (list(bindings.keys()) != ["value"] or len(produced) != 1
                    or not isinstance(labels, list) or not 2 <= len(labels) <= MAX_CLASSES
                    or any(not _text(lbl, 160) for lbl in labels) or len(set(labels)) != len(labels)
                    or step.get("layout") not in MASK_LAYOUTS
                    or act not in MASK_ACTIVATIONS
                    or (act == "sigmoid" and len(labels) != 2)
                    or not _number(step.get("threshold")) or not 0.0 <= step["threshold"] <= 1.0):
                raise ValueError("Invalid segment_mask configuration.")
        elif kind == "detect_keypoints":
            labels = step.get("labels")
            skel = step.get("skeleton", [])
            if (list(bindings.keys()) != ["value"] or len(produced) != 1
                    or not isinstance(labels, list) or not 1 <= len(labels) <= MAX_KEYPOINTS
                    or any(not _text(lbl, 80) for lbl in labels) or len(set(labels)) != len(labels)
                    or step.get("format") not in KEYPOINT_FORMATS
                    or not _number(step.get("score_threshold")) or not 0.0 <= step["score_threshold"] <= 1.0
                    or not isinstance(skel, list)
                    or any(not isinstance(e, list) or len(e) != 2 or type(e[0]) is not int or type(e[1]) is not int
                           or not 0 <= e[0] < len(labels) or not 0 <= e[1] < len(labels) for e in skel)):
                raise ValueError("Invalid detect_keypoints configuration.")
        elif kind == "text_tokenize":
            vocab = step.get("vocab")
            unk = step.get("unk_token")
            mode = step.get("mode")
            if (list(bindings.keys()) != ["text"] or inputs.get(bindings["text"]["value"]) != "text"
                    or not 1 <= len(produced) <= 2
                    or not isinstance(vocab, dict) or not 1 <= len(vocab) <= MAX_VOCAB
                    or any(not isinstance(k, str) or not k or len(k) > 128 or type(v) is not int or not 0 <= v <= MAX_INTEGER
                           for k, v in vocab.items())
                    or not isinstance(unk, str) or unk not in vocab
                    or type(step.get("max_length")) is not int or not 1 <= step["max_length"] <= MAX_SEQ_LENGTH
                    or type(step.get("lowercase")) is not bool
                    or mode not in TOKENIZE_MODES
                    or step.get("dtype") not in ("int64", "int32")
                    or type(step.get("pad_id")) is not int or not 0 <= step["pad_id"] <= MAX_INTEGER
                    or ("cls_id" in step and (type(step["cls_id"]) is not int or not 0 <= step["cls_id"] <= MAX_INTEGER))
                    or ("sep_id" in step and (type(step["sep_id"]) is not int or not 0 <= step["sep_id"] <= MAX_INTEGER))):
                raise ValueError("Invalid text_tokenize configuration.")
            if mode == "bpe":
                merges = step.get("merges")
                if (not isinstance(merges, list) or not 1 <= len(merges) <= MAX_MERGES
                        or any(not isinstance(r, str) or len(r.split(" ")) != 2 or not all(r.split(" ")) for r in merges)):
                    raise ValueError("Invalid text_tokenize BPE merges.")
        elif kind == "token_classify":
            labels = step.get("labels")
            if (set(bindings.keys()) != {"value", "text"} or len(produced) != 1
                    or inputs.get(bindings["text"]["value"]) != "text"
                    or not isinstance(labels, list) or not 1 <= len(labels) <= MAX_CLASSES
                    or any(not _text(lbl, 80) for lbl in labels) or len(set(labels)) != len(labels)
                    or type(step.get("softmax")) is not bool
                    or step.get("mode") not in ("wordpiece", "whitespace")
                    or type(step.get("lowercase")) is not bool
                    or type(step.get("has_cls")) is not bool
                    or ("ignore_label" in step and not isinstance(step["ignore_label"], str))):
                raise ValueError("Invalid token_classify configuration.")
        elif kind == "audio_preprocess":
            fl = step.get("frame_length")
            fs = step.get("frame_step")
            sr = step.get("sample_rate")
            ms = step.get("max_samples")
            nm = step.get("n_mels")
            lo = step.get("log_offset")
            nmfcc = step.get("n_mfcc")
            if (list(bindings.keys()) != ["audio"] or len(produced) != 1
                    or inputs.get(bindings["audio"]["value"]) != "audio"
                    or type(sr) is not int or not 4000 <= sr <= 48000
                    or type(fl) is not int or not 16 <= fl <= 2048 or (fl & (fl - 1)) != 0
                    or type(fs) is not int or fs < 1
                    or type(ms) is not int or not fl <= ms <= MAX_AUDIO_SAMPLES
                    or (nm is not None and (type(nm) is not int or not 8 <= nm <= 128))
                    or (lo is not None and (not _number(lo) or lo <= 0))
                    or (nmfcc is not None and (nm is None or lo is None or type(nmfcc) is not int or not 1 <= nmfcc <= nm))
                    or step.get("layout") not in AUDIO_LAYOUTS):
                raise ValueError("Invalid audio_preprocess configuration.")
        elif kind == "ctc_decode":
            vocab = step.get("vocab")
            blank = step.get("blank_id")
            if (list(bindings.keys()) != ["value"] or len(produced) != 1
                    or not isinstance(vocab, list) or not 2 <= len(vocab) <= MAX_VOCAB
                    or any(not isinstance(t, str) for t in vocab)
                    or type(blank) is not int or not 0 <= blank < len(vocab)
                    or type(step.get("time_major")) is not bool
                    or not isinstance(step.get("join_token"), str)):
                raise ValueError("Invalid ctc_decode configuration.")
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
        for tol_key in ("abs_tol", "rel_tol"):
            if tol_key in example and example[tol_key] is not None:
                if not _number(example[tol_key]) or example[tol_key] < 0:
                    raise ValueError(f"Example '{ename}' {tol_key} must be a finite nonnegative number.")
        seen_names.add(ename)
        for fname, fkind in inputs.items():
            val = einputs[fname]
            if fkind in ("image", "audio"):
                if not isinstance(val, dict) or set(val) != {"asset"} or val["asset"] not in file_paths:
                    raise ValueError(f"Example {fkind} asset is missing from the bundle.")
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
                elif view == "boxes":
                    if (not isinstance(val, list) or any(
                        not isinstance(item, dict) or not isinstance(item.get("label"), str)
                        or not _number(item.get("score"))
                        or not isinstance(item.get("box"), list) or len(item["box"]) != 4
                        or any(not _number(c) for c in item["box"])
                        for item in val
                    )):
                        raise ValueError(f"Expected output '{out_name}' must be a list of detection boxes.")
                elif view == "mask":
                    if (not isinstance(val, dict) or type(val.get("width")) is not int or val["width"] < 1
                            or type(val.get("height")) is not int or val["height"] < 1
                            or not isinstance(val.get("labels"), list) or not isinstance(val.get("rle"), list)
                            or len(val["rle"]) % 2 != 0 or not isinstance(val.get("coverage"), dict)):
                        raise ValueError(f"Expected output '{out_name}' must be a segmentation mask object.")
                elif view == "keypoints":
                    if (not isinstance(val, dict) or not isinstance(val.get("points"), list)
                            or not isinstance(val.get("skeleton"), list)):
                        raise ValueError(f"Expected output '{out_name}' must be a keypoints object.")
                elif view == "tokens":
                    if (not isinstance(val, list) or any(
                        not isinstance(item, dict) or not isinstance(item.get("token"), str)
                        or not isinstance(item.get("label"), str) or not _number(item.get("score"))
                        or type(item.get("index")) is not int
                        for item in val
                    )):
                        raise ValueError(f"Expected output '{out_name}' must be a list of token entities.")

    if "eval_set" in manifest and manifest["eval_set"] is not None:
        eval_set = manifest["eval_set"]
        if (
            not isinstance(eval_set, dict)
            or set(eval_set) != {"format", "asset"}
            or eval_set.get("format") != "csv"
            or not isinstance(eval_set.get("asset"), str)
            or not eval_set["asset"].lower().endswith(".csv")
            or eval_set["asset"] not in file_paths
            or any(kind in ("image", "audio") for kind in inputs.values())
        ):
            raise ValueError("Invalid eval_set declaration.")
