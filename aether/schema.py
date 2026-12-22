"""The controls and result views an engineer declares for an app spec."""

from collections.abc import Mapping
from dataclasses import dataclass
import json
import keyword
import math
from pathlib import Path, PurePosixPath
import re


MISSING = object()
_INPUT_TYPES = {int: "integer", float: "number", str: "text", bool: "toggle"}
_INPUT_KIND_ALIASES = {"int": "integer", "float": "number", "str": "text", "bool": "toggle"}


class SpecError(ValueError):
    def __init__(self, message, *, events=(), report=None, compatibility_code=None):
        super().__init__(message)
        self.events = tuple(events)
        self.report = report
        self.compatibility_code = compatibility_code


PipelineError = SpecError


def check_key(value):
    if not isinstance(value, str) or not value.isidentifier() or keyword.iskeyword(value):
        raise PipelineError(f"Invalid name {value!r}. Use a Python identifier.")


def _check_label(label):
    if label is not None and (not isinstance(label, str) or not label.strip()):
        raise PipelineError("Control labels must be nonempty text.")


def check_project_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", value):
        raise PipelineError("Use lowercase letters, digits, hyphens, or underscores in the project ID.")


def portable_path(value):
    path = str(value).replace("\\", "/") if isinstance(value, Path) else value
    if not isinstance(path, str) or not path or any(
        part in ("", ".", "..") or part.endswith((" ", ".")) for part in path.split("/")
    ) or any(ch in path for ch in '\\:*?"<>|') or any(ord(ch) < 32 for ch in path):
        raise PipelineError(f"Use a safe project-relative path in place of {value!r}.")
    return PurePosixPath(path).as_posix()


def local_file(root, name, purpose):
    resolved = (root / portable_path(name)).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise PipelineError(f"{purpose} '{name}' must exist inside the project folder.")
    return resolved


def finite_number(value):
    if type(value) is int:
        return True
    return type(value) is float and math.isfinite(value)


def check_json(value, description):
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as error:
        raise PipelineError(f"{description} must be a JSON value with finite numbers.") from error


@dataclass(frozen=True)
class Input:
    name: str
    kind: str | type[int] | type[float] | type[str] | type[bool] | None = None
    label: str | None = None
    default: object = MISSING
    required: bool = True
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] = ()
    formats: tuple[str, ...] | None = None
    orientation: str = "preserve"
    unit: str | None = None
    description: str | None = None

    def __post_init__(self):
        check_key(self.name)
        _check_label(self.label)
        _check_label(self.unit)
        _check_label(self.description)
        if type(self.required) is not bool:
            raise PipelineError(f"Input '{self.name}' needs a true or false required flag.")
        if not isinstance(self.choices, (tuple, list)):
            raise PipelineError(f"Declare choices for '{self.name}' as a list.")
        kind = self.kind
        if type(kind) is type:
            kind = _INPUT_TYPES.get(kind, kind)
        elif isinstance(kind, str):
            kind = _INPUT_KIND_ALIASES.get(kind, kind)
        if kind is None:
            if not self.choices:
                raise PipelineError(f"Input '{self.name}' needs a type or at least one choice.")
            kind = "choice"
        if kind not in ("image", "audio", "integer", "number", "text", "choice", "toggle"):
            raise PipelineError(f"Input '{self.name}' has an unsupported kind.")
        object.__setattr__(self, "kind", kind)
        if self.kind == "choice":
            if not self.choices or any(not isinstance(item, str) for item in self.choices):
                raise PipelineError(f"Input '{self.name}' needs text choices.")
            if len(set(self.choices)) != len(self.choices):
                raise PipelineError(f"Input '{self.name}' has duplicate choices.")
        elif self.choices:
            raise PipelineError(f"Only choice inputs can declare choices ('{self.name}').")
        object.__setattr__(self, "choices", tuple(self.choices))
        if any(bound is not None for bound in (self.minimum, self.maximum)):
            if self.kind not in ("integer", "number") or any(
                bound is not None and not finite_number(bound)
                for bound in (self.minimum, self.maximum)
            ):
                raise PipelineError(f"Input '{self.name}' needs finite numeric bounds.")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise PipelineError(f"Input '{self.name}' has a minimum above its maximum.")
        if self.kind == "image":
            formats = ("jpeg", "png") if self.formats is None else self.formats
            if self.orientation not in ("preserve", "exif"):
                raise PipelineError(f"Input '{self.name}' needs a preserve or exif orientation.")
            if not isinstance(formats, (tuple, list)) or not formats or any(
                fmt not in ("jpeg", "png") for fmt in formats
            ):
                raise PipelineError(f"Input '{self.name}' supports JPEG and PNG formats.")
            if self.default is not MISSING:
                raise PipelineError(f"Use an example to supply an image for '{self.name}'.")
            object.__setattr__(self, "formats", tuple(formats))
        elif self.kind == "audio":
            formats = ("wav",) if self.formats is None else self.formats
            if not isinstance(formats, (tuple, list)) or not formats or any(fmt != "wav" for fmt in formats):
                raise PipelineError(f"Input '{self.name}' supports WAV audio.")
            if self.default is not MISSING:
                raise PipelineError(f"Use an example to supply audio for '{self.name}'.")
            object.__setattr__(self, "formats", tuple(formats))
        else:
            if self.formats is not None:
                object.__setattr__(self, "formats", tuple(self.formats))
            if self.default is not MISSING:
                self.validate(self.default)

    def manifest(self):
        result = {
            "name": self.name, "type": self.kind, "label": self.label or self.name,
            "required": self.required,
        }
        if self.default is not MISSING:
            result["default"] = self.default
        if self.minimum is not None:
            result["minimum"] = self.minimum
        if self.maximum is not None:
            result["maximum"] = self.maximum
        if self.choices:
            result["choices"] = list(self.choices)
        if self.kind == "image":
            result.update(formats=list(self.formats), orientation=self.orientation)
        elif self.kind == "audio":
            result.update(formats=list(self.formats))
        if self.unit is not None:
            result["unit"] = self.unit
        if self.description is not None:
            result["description"] = self.description
        return result

    def validate(self, value):
        if value is None and not self.required:
            return
        validators = {
            "integer": lambda: type(value) is int,
            "number": lambda: finite_number(value),
            "choice": lambda: isinstance(value, str) and value in self.choices,
            "text": lambda: isinstance(value, str),
            "toggle": lambda: type(value) is bool,
            "image": lambda: isinstance(value, (str, Path)),
            "audio": lambda: isinstance(value, (str, Path)),
        }
        if not validators[self.kind]():
            raise PipelineError(f"Input '{self.name}' must be a valid {self.kind}.")
        if self.minimum is not None and value < self.minimum:
            raise PipelineError(f"Input '{self.name}' must be at least {self.minimum}.")
        if self.maximum is not None and value > self.maximum:
            raise PipelineError(f"Input '{self.name}' must be at most {self.maximum}.")

    def prepare(self, value):
        self.validate(value)
        if self.kind == "audio" and value is not None:
            path = Path(value)
            if not path.is_file():
                raise PipelineError(f"Input '{self.name}' audio file was not found.")
            return path
        if self.kind != "image" or value is None:
            return value
        try:
            from PIL import Image, ImageOps
        except ImportError as error:
            raise PipelineError("Install Pillow to run image inputs on the desktop.") from error
        try:
            with Image.open(value, formats=tuple(fmt.upper() for fmt in self.formats)) as image:
                if image.format.lower() not in self.formats:
                    raise PipelineError(f"Input '{self.name}' has an undeclared image format.")
                if self.orientation == "exif":
                    return ImageOps.exif_transpose(image)
                return image.copy()
        except (OSError, ValueError) as error:
            if isinstance(error, PipelineError):
                raise
            raise PipelineError(f"Input '{self.name}' could not be opened as an image.") from error


@dataclass(frozen=True)
class Output:
    name: str
    view: str = "json"
    label: str | None = None
    unit: str | None = None
    description: str | None = None

    def __post_init__(self):
        check_key(self.name)
        _check_label(self.label)
        _check_label(self.unit)
        _check_label(self.description)
        if self.view not in ("label", "score", "scores", "boxes", "mask", "keypoints", "tokens", "text", "json"):
            raise PipelineError(f"Output '{self.name}' has an unsupported view.")

    def manifest(self):
        return {"name": self.name, "view": self.view, "label": self.label or self.name,
                **({"unit": self.unit} if self.unit is not None else {}),
                **({"description": self.description} if self.description is not None else {})}

    def validate(self, value):
        if self.view in ("label", "text") and not isinstance(value, str):
            raise PipelineError(f"Output '{self.name}' must be text.")
        if self.view == "score" and not finite_number(value):
            raise PipelineError(f"Output '{self.name}' must be a finite number.")
        if self.view == "scores" and (
            not isinstance(value, (tuple, list)) or any(not finite_number(item) for item in value)
        ):
            raise PipelineError(f"Output '{self.name}' must be a list of finite scores.")
        if self.view == "boxes":
            if not isinstance(value, (tuple, list)):
                raise PipelineError(f"Output '{self.name}' must be a list of detection objects.")
            for item in value:
                if (
                    not isinstance(item, Mapping)
                    or not isinstance(item.get("label"), str)
                    or not finite_number(item.get("score"))
                    or not isinstance(item.get("box"), (tuple, list))
                    or len(item["box"]) != 4
                    or any(not finite_number(coord) for coord in item["box"])
                ):
                    raise PipelineError(f"Each detection in '{self.name}' must have label, score, and 4 box coordinates.")
        if self.view == "mask":
            if (
                not isinstance(value, Mapping)
                or type(value.get("width")) is not int or value["width"] < 1
                or type(value.get("height")) is not int or value["height"] < 1
                or not isinstance(value.get("labels"), (tuple, list)) or not value["labels"]
                or not isinstance(value.get("rle"), (tuple, list))
                or len(value["rle"]) % 2 != 0
                or not isinstance(value.get("coverage"), Mapping)
            ):
                raise PipelineError(f"Output '{self.name}' must be a segmentation mask dict with width, height, labels, rle, and coverage.")
            rle = value["rle"]
            total = 0
            for i in range(0, len(rle), 2):
                cid, count = rle[i], rle[i + 1]
                if type(cid) is not int or not 0 <= cid < len(value["labels"]) or type(count) is not int or count < 1:
                    raise PipelineError(f"Output '{self.name}' has an invalid RLE mask entry.")
                total += count
            if total != value["width"] * value["height"]:
                raise PipelineError(f"Output '{self.name}' RLE counts must sum to width * height.")
            if any(not isinstance(k, str) or not finite_number(v) for k, v in value["coverage"].items()):
                raise PipelineError(f"Output '{self.name}' mask coverage must map labels to finite numbers.")
        if self.view == "keypoints":
            if (
                not isinstance(value, Mapping)
                or not isinstance(value.get("points"), (tuple, list))
                or not isinstance(value.get("skeleton"), (tuple, list))
            ):
                raise PipelineError(f"Output '{self.name}' must be a keypoints dict with points and skeleton.")
            n_pts = len(value["points"])
            for pt in value["points"]:
                if (
                    not isinstance(pt, Mapping)
                    or not isinstance(pt.get("label"), str)
                    or not finite_number(pt.get("x"))
                    or not finite_number(pt.get("y"))
                    or not finite_number(pt.get("score"))
                    or type(pt.get("visible")) is not bool
                ):
                    raise PipelineError(f"Each keypoint in '{self.name}' must have label, x, y, score, and visible.")
            for edge in value["skeleton"]:
                if (
                    not isinstance(edge, (tuple, list)) or len(edge) != 2
                    or type(edge[0]) is not int or type(edge[1]) is not int
                    or not 0 <= edge[0] < n_pts or not 0 <= edge[1] < n_pts
                ):
                    raise PipelineError(f"Each skeleton edge in '{self.name}' must be a valid pair of keypoint indices.")
        if self.view == "tokens":
            if not isinstance(value, (tuple, list)):
                raise PipelineError(f"Output '{self.name}' must be a list of token classification objects.")
            for item in value:
                if (
                    not isinstance(item, Mapping)
                    or not isinstance(item.get("token"), str)
                    or not isinstance(item.get("label"), str)
                    or not finite_number(item.get("score"))
                    or type(item.get("index")) is not int or item["index"] < 0
                ):
                    raise PipelineError(f"Each token item in '{self.name}' must have token, label, score, and index.")
        check_json(value, f"Output '{self.name}'")


def _label_output(cls: type[Output], name: str, label: str | None = None) -> Output:
    return cls(name, "label", label)


# Dataclasses capture the display label's default before the class-level factory is attached.
setattr(Output, "label", classmethod(_label_output))
