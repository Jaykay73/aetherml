"""Model steps shared by the desktop runner and the bundle manifest."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import warnings

import numpy as np
from packaging.version import InvalidVersion, Version

from .schema import PipelineError, check_key, portable_path


_LITERT_DTYPES = {
    np.dtype("float32"): "float32",
    np.dtype("uint8"): "uint8",
    np.dtype("int8"): "int8",
    np.dtype("int32"): "int32",
    np.dtype("int64"): "int64",
}

_ONNX_DTYPES = {
    "tensor(float)": "float32",
    "tensor(int32)": "int32",
    "tensor(int64)": "int64",
    "tensor(uint8)": "uint8",
    "tensor(int8)": "int8",
    "tensor(string)": "string",
}

_NP_DTYPES = {
    "float32": np.float32,
    "uint8": np.uint8,
    "int8": np.int8,
    "int32": np.int32,
    "int64": np.int64,
}


def installed_sklearn():
    try:
        return version("scikit-learn")
    except PackageNotFoundError as error:
        raise PipelineError(
            'Install scikit-learn to work with this model on the desktop: pip install "aether-mobile[sklearn]"'
        ) from error


def _normalize_bindings(single, mapping_or_seq, direction):
    if single is not None and mapping_or_seq is not None:
        raise PipelineError(f"Supply either positional {direction} or {direction}s=..., not both.")
    if single is not None:
        check_key(single)
        return None, (single,)
    if mapping_or_seq is None:
        raise PipelineError(f"Declare {direction} binding(s) for the model.")
    if isinstance(mapping_or_seq, str):
        check_key(mapping_or_seq)
        return None, (mapping_or_seq,)
    if isinstance(mapping_or_seq, Mapping):
        if not mapping_or_seq:
            raise PipelineError(f"Declare at least one {direction} binding.")
        names = []
        vars_out = []
        for tensor_name, var_name in mapping_or_seq.items():
            if not isinstance(tensor_name, str) or not tensor_name:
                raise PipelineError(f"Invalid model tensor name {tensor_name!r}.")
            check_key(var_name)
            names.append(tensor_name)
            vars_out.append(var_name)
        return tuple(names), tuple(vars_out)
    if isinstance(mapping_or_seq, (tuple, list)) and mapping_or_seq:
        vars_out = tuple(mapping_or_seq)
        for var_name in vars_out:
            check_key(var_name)
        return None, vars_out
    raise PipelineError(f"Invalid {direction} bindings for model step.")


def _coerce_input_array(value, spec):
    dtype = spec["dtype"]
    expected_shape = spec["shape"]
    if dtype == "string":
        if isinstance(value, np.ndarray):
            arr = value.astype(object)
        elif isinstance(value, (list, tuple)):
            arr = np.array(value, dtype=object)
        else:
            text = str(value)
            if expected_shape == [1, 1] or (len(expected_shape) == 2 and expected_shape[1] == 1):
                arr = np.array([[text]], dtype=object)
            elif len(expected_shape) == 1:
                arr = np.array([text], dtype=object)
            elif len(expected_shape) == 0:
                arr = np.array(text, dtype=object)
            else:
                arr = np.array([text], dtype=object)
        return arr

    np_dtype = _NP_DTYPES[dtype]
    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value, dtype=np_dtype)
    elif isinstance(value, (list, tuple)):
        arr = np.ascontiguousarray(np.array(value, dtype=np_dtype), dtype=np_dtype)
    else:
        scalar = int(value) if type(value) is bool else value
        if len(expected_shape) == 2 and (expected_shape[0] in (1, None)) and (expected_shape[1] in (1, None)):
            arr = np.array([[scalar]], dtype=np_dtype)
        elif len(expected_shape) == 1 and expected_shape[0] in (1, None):
            arr = np.array([scalar], dtype=np_dtype)
        elif len(expected_shape) == 0:
            arr = np.array(scalar, dtype=np_dtype)
        else:
            arr = np.array([scalar], dtype=np_dtype)

    if len(arr.shape) != len(expected_shape):
        raise PipelineError(f"Input '{spec['name']}' rank {len(arr.shape)} does not match model shape {expected_shape}.")
    for actual_dim, exp_dim in zip(arr.shape, expected_shape, strict=True):
        if exp_dim is not None and actual_dim != exp_dim:
            raise PipelineError(
                f"Input '{spec['name']}' shape {list(arr.shape)} does not match model shape {expected_shape}."
            )
    return arr


def _match_specs(declared_names, declared_vars, available_specs, kind, direction):
    by_name = {spec["name"]: spec for spec in available_specs}
    if declared_names is not None:
        selected = []
        for tensor_name in declared_names:
            if tensor_name not in by_name:
                raise PipelineError(
                    f"{kind} model is missing {direction} tensor '{tensor_name}'. "
                    f"Available: {list(by_name)}.",
                    compatibility_code="model.shape_mismatch",
                )
            selected.append(by_name[tensor_name])
        return selected
    if len(declared_vars) != len(available_specs):
        raise PipelineError(
            f"{kind} model has {len(available_specs)} {direction}(s), but pipeline declared {len(declared_vars)}.",
            compatibility_code="model.shape_mismatch",
        )
    return list(available_specs)


@dataclass
class SklearnModel:
    """Desktop-only scikit-learn estimator step."""

    model: object
    input: str
    output: str
    method: str = "predict"
    sklearn_version: str | None = None
    _loaded: tuple | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        check_key(self.input)
        check_key(self.output)
        if self.method not in ("predict", "predict_proba", "transform"):
            raise PipelineError(f"Unsupported scikit-learn method '{self.method}'.")
        if self.from_file:
            self.model = portable_path(self.model)
            if self.sklearn_version is None:
                raise PipelineError("Declare sklearn_version for a saved scikit-learn model.")
        else:
            current_version = installed_sklearn()
            if self.sklearn_version is not None and self.sklearn_version != current_version:
                raise PipelineError(f"Fitted model uses the installed scikit-learn {current_version}.")
            self.sklearn_version = current_version
            from sklearn.utils.validation import check_is_fitted

            if not callable(getattr(self.model, self.method, None)):
                raise PipelineError(f"Fitted model needs a '{self.method}' method.")
            try:
                check_is_fitted(self.model)
            except (TypeError, ValueError) as error:
                raise PipelineError("Fit the scikit-learn model before packaging it.") from error
        try:
            Version(self.sklearn_version)
        except (InvalidVersion, TypeError) as error:
            raise PipelineError("Declare an exact scikit-learn version such as 1.7.1.") from error

    @property
    def from_file(self):
        return isinstance(self.model, (str, Path))

    @property
    def requirements(self):
        return ["joblib", f"scikit-learn=={self.sklearn_version}"]

    def artifact(self, index):
        if self.from_file:
            return self.model
        return f"generated/{index + 1}-{self.output}.joblib"

    def manifest(self, index):
        return {
            "kind": "sklearn",
            "name": self.output,
            "method": self.method,
            "model": f"assets/{self.artifact(index)}",
            "sklearn_version": self.sklearn_version,
            "inputs": {"value": {"value": self.input}},
            "outputs": [self.output],
        }

    def save(self, path):
        import joblib

        joblib.dump(self.model, path, compress=3)

    def execute(self, value, path):
        if not self.from_file:
            return getattr(self.model, self.method)(value)
        if Version(installed_sklearn()) != Version(self.sklearn_version):
            raise PipelineError(f"This saved model needs scikit-learn {self.sklearn_version} on the desktop.")
        import joblib
        from sklearn.exceptions import InconsistentVersionWarning

        info = path.stat()
        key = (path, info.st_size, info.st_mtime_ns)
        if self._loaded is None or self._loaded[0] != key:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                try:
                    model = joblib.load(path)
                except InconsistentVersionWarning as error:
                    raise PipelineError("The saved model's scikit-learn version differs from its declaration.") from error
            self._loaded = (key, model)
        return getattr(self._loaded[1], self.method)(value)


class LiteRTModel:
    """Generic LiteRT (.tflite) inference step supporting single or multiple tensors."""

    def __init__(self, path, input=None, output=None, *, inputs=None, outputs=None, name="litert_model", label=None):
        check_key(name)
        self.path = portable_path(path)
        if not self.path.lower().endswith(".tflite"):
            raise PipelineError("LiteRTModel needs an exported .tflite file.", compatibility_code="model.unsupported")
        self.input_tensor_names, self.input_vars = _normalize_bindings(input, inputs, "input")
        self.output_tensor_names, self.output_vars = _normalize_bindings(output, outputs, "output")
        self.name = name
        self.label = label
        self._loaded = None
        self._inspected = None

    @property
    def requirements(self):
        return []

    def artifact(self, index):
        return self.path

    def bound_inputs(self):
        return {f"in_{i}": var for i, var in enumerate(self.input_vars)}

    def _load(self, path):
        info = path.stat()
        key = (path, info.st_size, info.st_mtime_ns)
        if self._loaded is not None and self._loaded[0] == key:
            return self._loaded
        with path.open("rb") as handle:
            if handle.read(8)[4:] != b"TFL3":
                raise PipelineError("The model file is not a LiteRT flatbuffer.", compatibility_code="model.invalid_file")
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            try:
                import tensorflow as tf
            except ImportError as error:
                raise PipelineError(
                    "Install ai-edge-litert or TensorFlow to run .tflite models: pip install ai-edge-litert"
                ) from error
            Interpreter = tf.lite.Interpreter
        try:
            interpreter = Interpreter(model_path=str(path), num_threads=1)
            interpreter.allocate_tensors()
        except Exception as error:
            raise PipelineError(
                f"Could not load LiteRT model '{self.path}': {error}",
                compatibility_code="model.invalid_file",
            ) from error
        in_details = interpreter.get_input_details()
        out_details = interpreter.get_output_details()
        in_specs = []
        for detail in in_details:
            dtype = _LITERT_DTYPES.get(np.dtype(detail["dtype"]))
            if dtype is None:
                raise PipelineError(
                    f"LiteRTModel tensor '{detail['name']}' uses unsupported dtype {detail['dtype']}.",
                    compatibility_code="model.unsupported",
                )
            shape = [int(d) if int(d) > 0 else None for d in detail["shape"]]
            in_specs.append({"name": detail["name"], "shape": shape, "dtype": dtype, "index": int(detail["index"])})
        out_specs = []
        for detail in out_details:
            dtype = _LITERT_DTYPES.get(np.dtype(detail["dtype"]))
            if dtype is None:
                raise PipelineError(
                    f"LiteRTModel output '{detail['name']}' uses unsupported dtype {detail['dtype']}.",
                    compatibility_code="model.unsupported",
                )
            shape = [int(d) if int(d) > 0 else None for d in detail["shape"]]
            out_specs.append({"name": detail["name"], "shape": shape, "dtype": dtype, "index": int(detail["index"])})
        selected_in = _match_specs(self.input_tensor_names, self.input_vars, in_specs, "LiteRT", "input")
        selected_out = _match_specs(self.output_tensor_names, self.output_vars, out_specs, "LiteRT", "output")
        self._loaded = (key, interpreter, selected_in, selected_out)
        self._inspected = (
            [{"name": s["name"], "shape": s["shape"], "dtype": s["dtype"]} for s in selected_in],
            [{"name": s["name"], "shape": s["shape"], "dtype": s["dtype"]} for s in selected_out],
        )
        return self._loaded

    def inspect(self, path):
        self._load(path)
        return self._inspected

    def manifest(self, index, path=None):
        if path is not None:
            self.inspect(path)
        if self._inspected is None:
            raise PipelineError("Inspect the LiteRT model file before building its manifest.")
        input_specs, output_specs = self._inspected
        entry = {
            "kind": "litert",
            "name": self.name,
            "model": f"assets/{self.path}",
            "inputs": {f"in_{i}": {"value": var} for i, var in enumerate(self.input_vars)},
            "outputs": list(self.output_vars),
            "input_specs": input_specs,
            "output_specs": output_specs,
        }
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, arguments, path):
        _, interpreter, selected_in, selected_out = self._load(path)
        for i, spec in enumerate(selected_in):
            arr = _coerce_input_array(arguments[f"in_{i}"], spec)
            interpreter.set_tensor(spec["index"], arr)
        interpreter.invoke()
        if len(selected_out) == 1:
            return interpreter.get_tensor(selected_out[0]["index"]).copy()
        return {
            var: interpreter.get_tensor(spec["index"]).copy()
            for var, spec in zip(self.output_vars, selected_out, strict=True)
        }


class OnnxModel:
    """Generic ONNX Runtime (.onnx) inference step supporting tensors and ai.onnx.ml models."""

    def __init__(self, path, input=None, output=None, *, inputs=None, outputs=None, name="onnx_model", label=None):
        check_key(name)
        self.path = portable_path(path)
        if not self.path.lower().endswith(".onnx"):
            raise PipelineError("OnnxModel needs an exported .onnx file.", compatibility_code="model.unsupported")
        self.input_tensor_names, self.input_vars = _normalize_bindings(input, inputs, "input")
        self.output_tensor_names, self.output_vars = _normalize_bindings(output, outputs, "output")
        self.name = name
        self.label = label
        self._loaded = None
        self._inspected = None

    @classmethod
    def from_sklearn(
        cls, estimator, path, initial_types, *, root=None, target_opset=17,
        input=None, output=None, inputs=None, outputs=None, name="onnx_model", label=None,
    ):
        """Export a fitted scikit-learn estimator or Pipeline to ONNX (without ZipMap) and wrap it."""
        try:
            from skl2onnx import convert_sklearn
        except ImportError as error:
            raise PipelineError(
                'Install skl2onnx to convert scikit-learn models to ONNX: pip install "aether-mobile[sklearn]"'
            ) from error
        destination = Path(root) / path if root is not None else Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        options = {"zipmap": False} if hasattr(estimator, "predict_proba") else None
        onnx_proto = convert_sklearn(estimator, initial_types=initial_types, target_opset=target_opset, options=options)
        destination.write_bytes(onnx_proto.SerializeToString())
        return cls(path, input=input, output=output, inputs=inputs, outputs=outputs, name=name, label=label)

    @property
    def requirements(self):
        return []

    def artifact(self, index):
        return self.path

    def bound_inputs(self):
        return {f"in_{i}": var for i, var in enumerate(self.input_vars)}

    def _load(self, path):
        info = path.stat()
        key = (path, info.st_size, info.st_mtime_ns)
        if self._loaded is not None and self._loaded[0] == key:
            return self._loaded
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise PipelineError(
                'Install onnxruntime to inspect and run .onnx models on the desktop: pip install "aether-mobile[onnx]"'
            ) from error
        try:
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        except Exception as error:
            raise PipelineError(f"Could not load ONNX model '{self.path}': {error}",
                                compatibility_code="model.invalid_file") from error
        in_specs = []
        for node in session.get_inputs():
            dtype = _ONNX_DTYPES.get(node.type)
            if dtype is None:
                raise PipelineError(
                    f"OnnxModel input '{node.name}' uses unsupported type {node.type}.",
                    compatibility_code="model.unsupported",
                )
            shape = [int(d) if type(d) is int and d > 0 else None for d in node.shape]
            in_specs.append({"name": node.name, "shape": shape, "dtype": dtype})
        out_specs = []
        for node in session.get_outputs():
            if node.type.startswith(("seq(", "map(")):
                raise PipelineError(
                    f"OnnxModel output '{node.name}' uses sequence/map type ({node.type}). "
                    "Export scikit-learn classifiers with options={'zipmap': False}.",
                    compatibility_code="model.unsupported_output",
                )
            dtype = _ONNX_DTYPES.get(node.type)
            if dtype is None:
                raise PipelineError(
                    f"OnnxModel output '{node.name}' uses unsupported type {node.type}.",
                    compatibility_code="model.unsupported",
                )
            shape = [int(d) if type(d) is int and d > 0 else None for d in node.shape]
            out_specs.append({"name": node.name, "shape": shape, "dtype": dtype})
        selected_in = _match_specs(self.input_tensor_names, self.input_vars, in_specs, "ONNX", "input")
        selected_out = _match_specs(self.output_tensor_names, self.output_vars, out_specs, "ONNX", "output")
        self._loaded = (key, session, selected_in, selected_out)
        self._inspected = (selected_in, selected_out)
        return self._loaded

    def inspect(self, path):
        self._load(path)
        return self._inspected

    def manifest(self, index, path=None):
        if path is not None:
            self.inspect(path)
        if self._inspected is None:
            raise PipelineError("Inspect the ONNX model file before building its manifest.")
        input_specs, output_specs = self._inspected
        entry = {
            "kind": "onnx",
            "name": self.name,
            "model": f"assets/{self.path}",
            "inputs": {f"in_{i}": {"value": var} for i, var in enumerate(self.input_vars)},
            "outputs": list(self.output_vars),
            "input_specs": input_specs,
            "output_specs": output_specs,
        }
        if self.label is not None:
            entry["display_name"] = self.label
        return entry

    def execute(self, arguments, path):
        _, session, selected_in, selected_out = self._load(path)
        feed = {
            spec["name"]: _coerce_input_array(arguments[f"in_{i}"], spec)
            for i, spec in enumerate(selected_in)
        }
        output_names = [spec["name"] for spec in selected_out]
        raw_outputs = session.run(output_names, feed)
        if len(selected_out) == 1:
            return raw_outputs[0]
        return dict(zip(self.output_vars, raw_outputs, strict=True))
