"""Declare and run an AetherML app spec of named model and preprocessing steps."""

from collections.abc import Mapping
from dataclasses import dataclass
import inspect
import math
from pathlib import Path
import platform
from threading import RLock
from time import perf_counter_ns
from uuid import NAMESPACE_URL, uuid5

from .compatibility import TARGET
from .eval import evaluate_spec, load_tabular_csv
from .models import LiteRTModel, OnnxModel, SklearnModel
from .native_ops import (
    NATIVE_EXECUTION, AffineValues, AudioPreprocess, CTCDecode, Classify, CombineValues,
    Dequantize, DetectBoxes, DetectKeypoints, ExtractScalar, ImagePreprocess, MathTransform,
    OneHotEncode, OrdinalEncode, Quantize, SegmentMask, TabularFeatures, TextTokenize,
    TokenClassify, native_input_values,
)
from .schema import (
    Input, MISSING, Output, PipelineError, check_json, check_key,
    check_project_id, local_file, portable_path,
)


NATIVE_OPS = (
    ImagePreprocess, AudioPreprocess, TabularFeatures, AffineValues, MathTransform,
    OneHotEncode, CombineValues, OrdinalEncode, Quantize, Dequantize,
    TextTokenize, Classify, DetectBoxes, SegmentMask, DetectKeypoints,
    CTCDecode, TokenClassify, ExtractScalar,
)
NATIVE_MODELS = (LiteRTModel, OnnxModel)


@dataclass(frozen=True)
class Asset:
    path: str

    def __post_init__(self):
        object.__setattr__(self, "path", portable_path(self.path))


@dataclass(frozen=True)
class Example:
    name: str
    inputs: Mapping
    expected: Mapping | None = None
    tolerance: float = 1e-4
    abs_tol: float | None = None
    rel_tol: float | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise PipelineError("Give each example a name.")
        if type(self.tolerance) not in (float, int) or not 0 <= self.tolerance < math.inf:
            raise PipelineError("Example tolerance must be finite and nonnegative.")
        if self.abs_tol is not None and (type(self.abs_tol) not in (float, int) or not 0 <= self.abs_tol < math.inf):
            raise PipelineError("Example abs_tol must be finite and nonnegative.")
        if self.rel_tol is not None and (type(self.rel_tol) not in (float, int) or not 0 <= self.rel_tol < math.inf):
            raise PipelineError("Example rel_tol must be finite and nonnegative.")
        if self.abs_tol is None and self.rel_tol is None and self.tolerance >= 1.0:
            raise PipelineError(
                "Example tolerance >= 1.0 sets a >= 100% relative tolerance; "
                "pass abs_tol=... (and optional rel_tol=...) instead."
            )
        if not isinstance(self.inputs, Mapping) or (
            self.expected is not None and not isinstance(self.expected, Mapping)
        ):
            raise PipelineError("Example inputs and expected outputs must be mappings.")

    def resolved_tolerances(self) -> tuple[float, float]:
        """Return (rel_tol, abs_tol) for numeric reference output matching."""
        if self.abs_tol is None and self.rel_tol is None:
            tol = float(self.tolerance)
            return tol, tol
        rel = 0.0 if self.rel_tol is None else float(self.rel_tol)
        abs_ = 0.0 if self.abs_tol is None else float(self.abs_tol)
        return rel, abs_


@dataclass(frozen=True)
class Step:
    function: object
    inputs: Mapping[str, str | Asset] | None = None
    outputs: str | tuple[str, ...] | None = None
    name: str | None = None


@dataclass
class _BoundStep:
    step: object
    name: str
    inputs: dict
    outputs: tuple


def _match(actual, expected, tolerance, *, rel_tol=None, abs_tol=None):
    rel = tolerance if rel_tol is None else rel_tol
    abs_ = tolerance if abs_tol is None else abs_tol
    if isinstance(expected, Mapping):
        return isinstance(actual, Mapping) and actual.keys() == expected.keys() and all(
            _match(actual[key], value, tolerance, rel_tol=rel, abs_tol=abs_) for key, value in expected.items()
        )
    if isinstance(expected, (list, tuple)):
        return isinstance(actual, (list, tuple)) and len(actual) == len(expected) and all(
            _match(left, right, tolerance, rel_tol=rel, abs_tol=abs_) for left, right in zip(actual, expected)
        )
    if type(expected) is bool:
        return type(actual) is bool and actual == expected
    if type(expected) in (float, int) and type(actual) in (float, int):
        return math.isclose(actual, expected, rel_tol=rel, abs_tol=abs_)
    return type(actual) is type(expected) and actual == expected


def _add_asset(assets, key, path):
    if key in assets and assets[key] != path:
        raise PipelineError(f"Two model or data assets use '{key}'.")
    assets[key] = path


class AppSpec:
    def __init__(
        self, *steps, inputs, outputs, name="Model", version="1", project_id=None, root=None,
        sources=(), requirements=(), requires_python=">=3.11", examples=(),
        runtime=None, runtime_version="", capabilities=(), min_android_api=None, android_abis=(),
        eval_set=None,
    ):
        self.name = name
        self.version = version
        if not all(isinstance(item, str) and item.strip() for item in (name, version)):
            raise PipelineError("Give the project a name and version.")
        self.project_id = uuid5(NAMESPACE_URL, f"aether:{name}").hex if project_id is None else project_id
        check_project_id(self.project_id)
        self.root = Path.cwd().resolve() if root is None else Path(root).resolve()
        if not self.root.is_dir():
            raise PipelineError("The project root must be an existing folder.")
        self.inputs = tuple(inputs)
        self.outputs = tuple(outputs)
        if not self.inputs or any(not isinstance(item, Input) for item in self.inputs):
            raise PipelineError("Declare at least one Input.")
        if not self.outputs or any(not isinstance(item, Output) for item in self.outputs):
            raise PipelineError("Declare at least one Output.")
        for controls in (self.inputs, self.outputs):
            if len({control.name for control in controls}) != len(controls):
                raise PipelineError("Input and output declarations must each have unique names.")
        if not steps:
            raise PipelineError("Add at least one step to the app spec.")
        self.sources = tuple(portable_path(path) for path in sources)
        self.requires_python = requires_python
        self.mobile_requirements = {
            "runtime": runtime, "runtime_version": runtime_version,
            "capabilities": [capabilities] if isinstance(capabilities, str) else list(capabilities),
            "min_android_api": min_android_api,
            "android_abis": [android_abis] if isinstance(android_abis, str) else list(android_abis),
        }
        self.examples = tuple(examples)
        if any(not isinstance(example, Example) for example in self.examples):
            raise PipelineError("Supply examples using Example.")
        if len({example.name for example in self.examples}) != len(self.examples):
            raise PipelineError("Example names must be unique.")
        if eval_set is None:
            self.eval_set = None
        else:
            if any(item.kind in ("image", "audio") for item in self.inputs):
                raise PipelineError("Bundled eval_set CSV requires a tabular app spec without image or audio inputs.")
            if isinstance(eval_set, Asset):
                raw_eval = eval_set.path
            elif isinstance(eval_set, (str, Path)):
                raw_eval = portable_path(eval_set)
            else:
                raise PipelineError("Supply eval_set as a project-relative CSV path or Asset.")
            if not raw_eval.lower().endswith(".csv"):
                raise PipelineError("eval_set must point to a .csv file.")
            self.eval_set = raw_eval
        self._steps = self._bind(steps)
        automatic = ["pillow"] if any(item.kind == "image" for item in self.inputs) else []
        for bound in self._steps:
            if isinstance(bound.step, SklearnModel):
                automatic.extend(bound.step.requirements)
        declared = (requirements,) if isinstance(requirements, str) else tuple(requirements)
        if all(isinstance(step, (*NATIVE_OPS, *NATIVE_MODELS)) for step in steps) and any(
            isinstance(step, NATIVE_MODELS) for step in steps
        ):
            self.execution = NATIVE_EXECUTION
            self.requirements = declared
        else:
            self.execution = "trusted-python"
            self.requirements = tuple(dict.fromkeys([*declared, *automatic]))
        self._lock = RLock()

    def _bind(self, steps):
        known = {item.name for item in self.inputs}
        result = []
        for candidate in steps:
            if isinstance(candidate, NATIVE_OPS):
                descriptor = candidate.manifest()
                bound = _BoundStep(
                    candidate, descriptor["name"],
                    {key: binding["value"] for key, binding in descriptor["inputs"].items()},
                    tuple(descriptor["outputs"]),
                )
            elif isinstance(candidate, NATIVE_MODELS):
                bound = _BoundStep(candidate, candidate.name, candidate.bound_inputs(), candidate.output_vars)
            elif isinstance(candidate, SklearnModel):
                bound = _BoundStep(candidate, candidate.output, {"value": candidate.input}, (candidate.output,))
            else:
                step = candidate if isinstance(candidate, Step) else Step(candidate)
                function = step.function
                if not inspect.isfunction(function) or function.__qualname__ != function.__name__:
                    raise PipelineError("Use a top-level Python function for each Python step.")
                check_key(function.__name__)
                name = step.name or function.__name__
                if not isinstance(name, str):
                    raise PipelineError("Python step names must be text.")
                signature = inspect.signature(function)
                if step.inputs is None:
                    bindings = {
                        param.name: param.name for param in signature.parameters.values()
                        if param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
                        and (param.name in known or param.default is param.empty)
                    }
                elif isinstance(step.inputs, Mapping):
                    bindings = dict(step.inputs)
                else:
                    raise PipelineError(f"Step '{name}' needs a mapping of Python arguments to inputs.")
                try:
                    signature.bind(**dict.fromkeys(bindings))
                except TypeError as error:
                    raise PipelineError(f"Check argument bindings for step '{name}': {error}.") from error
                outputs = step.outputs if step.outputs is not None else function.__name__
                if not isinstance(outputs, (str, tuple, list)):
                    raise PipelineError(f"Step '{name}' needs an output name or list of names.")
                outputs = (outputs,) if isinstance(outputs, str) else tuple(outputs)
                bound = _BoundStep(step, name, bindings, outputs)

            for binding in bound.inputs.values():
                if isinstance(binding, Asset):
                    continue
                if not isinstance(binding, str) or binding not in known:
                    raise PipelineError(f"Step '{bound.name}' references unknown input {binding!r}.")
            if not bound.outputs:
                raise PipelineError(f"Step '{bound.name}' must produce at least one named output.")
            for output in bound.outputs:
                check_key(output)
                if output in known:
                    raise PipelineError(f"Step '{bound.name}' would overwrite '{output}'. Use a new output name.")
                known.add(output)
            result.append(bound)
        for output in self.outputs:
            if output.name not in known:
                raise PipelineError(f"No step produces the declared output '{output.name}'.")
        return tuple(result)

    def _input_values(self, inputs):
        if not isinstance(inputs, Mapping):
            raise PipelineError("Supply inputs as a mapping of field names to values.")
        if inputs.keys() - {item.name for item in self.inputs}:
            raise PipelineError("The supplied input includes an undeclared field.")
        values = {}
        for item in self.inputs:
            value = inputs.get(item.name, item.default)
            if value is MISSING:
                if item.required:
                    raise PipelineError(f"Missing required input '{item.name}'.")
                value = None
            values[item.name] = value
        return values

    def run(self, inputs):
        """Run locally and return outputs, progress events, and elapsed time."""
        with self._lock:
            return self._run(inputs)

    def _run(self, inputs):
        start = perf_counter_ns()
        events = []

        def event(status, step=None):
            elapsed = (perf_counter_ns() - start) / 1e6
            entry = {"status": status, "elapsed_ms": elapsed}
            if step is not None:
                entry["step"] = step
            events.append(entry)

        active_step = None
        try:
            event("validating")
            inputs = self._input_values(inputs)
            if self.execution == NATIVE_EXECUTION:
                try:
                    values = native_input_values((control.manifest() for control in self.inputs), inputs)
                except ValueError as error:
                    raise PipelineError(str(error)) from error
                for control in self.inputs:
                    if control.kind in ("image", "audio"):
                        values[control.name] = control.prepare(values[control.name])
            else:
                values = {control.name: control.prepare(inputs[control.name]) for control in self.inputs}

            for index, bound in enumerate(self._steps):
                active_step = bound.name
                event("started", active_step)
                arguments = {
                    key: local_file(self.root, ref.path, "Asset") if isinstance(ref, Asset) else values[ref]
                    for key, ref in bound.inputs.items()
                }
                step = bound.step
                if isinstance(step, Step):
                    try:
                        result = step.function(**arguments)
                    except Exception as error:
                        raise PipelineError(f"Python step '{bound.name}' failed ({type(error).__name__}).") from error
                elif isinstance(step, NATIVE_OPS):
                    try:
                        result = step.execute(arguments)
                    except ValueError as error:
                        raise PipelineError(str(error)) from error
                elif isinstance(step, NATIVE_MODELS):
                    path = local_file(self.root, step.artifact(index), "Model")
                    result = step.execute(arguments, path)
                else:
                    path = local_file(self.root, step.artifact(index), "Model") if step.from_file else None
                    result = step.execute(arguments["value"], path)
                if len(bound.outputs) == 1:
                    values[bound.outputs[0]] = result
                elif isinstance(result, Mapping) and result.keys() == set(bound.outputs):
                    values.update(result)
                else:
                    raise PipelineError(f"Step '{bound.name}' must return its declared output keys.")
                event("finished", active_step)
                active_step = None
            result = {control.name: values[control.name] for control in self.outputs}
            for control in self.outputs:
                control.validate(result[control.name])
        except Exception as error:
            event("failed", active_step)
            message = str(error) if isinstance(error, PipelineError) else (
                f"Model step '{active_step}' failed ({type(error).__name__})."
            )
            raise PipelineError(message, events=events) from error
        event("succeeded")
        return {"outputs": result, "elapsed_ms": events[-1]["elapsed_ms"], "events": events}

    def _example_inputs(self, example, assets=None):
        values = self._input_values(example.inputs)
        for item in self.inputs:
            value = values[item.name]
            if item.kind in ("image", "audio") and value is not None:
                reference = value if isinstance(value, Asset) else Asset(value)
                path = local_file(self.root, reference.path, f"Example {item.kind}")
                if assets is None:
                    values[item.name] = path
                else:
                    entry = f"assets/{reference.path}"
                    _add_asset(assets, entry, path)
                    values[item.name] = {"asset": entry}
            else:
                item.validate(value)
        return values

    def _validate_expected(self, example):
        if example.expected is None:
            return
        if example.expected.keys() != {item.name for item in self.outputs}:
            raise PipelineError(f"Example '{example.name}' needs the declared output keys.")
        for control in self.outputs:
            control.validate(example.expected[control.name])
        check_json(dict(example.expected), f"Example '{example.name}'")

    def evaluate(self, data=None, *, targets=None):
        """Evaluate this tabular app spec across a CSV test set and return metrics."""
        with self._lock:
            return evaluate_spec(self, data, targets=targets)

    def check(self):
        """Compare declared examples against their expected outputs."""
        results = []
        for example in self.examples:
            if example.expected is None:
                continue
            self._validate_expected(example)
            result = self.run(self._example_inputs(example))
            rel_tol, abs_tol = example.resolved_tolerances()
            passed = _match(result["outputs"], example.expected, example.tolerance, rel_tol=rel_tol, abs_tol=abs_tol)
            entry = {
                "name": example.name,
                "passed": passed,
                "elapsed_ms": result["elapsed_ms"],
            }
            if not passed:
                entry["expected"] = dict(example.expected)
                entry["actual"] = dict(result["outputs"])
            results.append(entry)
        if not results:
            raise PipelineError("Add an example with expected outputs before running checks.")
        return results

    def _function_source(self, function, sources):
        raw_path = inspect.getsourcefile(function)
        if raw_path is None:
            raise PipelineError(f"Step '{function.__name__}' must come from a Python file.")
        path = Path(raw_path).resolve()
        if not path.is_relative_to(self.root) or path.suffix != ".py":
            raise PipelineError(f"Step '{function.__name__}' needs a Python file inside the project folder.")
        relative = path.relative_to(self.root)
        parts = relative.with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if not parts:
            raise PipelineError("Set the project root above the function's Python package.")
        for part in parts:
            check_key(part)
        sources[f"source/{relative.as_posix()}"] = local_file(self.root, relative, "Python source")
        for folder in relative.parents:
            if folder == Path("."):
                break
            package = folder / "__init__.py"
            if (self.root / package).is_file():
                sources[f"source/{package.as_posix()}"] = local_file(self.root, package, "Python source")
        return ".".join(parts), f"source/{relative.as_posix()}"

    def _bundle_contents(self, scratch, *, assess_runtime=False):
        sources = {}
        assets = {}
        for relative in self.sources:
            if not relative.endswith(".py"):
                raise PipelineError("List Python files in sources and use Asset for data files.")
            sources[f"source/{relative}"] = local_file(self.root, relative, "Python source")
        steps = []
        for index, bound in enumerate(self._steps):
            step = bound.step
            if isinstance(step, Step):
                module, source = self._function_source(step.function, sources)
                bindings = {}
                for name, ref in bound.inputs.items():
                    if isinstance(ref, Asset):
                        key = f"assets/{ref.path}"
                        _add_asset(assets, key, local_file(self.root, ref.path, "Asset"))
                        bindings[name] = {"asset": key}
                    else:
                        bindings[name] = {"value": ref}
                steps.append({
                    "kind": "python", "name": bound.name, "module": module, "source": source,
                    "function": step.function.__name__, "inputs": bindings, "outputs": list(bound.outputs),
                })
            elif isinstance(step, NATIVE_OPS):
                steps.append(step.manifest())
            elif isinstance(step, NATIVE_MODELS):
                relative = step.artifact(index)
                path = local_file(self.root, relative, "Model")
                key = f"assets/{relative}"
                _add_asset(assets, key, path)
                steps.append(step.manifest(index, path=path))
            else:
                relative = step.artifact(index)
                if not step.from_file:
                    path = scratch / f"{index}.joblib"
                    step.save(path)
                else:
                    path = local_file(self.root, relative, "Model")
                key = f"assets/{relative}"
                _add_asset(assets, key, path)
                steps.append(step.manifest(index))
        examples = []
        for example in self.examples:
            self._validate_expected(example)
            values = self._example_inputs(example, assets)
            entry = {
                "name": example.name, "inputs": values,
                "expected": dict(example.expected) if example.expected is not None else None,
                "tolerance": example.tolerance,
            }
            if example.abs_tol is not None:
                entry["abs_tol"] = example.abs_tol
            if example.rel_tol is not None:
                entry["rel_tol"] = example.rel_tol
            examples.append(entry)
        manifest = {
            "schema_version": 2 if self.execution == NATIVE_EXECUTION else 1,
            "project": {"id": self.project_id, "name": self.name, "version": self.version},
            "runtime": {"execution": self.execution, "python": platform.python_version()},
            "requires_python": self.requires_python,
            "requirements": list(self.requirements),
            "execution": self.execution,
            "inputs": [item.manifest() for item in self.inputs],
            "outputs": [item.manifest() for item in self.outputs],
            "steps": steps,
            "examples": examples,
        }
        if self.eval_set is not None:
            csv_file = local_file(self.root, self.eval_set, "Evaluation CSV")
            load_tabular_csv(csv_file, self.inputs, self.outputs)
            eval_entry = f"assets/{self.eval_set}"
            _add_asset(assets, eval_entry, csv_file)
            manifest["eval_set"] = {"format": "csv", "asset": eval_entry}
        return manifest, {**sources, **assets}

    def package(self, output, *, target=TARGET):
        """Write a checked Android bundle, or an explicit desktop archive with target=None."""
        from .bundle import build_bundle

        with self._lock:
            return build_bundle(self, output, target=target)


Pipeline = AppSpec
