"""Evaluate the Android compatibility contract on the laptop."""

import json
from pathlib import Path
import re

from packaging.specifiers import InvalidSpecifier, SpecifierSet

from .native_ops import validate_native_manifest


REPORT_VERSION = 1
MOBILE_BUNDLE_SCHEMA = 2


def load_contract():
    return json.loads(Path(__file__).with_name("android_compatibility.json").read_text(encoding="utf-8"))


TARGET = load_contract()["target"]


def finding(code, status, component, message, suggestion=None, required=None, available=None):
    return dict(
        code=code, status=status, component=component, required=required,
        available=available, message=message, suggestion=suggestion,
    )


def report_for(contract):
    return {
        "report_version": REPORT_VERSION,
        "contract_version": contract["contract_version"],
        "target": contract["target"],
        "runtime": None,
        "compatible": False,
        "findings": [],
    }


def _identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9-]{0,63}", value) is not None


def _public_token(value):
    return value if isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_.:-]{0,63}", value) else None


_PORTABLE_CAP_REQ_RE = re.compile(r"^([A-Za-z][A-Za-z0-9-]{0,63})(?:\s*((?:<=|>=|!=|==|<|>).*))?$")
_PORTABLE_SPEC_CLAUSE_RE = re.compile(r"^(<=|>=|!=|==|<|>)\s*([0-9]+(?:\.[0-9]+)*)$")


def _requirement(text):
    if not isinstance(text, str):
        raise ValueError
    match = _PORTABLE_CAP_REQ_RE.fullmatch(text.strip())
    if not match:
        raise ValueError
    name, spec_text = match.group(1).lower(), (match.group(2) or "").strip()
    return name, _version_check(spec_text)


def _version_check(text):
    if not isinstance(text, str):
        raise ValueError
    stripped = text.strip()
    if not stripped:
        return SpecifierSet()
    clauses = [part.strip() for part in stripped.split(",")]
    if any(not clause or not _PORTABLE_SPEC_CLAUSE_RE.fullmatch(clause) for clause in clauses):
        raise ValueError
    return SpecifierSet(stripped)


def _installed(items):
    return {key: value for key, value in items.items() if value["availability"] != "unavailable"}


def _operation(step):
    kind = step.get("kind", "")
    return f"sklearn:{step.get('method', '')}" if kind == "sklearn" else kind


def _shapes_compatible(actual, expected):
    if len(actual) != len(expected):
        return False
    return all(exp is None or exp == act for act, exp in zip(actual, expected, strict=True))


class Assessment:
    def __init__(self, contract):
        self.contract = contract
        self.report = report_for(contract)

    def add(self, code, status, component, message, suggestion=None, required=None, available=None):
        self.report["findings"].append(finding(code, status, component, message, suggestion, required, available))

    def version(self, component, name, requirement, installed):
        try:
            specifier = _version_check(requirement)
        except (InvalidSpecifier, ValueError):
            self.add(
                f"{component}.invalid_version", "unsupported", name,
                "Invalid version constraint.", "Use a version constraint such as >=1,<2.",
            )
            return
        if not specifier.contains(installed):
            self.add(
                f"{component}.version_conflict", "unsupported", name,
                "The installed version conflicts with the requirement.",
                "Use a compatible version or choose an app release that provides the required version.",
                str(specifier), installed,
            )
        else:
            self.add(
                f"{component}.supported", "supported", name,
                "The installed version satisfies the requirement.",
                required=str(specifier), available=installed,
            )

    def runtime(self, manifest, declaration):
        runtimes = self.contract["runtimes"]
        installed = _installed(runtimes)
        model_operations = {_operation(step) for step in manifest["steps"] if step.get("kind") in ("litert", "onnx", "sklearn")}
        explicit = declaration.get("runtime")
        if explicit is not None:
            if not _identifier(explicit) or explicit not in runtimes:
                self.add(
                    "runtime.unknown", "unsupported", "runtime",
                    "The requested runtime is unknown to this app.",
                    "Choose a runtime listed by aether capabilities.",
                    explicit if _identifier(explicit) else None, list(installed),
                )
                return None
            if explicit not in installed:
                self.add(
                    "runtime.unavailable", "unsupported", "runtime",
                    runtimes[explicit]["reason"],
                    "Choose an installed model and runtime combination.", explicit, list(installed),
                )
                return None
            candidates = [explicit]
            reason = "Explicitly requested by the project."
        else:
            candidates = [
                key for key, adapter in installed.items()
                if adapter["execution"] == manifest.get("execution")
                and model_operations.intersection(adapter["operations"])
            ]
            reason = "Inferred from the model operations and execution mode."
            declared_operations = {_operation(step) for step in manifest["steps"]}
            complete = [key for key in candidates if declared_operations <= installed[key]["operations"].keys()]
            if len(complete) > 1:
                candidates = [min(complete, key=lambda key: (installed[key].get("priority", 100), key))]
                reason = "Multiple runtimes cover every operation. Selected by registry priority, then runtime ID."
            elif complete:
                candidates = complete
        if len(candidates) != 1:
            code = "runtime.ambiguous" if candidates else "runtime.no_match"
            message = (
                "The model operations point to multiple runtimes." if candidates
                else "No installed runtime matches the declared model operations."
            )
            self.add(
                code, "unsupported", "runtime", message,
                "Use either LiteRT (.tflite) or ONNX (.onnx) per pipeline, or declare runtime explicitly.",
                available=candidates or list(installed),
            )
            return None
        name = candidates[0]
        adapter = installed[name]
        self.report["runtime"] = {"id": name, "version": adapter["version"], "reason": reason}
        self.version("runtime", name, declaration.get("runtime_version", ""), adapter["version"])
        return adapter

    def dependencies(self, manifest):
        for item in manifest.get("requirements", []):
            self.add(
                "dependency.adapter_unsupported", "unsupported", str(item),
                "Android 0.8 runs native ONNX and LiteRT without an embedded Python runtime.",
                "Remove phone requirements and bake custom logic into your .onnx/.tflite model or native ops.",
                str(item), [],
            )

    def platform(self, declaration, device):
        platform = self.contract["platform"]
        api = declaration.get("min_android_api")
        abis = declaration.get("android_abis", [])
        if (api is not None and (type(api) is not int or api < 1)) or (
            not isinstance(abis, list)
            or any(not isinstance(abi, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,30}", abi) for abi in abis)
        ):
            self.add(
                "android.invalid_requirement", "unsupported", "android",
                "Invalid Android API or ABI declaration.",
                "Use a positive SDK API level and a list of Android ABI names.",
            )
            return None
        required_api = max(platform["min_api"], api or platform["min_api"])
        installed_abis = platform["abis"]
        supported_abis = [abi for abi in installed_abis if not abis or abi in abis]
        if not supported_abis or (device and not set(supported_abis).intersection(device["abis"])):
            self.add(
                "android.abi_conflict", "unsupported", "android.abi",
                "The required ABI is unavailable on this target.",
                "Use a phone and APK with a matching ABI.",
                required=abis or installed_abis, available=device["abis"] if device else installed_abis,
            )
        else:
            self.add(
                "android.abi_supported", "supported", "android.abi",
                "The app provides a matching Android ABI.",
                required=supported_abis, available=installed_abis,
            )
        if device and device["api"] < required_api:
            self.add(
                "android.api_conflict", "unsupported", "android.api",
                "This phone is below the required Android API level.",
                "Use an Android device at or above the required API level.", required_api, device["api"],
            )
        elif not device and required_api > platform["min_api"]:
            self.add(
                "android.api_device_check", "needs_device_test", "android.api",
                "The project needs a newer API than some phones supported by the APK.",
                "Confirm the phone's API level. Android import enforces this requirement.",
                required_api, platform["min_api"],
            )
        else:
            self.add(
                "android.api_supported", "supported", "android.api",
                "The target satisfies the minimum Android API level.",
                required=required_api, available=device["api"] if device else platform["min_api"],
            )
        return {"min_api": required_api, "abis": supported_abis}

    def operations(self, manifest, adapter, declaration):
        operations = adapter["operations"] if adapter else {}
        models = []
        needed = {}
        produced_tensors = {}
        for index, step in enumerate(manifest["steps"]):
            operation = _operation(step)
            support = operations.get(operation)
            if support is None:
                self.add(
                    "operation.unsupported", "unsupported", f"step.{index + 1}",
                    "This step is unavailable in the selected runtime.",
                    "Replace it with an operation listed for the runtime or bake it into the model.",
                    _public_token(operation), list(operations),
                )
                if step.get("kind") != "python" and "model" in step:
                    self.add(
                        "model.unsupported", "unsupported", f"step.{index + 1}",
                        "No model format is registered for this step.",
                        "Export the model to .onnx or .tflite.",
                    )
                continue
            capability = support["capability"]
            needed.setdefault(capability, "")
            self.add(
                "operation.supported", "supported", f"step.{index + 1}",
                "The operation is registered for the runtime.", required=capability,
            )
            if operation == "image_preprocess" and step.get("outputs"):
                h, w = step["size"]
                c = 1 if step["color"] == "grayscale" else 3
                shape = [1, h, w, c] if step["layout"] == "NHWC" else [1, c, h, w]
                produced_tensors[step["outputs"][0]] = {"shape": shape, "dtype": step["dtype"]}
                if len(step["outputs"]) == 2:
                    produced_tensors[step["outputs"][1]] = {"shape": [8], "dtype": "float32"}
            elif operation == "tabular_features" and len(step.get("outputs", [])) == 1:
                n = len(step["order"])
                shape = [1, n] if step.get("rank", 2) == 2 else [n]
                produced_tensors[step["outputs"][0]] = {"shape": shape, "dtype": step["dtype"]}
            elif operation == "text_tokenize" and step.get("outputs"):
                shape = [1, step["max_length"]]
                for out_var in step["outputs"]:
                    produced_tensors[out_var] = {"shape": shape, "dtype": step["dtype"]}
            elif operation == "audio_preprocess" and len(step.get("outputs", [])) == 1:
                frames = 1 + (step["max_samples"] - step["frame_length"]) // step["frame_step"]
                if step.get("n_mfcc") is not None:
                    bins = step["n_mfcc"]
                elif step.get("n_mels") is not None:
                    bins = step["n_mels"]
                else:
                    bins = step["frame_length"] // 2 + 1
                shape = [1, frames, bins, 1] if step["layout"] == "NHWC" else [1, frames, bins]
                produced_tensors[step["outputs"][0]] = {"shape": shape, "dtype": "float32"}
            elif operation == "quantize" and len(step.get("outputs", [])) == 1:
                src_var = step.get("inputs", {}).get("value", {}).get("value")
                upstream = produced_tensors.get(src_var)
                if upstream is not None:
                    produced_tensors[step["outputs"][0]] = {"shape": list(upstream["shape"]), "dtype": step["dtype"]}
            elif operation == "dequantize" and len(step.get("outputs", [])) == 1:
                src_var = step.get("inputs", {}).get("value", {}).get("value")
                upstream = produced_tensors.get(src_var)
                if upstream is not None:
                    produced_tensors[step["outputs"][0]] = {"shape": list(upstream["shape"]), "dtype": "float32"}

            if "format" in support:
                name = support["format"]
                model = self.contract["model_formats"].get(name)
                if (not model or model["availability"] == "unavailable"
                        or support["family"] not in model["families"]):
                    self.add(
                        "model.unsupported", "unsupported", f"step.{index + 1}",
                        "The required model format is unavailable.",
                        "Use a model format supported by the installed runtime.", required=name,
                    )
                else:
                    allowed_dtypes = set(model.get("dtypes", []))
                    bad_dtypes = [
                        spec["dtype"] for spec in (*step.get("input_specs", []), *step.get("output_specs", []))
                        if spec.get("dtype") not in allowed_dtypes
                    ]
                    if bad_dtypes:
                        self.add(
                            "model.unsupported_dtype", "unsupported", f"step.{index + 1}",
                            "The model uses a tensor dtype unsupported by this runtime.",
                            "Re-export the model using a supported tensor dtype.",
                            bad_dtypes[0], sorted(allowed_dtypes),
                        )
                    else:
                        models.append({"step": index + 1, "format": name, "version": model["version"], "family": support["family"]})
                        self.add(
                            "model.supported", "supported", f"step.{index + 1}",
                            "The model format is registered for this operation.",
                            required=name, available=model["version"],
                        )
                    for i, spec in enumerate(step.get("input_specs", [])):
                        binding = step.get("inputs", {}).get(f"in_{i}", {})
                        upstream = produced_tensors.get(binding.get("value"))
                        if upstream is not None:
                            if upstream["dtype"] != spec["dtype"] or not _shapes_compatible(upstream["shape"], spec["shape"]):
                                self.add(
                                    "model.shape_mismatch", "unsupported", f"step.{index + 1}",
                                    f"Upstream tensor shape/dtype ({upstream['shape']}, {upstream['dtype']}) does not match "
                                    f"model input '{spec['name']}' ({spec['shape']}, {spec['dtype']}).",
                                    "Align your preprocessing size, layout, and dtype with the model input signature.",
                                    f"{spec['shape']} {spec['dtype']}", f"{upstream['shape']} {upstream['dtype']}",
                                )
                    for out_var, spec in zip(step.get("outputs", []), step.get("output_specs", [])):
                        produced_tensors[out_var] = {"shape": list(spec["shape"]), "dtype": spec["dtype"]}

        available = {rule["capability"] for rule in operations.values()}
        available.update(adapter["optional_capabilities"] if adapter else ())
        for declared in declaration.get("capabilities", []):
            try:
                name, version = _requirement(declared)
            except (InvalidSpecifier, ValueError):
                self.add(
                    "capability.invalid", "unsupported", "capabilities",
                    "Invalid capability requirement.",
                    "Use a registered capability identifier and optional version constraint.",
                )
                continue
            needed[name] = ",".join(part for part in (needed.get(name), str(version)) if part)
        resolved = []
        for name, constraint in sorted(needed.items()):
            entry = self.contract["capabilities"].get(name)
            if not entry or entry["availability"] == "unavailable":
                self.add(
                    "capability.missing", "unsupported", name,
                    "The app does not have this required capability.",
                    "Use an app release with this built-in capability or remove the requirement.",
                    constraint, sorted(available),
                )
            elif name not in available:
                self.add(
                    "capability.adapter_unsupported", "unsupported", name,
                    "The selected adapter does not provide this capability.",
                    "Choose an adapter that implements it.", constraint, sorted(available),
                )
            else:
                self.version("capability", name, constraint, entry["version"])
                resolved.append({"id": name, "version": entry["version"], "requires": constraint})
        return models, resolved

    def controls(self, manifest, adapter):
        if adapter is None:
            return
        for direction, key in (("inputs", "type"), ("outputs", "view")):
            for index, field in enumerate(manifest[direction]):
                kind = field.get(key)
                supported = kind in adapter[direction]
                self.add(
                    f"{direction}.{'supported' if supported else 'unsupported'}",
                    "supported" if supported else "unsupported",
                    f"{direction}.{index + 1}",
                    "The adapter supports this control." if supported else "The adapter cannot render this control.",
                    None if supported else "Declare a control supported by this runtime.",
                    _public_token(kind), adapter[direction],
                )


def assess(manifest, contract, *, declarations=None, device=None):
    result = Assessment(contract)
    schema = manifest.get("schema_version")
    metadata = manifest.get("compatibility")
    if type(schema) is not int or schema not in contract["bundle_schemas"]:
        result.add(
            "bundle.schema_unsupported", "unsupported", "bundle",
            "This app cannot read the bundle schema.",
            "Repackage the project with Aether 0.8.",
            schema if type(schema) is int else None, contract["bundle_schemas"],
        )
        return result.report, None
    if metadata is not None and (
        not isinstance(metadata, dict)
        or type(metadata.get("contract_version")) is not int
        or metadata["contract_version"] != contract["contract_version"]
        or metadata.get("target") != contract["target"]
    ):
        result.add(
            "contract.unsupported", "unsupported", "compatibility",
            "The bundle targets an unknown app or compatibility contract.",
            f"Repackage for {contract['target']} or update the phone app.",
            available=contract["contract_version"],
        )
        return result.report, None
    declaration = metadata.get("declarations") if metadata is not None else (declarations or {})
    if (not isinstance(declaration, dict)
            or declaration.keys() - {"runtime", "runtime_version", "capabilities", "min_android_api", "android_abis"}
            or not isinstance(declaration.get("capabilities", []), list)):
        result.add(
            "contract.invalid_declarations", "unsupported", "compatibility",
            "Invalid runtime or capability declarations.",
            "Repackage using the AppSpec runtime and capabilities options.",
        )
        return result.report, None
    try:
        adapter = result.runtime(manifest, declaration)
        result.dependencies(manifest)
        platform = result.platform(declaration, device)
        models, capabilities = result.operations(manifest, adapter, declaration)
        result.controls(manifest, adapter)
        if any(step.get("kind") == "python" for step in manifest["steps"]):
            result.add(
                "python.desktop_only", "unsupported", "python",
                "Android 0.8 does not execute custom Python functions on the phone.",
                "Bake custom logic into your .onnx/.tflite model or use Aether's native preprocessing/postprocessing steps.",
            )
        if adapter:
            if manifest.get("execution") != adapter["execution"]:
                result.add(
                    "runtime.execution_conflict", "unsupported", "runtime",
                    "This runtime cannot execute the declared pipeline mode.",
                    "Use native-pipeline-v1 with an OnnxModel or LiteRTModel.",
                )
            else:
                try:
                    validate_native_manifest(manifest)
                except ValueError as error:
                    result.add(
                        "adapter.validation_failed", "unsupported", "pipeline", str(error),
                        "Use the supported steps, bindings, controls, and model files for this adapter.",
                    )
    except (TypeError, KeyError, AttributeError, IndexError, ValueError):
        result.add(
            "bundle.invalid_metadata", "unsupported", "bundle",
            "The bundle has malformed compatibility or pipeline metadata.",
            "Check the project definition and repackage with the current SDK.",
        )
        return result.report, None

    if adapter is None or any(item["status"] == "unsupported" for item in result.report["findings"]):
        return result.report, None

    selected = result.report["runtime"]
    plan = {
        "contract_version": contract["contract_version"],
        "target": contract["target"],
        "runtime": {"id": selected["id"], "version": selected["version"]},
        "declarations": declaration,
        "capabilities": capabilities,
        "models": models,
        "android": platform,
    }
    if metadata is not None and metadata != plan:
        result.add(
            "contract.requirements_mismatch", "unsupported", "compatibility",
            "The bundle's runtime, models, or required capability list does not match its pipeline.",
            "Repackage from the Python definition so all required capabilities are recorded.",
        )
        return result.report, None

    result.report["compatible"] = True
    result.add(
        "device.execution", "needs_device_test", "device",
        "Static checks cannot confirm device execution, prediction agreement, or resource usage.",
        "Import on a compatible phone and run reference inputs offline.",
    )
    return result.report, plan
