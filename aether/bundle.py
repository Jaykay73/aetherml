"""Write and verify Aether bundles without importing their Python code."""

from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile
import zlib

from .android_profile import BUNDLE_LIMIT, MANIFEST_LIMIT, parse_manifest
from .compatibility import MOBILE_BUNDLE_SCHEMA, TARGET
from .native_ops import NATIVE_EXECUTION, validate_native_manifest
from .schema import (
    Input, Output, PipelineError, check_json, check_key, check_project_id, finite_number, portable_path,
)


def _entry_name(name):
    portable_path(name)
    if not name.startswith(("source/", "assets/")):
        raise PipelineError(f"Invalid bundle entry '{name}'.")
    return name.casefold()


def verify_model_headers(manifest, open_asset):
    for step in manifest["steps"]:
        kind = step.get("kind")
        if kind == "litert":
            with open_asset(step["model"]) as model:
                if model.read(8)[4:] != b"TFL3":
                    raise PipelineError(
                        "The model file is missing its LiteRT flatbuffer identifier.",
                        compatibility_code="model.invalid_file",
                    )
        elif kind == "onnx":
            with open_asset(step["model"]) as model:
                header = model.read(64)
            if not header or header.lstrip().startswith((b"{", b"[", b"<", b"PK")):
                raise PipelineError(
                    "The model file does not appear to be a binary ONNX protobuf.",
                    compatibility_code="model.invalid_file",
                )


def build_bundle(pipeline, output, *, target=TARGET):
    output = Path(output).resolve()
    if output.suffix.lower() != ".aether":
        raise PipelineError("Use a .aether filename for the bundle.")
    with tempfile.TemporaryDirectory() as directory:
        if target is None and any(pipeline.mobile_requirements.values()):
            raise PipelineError("Declared runtime and capability requirements need an Android packaging target.")
        manifest, files = pipeline._bundle_contents(Path(directory), assess_runtime=target is not None)
        if output in files.values():
            raise PipelineError("Save the bundle to a different file from its inputs.")
        names = [_entry_name(name) for name in files]
        if len(set(names)) != len(names):
            raise PipelineError("Bundle paths must remain unique when compared without letter case.")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                with ZipFile(handle, mode="w", compression=ZIP_DEFLATED) as archive:
                    records = []
                    total = 0
                    for name, path in sorted(files.items()):
                        if target is not None and path.stat().st_size > BUNDLE_LIMIT - total:
                            raise PipelineError("The project exceeds the Android expanded asset size limit.")
                        digest = hashlib.sha256()
                        size = 0
                        with path.open("rb") as source, archive.open(name, "w", force_zip64=True) as destination:
                            while chunk := source.read(1024 * 1024):
                                total += len(chunk)
                                if target is not None and total > BUNDLE_LIMIT:
                                    raise PipelineError("The project exceeds the Android expanded asset size limit.")
                                destination.write(chunk)
                                digest.update(chunk)
                                size += len(chunk)
                        records.append({"path": name, "bytes": size, "sha256": digest.hexdigest()})
                    manifest["files"] = records
                    check_json(manifest, "The bundle manifest")
                    if target is not None:
                        from .targets import check_manifest, require_supported

                        manifest["schema_version"] = MOBILE_BUNDLE_SCHEMA
                        report, plan = check_manifest(manifest, target, declarations=pipeline.mobile_requirements)
                        require_supported(report)
                        verify_model_headers(manifest, archive.open)
                        manifest["compatibility"] = plan
                    _verify_references(manifest, files)
                    payload = json.dumps(manifest, indent=2, allow_nan=False).encode("utf-8")
                    if target is not None and (len(payload) > MANIFEST_LIMIT or handle.tell() > BUNDLE_LIMIT):
                        raise PipelineError("This project exceeds the Android manifest or download size limit.")
                    archive.writestr("manifest.json", payload)
                if target is not None and handle.tell() > BUNDLE_LIMIT:
                    raise PipelineError("This project exceeds the Android download size limit.")
            os.replace(temporary, output)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return output


@contextmanager
def open_bundle(bundle, max_bytes):
    source = nullcontext(bundle) if hasattr(bundle, "read") else Path(bundle).open("rb")
    with source as stream:
        position = stream.tell()
        try:
            if stream.seek(0, os.SEEK_END) > max_bytes:
                raise PipelineError("The archive exceeds the inspection size limit.")
            with ZipFile(stream) as archive:
                yield archive
        finally:
            stream.seek(position)


def _verify(archive, *, verify_project=True, max_bytes=BUNDLE_LIMIT):
    names = archive.namelist()
    if names.count("manifest.json") != 1 or len(names) != len(set(names)):
        raise PipelineError("Expected one manifest and unique file names in the bundle.")
    if archive.getinfo("manifest.json").file_size > MANIFEST_LIMIT:
        raise PipelineError("The bundle manifest exceeds its size limit.")
    if sum(entry.file_size for entry in archive.infolist() if entry.filename != "manifest.json") > max_bytes:
        raise PipelineError("The expanded bundle exceeds the inspection size limit.")
    manifest = parse_manifest(archive.read("manifest.json").decode("utf-8"))
    if not isinstance(manifest, dict):
        raise PipelineError("Expected an Aether manifest object.")
    if verify_project and (type(manifest.get("schema_version")) is not int
                           or manifest["schema_version"] not in (1, MOBILE_BUNDLE_SCHEMA)):
        raise PipelineError("Unsupported Aether bundle format version.")
    check_json(manifest, "The bundle manifest")
    if not isinstance(manifest.get("files"), list):
        raise PipelineError("The bundle has no file inventory.")
    inventory = {}
    normalized = set()
    for record in manifest["files"]:
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise PipelineError("The bundle has an invalid file record.")
        name = record["path"]
        folded = _entry_name(name)
        if folded in normalized:
            raise PipelineError(f"Duplicate bundle path '{name}'.")
        normalized.add(folded)
        inventory[name] = record
    if set(names) != {"manifest.json", *inventory}:
        raise PipelineError("The bundle file list differs from its manifest.")
    for name, record in inventory.items():
        info = archive.getinfo(name)
        if type(record.get("bytes")) is not int or info.file_size != record["bytes"]:
            raise PipelineError(f"Bundle file '{name}' has the wrong size.")
        with archive.open(info) as contents:
            actual = hashlib.file_digest(contents, "sha256").hexdigest()
        if actual != record.get("sha256"):
            raise PipelineError(f"Checksum mismatch for bundle file '{name}'.")
    if verify_project:
        _verify_references(manifest, inventory)
    return manifest


def _verify_references(manifest, inventory):
    if manifest.get("execution") == NATIVE_EXECUTION:
        try:
            validate_native_manifest(manifest, inventory=inventory)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            raise PipelineError(str(error)) from error
        return
    try:
        project = manifest["project"]
        if not all(isinstance(project[key], str) and project[key] for key in ("name", "version")):
            raise ValueError
        check_project_id(project["id"])
        if not isinstance(manifest["requirements"], list) or manifest["execution"] != "trusted-python":
            raise ValueError
        if any(not isinstance(manifest[key], list) for key in ("inputs", "outputs", "steps", "examples")):
            raise ValueError
        inputs = []
        for control in manifest["inputs"]:
            fields = dict(control)
            fields["kind"] = fields.pop("type")
            inputs.append(Input(**fields))
        outputs = [Output(**control) for control in manifest["outputs"]]
        known = {control.name for control in inputs}
        output_names = {control.name for control in outputs}
        if (not inputs or not outputs or not manifest["steps"]
                or len(known) != len(inputs) or len(output_names) != len(outputs)):
            raise ValueError
        for step in manifest["steps"]:
            if not isinstance(step["name"], str) or not isinstance(step["inputs"], dict):
                raise ValueError
            if not isinstance(step["outputs"], list) or not step["outputs"]:
                raise ValueError
            if step["kind"] == "python":
                source = step["source"]
                parts = step["module"].split(".")
                for part in (*parts, step["function"]):
                    check_key(part)
                module_path = "source/" + "/".join(parts)
                if source not in (f"{module_path}.py", f"{module_path}/__init__.py") or source not in inventory:
                    raise ValueError
            elif step["kind"] in ("sklearn", "litert", "onnx"):
                asset = step["model"]
                if not asset.startswith("assets/") or asset not in inventory:
                    raise ValueError
            else:
                raise ValueError
            for argument, binding in step["inputs"].items():
                check_key(argument)
                if binding.keys() == {"asset"}:
                    if not binding["asset"].startswith("assets/") or binding["asset"] not in inventory:
                        raise ValueError
                elif binding.keys() != {"value"} or binding["value"] not in known:
                    raise ValueError
            for output in step["outputs"]:
                check_key(output)
                if output in known:
                    raise ValueError
                known.add(output)
        if not output_names <= known:
            raise ValueError
        example_names = set()
        input_names = {control.name for control in inputs}
        for example in manifest["examples"]:
            name = example["name"]
            tolerance = example["tolerance"]
            if (not isinstance(name, str) or not name.strip() or name in example_names
                    or not finite_number(tolerance) or tolerance < 0):
                raise ValueError
            example_names.add(name)
            values = example["inputs"]
            if values.keys() != input_names:
                raise ValueError
            for control in inputs:
                value = values[control.name]
                if control.kind in ("image", "audio") and value is not None:
                    if value.keys() != {"asset"} or not value["asset"].startswith("assets/") or value["asset"] not in inventory:
                        raise ValueError
                else:
                    control.validate(value)
            expected = example["expected"]
            if expected is not None:
                if expected.keys() != output_names:
                    raise ValueError
                for output in outputs:
                    output.validate(expected[output.name])
        if "eval_set" in manifest and manifest["eval_set"] is not None:
            eval_set = manifest["eval_set"]
            if (
                not isinstance(eval_set, dict)
                or set(eval_set) != {"format", "asset"}
                or eval_set.get("format") != "csv"
                or not isinstance(eval_set.get("asset"), str)
                or not eval_set["asset"].startswith("assets/")
                or not eval_set["asset"].lower().endswith(".csv")
                or eval_set["asset"] not in inventory
                or any(control.kind in ("image", "audio") for control in inputs)
            ):
                raise ValueError
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise PipelineError("Invalid pipeline bindings or missing files in the bundle manifest.") from error


def read_manifest(bundle, *, max_bytes=BUNDLE_LIMIT):
    """Check file hashes and return the manifest. Source and models are only read as bytes."""
    try:
        with open_bundle(bundle, max_bytes) as archive:
            return _verify(archive, max_bytes=max_bytes)
    except PipelineError:
        raise
    except (OSError, BadZipFile, ValueError, OverflowError, RuntimeError, zlib.error) as error:
        raise PipelineError("Could not read the Aether bundle. Check its format and JSON metadata.") from error
