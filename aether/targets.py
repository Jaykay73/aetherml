"""SDK entry points for compatibility checking definitions and verified bundles."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile
import zlib

from .android_profile import BUNDLE_LIMIT, MANIFEST_LIMIT, content_fingerprint
from .bundle import _verify, _verify_references, open_bundle, verify_model_headers
from .compatibility import MOBILE_BUNDLE_SCHEMA, TARGET, assess, finding, load_contract, report_for
from .schema import SpecError


def failure_report(target, code, component, message, suggestion):
    report = report_for(load_contract())
    report["target"] = target if target == TARGET else None
    report["findings"].append(finding(code, "unsupported", component, message, suggestion))
    return report


def _format_error_detail(error):
    if isinstance(error, SyntaxError):
        loc = Path(error.filename).name if error.filename else "<string>"
        line = f" line {error.lineno}" if error.lineno is not None else ""
        msg = error.msg or str(error)
        return f"SyntaxError: {loc}{line}: {msg}"
    message = str(error).strip()
    return f"{type(error).__name__}: {message}" if message else type(error).__name__


def definition_error(target, error):
    if isinstance(error, SpecError) and error.compatibility_code:
        report = failure_report(
            target, error.compatibility_code, "pipeline", str(error),
            "Use a valid .onnx or .tflite model and operations listed by aether capabilities.",
        )
    else:
        report = failure_report(
            target, "project.invalid", "project",
            "The project definition or assets could not be verified.",
            "Check desktop imports, model files, bindings, examples, and the project root.",
        )
    report["findings"][0]["detail"] = _format_error_detail(error)
    return report


def _unsupported_target(target):
    return failure_report(
        target, "target.unknown", "target",
        "The requested Android app target is unknown.",
        f"Use {TARGET} or install the SDK for your app release.",
    )


def require_supported(report):
    if not report["compatible"]:
        first = next(item for item in report["findings"] if item["status"] == "unsupported")
        raise SpecError(f"{first['code']}. {first['message']} {first['suggestion'] or ''}".strip(), report=report)


def check_manifest(manifest, target=TARGET, *, declarations=None, device=None):
    if target != TARGET:
        return _unsupported_target(target), None
    contract = load_contract()
    report, plan = assess(manifest, contract, declarations=declarations, device=device)
    if plan is not None:
        report["supported"] = contract["runtimes"][plan["runtime"]["id"]]["summary"]
        report["content_sha256"] = content_fingerprint(manifest)
    return report, plan


def check_spec(spec, target=TARGET, *, device=None):
    if target != TARGET:
        return _unsupported_target(target)
    try:
        with spec._lock, TemporaryDirectory() as directory:
            manifest, files = spec._bundle_contents(Path(directory), assess_runtime=True)
            manifest["files"] = []
            total = 0
            for name, path in sorted(files.items()):
                if path.stat().st_size > BUNDLE_LIMIT - total:
                    return failure_report(
                        target, "bundle.assets_too_large", "bundle",
                        "The expanded project exceeds the Android storage limit.",
                        "Reduce the bundled files and check again.",
                    )
                with path.open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                    size = handle.tell()
                total += size
                manifest["files"].append({"path": name, "sha256": digest, "bytes": size})
            manifest["schema_version"] = MOBILE_BUNDLE_SCHEMA
            report, plan = check_manifest(manifest, target, declarations=spec.mobile_requirements, device=device)
            if plan is not None:
                verify_model_headers(manifest, lambda name: files[name].open("rb"))
                payload = {**manifest, "schema_version": MOBILE_BUNDLE_SCHEMA, "compatibility": plan}
                if len(json.dumps(payload, indent=2, allow_nan=False).encode("utf-8")) > MANIFEST_LIMIT:
                    report["compatible"] = False
                    report["findings"].append(finding(
                        "bundle.manifest_too_large", "unsupported", "bundle",
                        "The project exceeds the Android manifest size limit.",
                        "Reduce the number of examples or model parameters.",
                    ))
            return report
    except (OSError, ImportError, ValueError, TypeError) as error:
        return definition_error(target, error)


check_pipeline = check_spec


def check_bundle(bundle, target=TARGET, *, device=None):
    if target != TARGET:
        return None, _unsupported_target(target)
    try:
        with open_bundle(bundle, BUNDLE_LIMIT) as archive:
            manifest = _verify(archive, verify_project=False)
            report, plan = check_manifest(manifest, target, device=device)
            if plan is not None:
                try:
                    _verify_references(manifest, {file["path"] for file in manifest["files"]})
                except SpecError:
                    report["compatible"] = False
                    report["findings"].append(finding(
                        "bundle.invalid_project", "unsupported", "bundle",
                        "The bundle's project metadata, bindings, or examples are invalid.",
                        "Correct the definition and repackage for this release.",
                    ))
                try:
                    verify_model_headers(manifest, archive.open)
                except SpecError as error:
                    report["compatible"] = False
                    report["findings"].append(finding(
                        "model.invalid_file", "unsupported", "model", str(error),
                        "Export a valid .onnx or .tflite model.",
                    ))
    except (OSError, BadZipFile, KeyError, ValueError, OverflowError, RuntimeError, zlib.error):
        return None, failure_report(
            target, "bundle.invalid", "bundle",
            "The bundle failed its schema, size, or integrity checks.",
            "Repackage the project for this app release.",
        )
    return manifest, report


def preflight(bundle, target=TARGET):
    manifest, report = check_bundle(bundle, target)
    require_supported(report)
    report["project"] = manifest["project"]
    report["execution"] = manifest["execution"]
    return manifest, report
