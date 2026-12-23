"""Command-line tools for local AetherML app specs."""

import argparse
from contextlib import contextmanager, redirect_stdout
import importlib.util
from importlib.util import find_spec
from itertools import count
import json
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

from . import __version__
from .apk_export import export_standalone_apk
from .bundle import read_manifest
from .compatibility import TARGET, finding, load_contract
from .diff import compare_reports, format_diff_report, load_report_json
from .eval import format_eval_report, load_bundle_spec
from .pipeline import AppSpec
from .preview import DEFAULT_APP_URL, _looks_virtual_ipv4, local_address
from .schema import SpecError
from .targets import check_bundle, check_spec, definition_error, failure_report, preflight

_SPEC_COUNTER = count(1)
_LOADED_SPEC_MODULES: dict[Path, str] = {}
_DEMO_BUNDLE = Path(__file__).resolve().parent / "demo" / "house_price.aether"

_HELP_EPILOG = """\
Start in 15 seconds:
  aether demo                          Serve the built-in house price demo (zero extra installs)

Core workflow:
  aether init [DIR]                    Create a starter train.py + app.py template
  aether init [DIR] --from-model FILE  Auto-wrap an existing .onnx or .tflite model
  aether serve PROJECT                 Check, package, serve over HTTPS, and print a QR code
  aether check PROJECT                 Validate Android compatibility and reference examples
  aether export-apk PROJECT            Build a standalone single-model Android APK
  aether doctor                        Check Python deps, LAN IP, port 8765, and demo bundle

Evaluation & advanced:
  aether eval PROJECT [DATA]           Evaluate against a CSV or media ZIP/folder test set
  aether diff BASE CAND                Compare desktop vs phone evaluation/benchmark JSON
  aether package DEFINITION            Write a portable .aether archive
  aether run DEFINITION --input JSON   Execute an app spec locally on desktop
  aether inspect BUNDLE                Verify checksums and print manifest.json
  aether capabilities                  Print the bundled android_compatibility.json contract
  aether preview / preflight           Legacy PNG-QR and preflight helpers
"""


def _load_spec(definition):
    path = Path(definition).resolve()
    if path.suffix.lower() != ".py" or not path.is_file():
        raise SpecError("Supply a Python file that defines an AppSpec named app (or spec / pipeline).")
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    parent = str(path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    previous = _LOADED_SPEC_MODULES.pop(path, None)
    if previous is not None:
        sys.modules.pop(previous, None)
    module_name = f"_aether_spec_{next(_SPEC_COUNTER)}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise SpecError("Supply a Python file that defines an AppSpec named app (or spec / pipeline).")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        code = compile(path.read_bytes(), str(path), "exec")
        exec(code, module.__dict__)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    for attr in ("app", "spec", "pipeline"):
        candidate = getattr(module, attr, None)
        if isinstance(candidate, AppSpec):
            _LOADED_SPEC_MODULES[path] = module_name
            return candidate
    sys.modules.pop(module_name, None)
    raise SpecError("Define an AppSpec instance named app (or spec / pipeline).")


_load_pipeline = _load_spec


@contextmanager
def _project_bundle(path, target):
    if path.suffix.lower() == ".aether":
        yield path
    elif path.suffix.lower() == ".py":
        with TemporaryDirectory() as directory:
            yield _load_spec(path).package(Path(directory) / "project.aether", target=target)
    else:
        raise SpecError("Supply a .py app spec or a .aether bundle.")


def _compact_value(value, limit=120):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _check(args):
    if (args.device_api is None) != (not args.device_abi):
        return failure_report(args.target, "device.incomplete", "device", "Supply both Android API and ABI.",
                              "Use --device-api and --device-abi together, or omit both for an app-only check.")
    device = {"api": args.device_api, "abis": args.device_abi} if args.device_api is not None else None
    if args.project.suffix.lower() == ".aether":
        return check_bundle(args.project, args.target, device=device)[1]
    try:
        app_spec = _load_spec(args.project)
    except Exception as error:
        return definition_error(args.target, error)
    report = check_spec(app_spec, args.target, device=device)
    if args.static_only or not report["compatible"] or not any(example.expected is not None for example in app_spec.examples):
        return report
    failure_details = []
    try:
        examples = app_spec.check()
        report["examples"] = [{"index": index, "passed": result["passed"], "elapsed_ms": result["elapsed_ms"]}
                              for index, result in enumerate(examples, start=1)]
        for result in examples:
            if not result["passed"]:
                exp = _compact_value(result.get("expected"))
                act = _compact_value(result.get("actual"))
                failure_details.append(f"Example '{result['name']}' mismatch: expected {exp}, got {act}")
        passed = all(result["passed"] for result in examples)
    except (SpecError, OSError, ImportError, ValueError) as error:
        passed = False
        failure_details.append(f"{type(error).__name__}: {error}")
    if not passed:
        report["compatible"] = False
        item = finding(
            "example.desktop_failed",
            "unsupported",
            "examples",
            "A desktop reference example failed.",
            "Run the example locally and correct the expected result, tolerance, or model.",
        )
        if failure_details:
            item["detail"] = " | ".join(failure_details)
        report["findings"].append(item)
    return report


def _print_check(report, as_json):
    if as_json:
        print(json.dumps(report, indent=2))
        return
    print(f"Android compatibility {report['target'] or 'unknown target'}")
    if report["runtime"]:
        runtime = report["runtime"]
        print(f"Runtime {runtime['id']} {runtime['version']}. {runtime['reason']}")
    for item in report["findings"]:
        print(f"[{item['status']}] {item['component']} ({item['code']}). {item['message']}")
        if item["required"] not in (None, "") or item["available"] is not None:
            print(f"  Required {item['required'] or 'any installed version'}. Available {item['available']}.")
        if item["suggestion"]:
            print(f"  {item['suggestion']}")
        if item.get("detail"):
            print(f"  Detail: {item['detail']}")
    if "examples" in report:
        print(f"Desktop reference examples passed {sum(item['passed'] for item in report['examples'])}/{len(report['examples'])}.")
    print("Compatibility result is " + ("supported." if report["compatible"] else "unsupported."))


def _run_doctor():
    checks = []
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    checks.append({"name": "python", "status": "ok" if sys.version_info >= (3, 11) else "fail", "detail": py_ver})
    checks.append({"name": "aether-mobile", "status": "ok", "detail": __version__})

    for label, mod, hint in (
        ("numpy", "numpy", "pip install aether-mobile"),
        ("qrcode", "qrcode", "pip install aether-mobile"),
        ("cryptography", "cryptography", "pip install aether-mobile"),
    ):
        ok = find_spec(mod) is not None
        checks.append({"name": label, "status": "ok" if ok else "fail", "detail": "installed" if ok else f"missing ({hint})"})

    for label, mod, hint in (
        ("onnxruntime", "onnxruntime", 'pip install "aether-mobile[onnx]"'),
        ("scikit-learn", "sklearn", 'pip install "aether-mobile[sklearn]"'),
        ("skl2onnx", "skl2onnx", 'pip install "aether-mobile[sklearn]"'),
        ("torch", "torch", "pip install torch"),
    ):
        ok = find_spec(mod) is not None
        checks.append({"name": label, "status": "ok" if ok else "optional", "detail": "installed" if ok else f"not installed ({hint})"})

    has_litert = find_spec("ai_edge_litert") is not None
    has_tf = find_spec("tensorflow") is not None
    litert_detail = "ai-edge-litert" if has_litert else ("tensorflow" if has_tf else "not installed (pip install ai-edge-litert)")
    checks.append({"name": "litert", "status": "ok" if (has_litert or has_tf) else "optional", "detail": litert_detail})

    demo_ok = _DEMO_BUNDLE.is_file()
    checks.append({
        "name": "demo_bundle",
        "status": "ok" if demo_ok else "warn",
        "detail": f"{_DEMO_BUNDLE.name} ({_DEMO_BUNDLE.stat().st_size} bytes)" if demo_ok else "missing built-in demo bundle",
    })

    lan_ip = None
    lan_warn = None
    try:
        ip = local_address(None)
        lan_ip = str(ip)
        if _looks_virtual_ipv4(ip):
            lan_warn = "looks like a virtual/VPN adapter; pass --host <wifi-ip> if your phone cannot reach it"
        checks.append({
            "name": "lan_ip",
            "status": "warn" if lan_warn else "ok",
            "detail": f"{lan_ip} ({lan_warn})" if lan_warn else lan_ip,
        })
    except (OSError, SpecError) as error:
        checks.append({"name": "lan_ip", "status": "warn", "detail": f"unavailable ({error})"})

    port = 8765
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("0.0.0.0", port))
        checks.append({"name": "port_8765", "status": "ok", "detail": "available"})
    except OSError as error:
        checks.append({"name": "port_8765", "status": "warn", "detail": f"busy ({error}); pass --port 0 to auto-pick"})

    ok_overall = not any(c["status"] == "fail" for c in checks)
    return {
        "ok": ok_overall,
        "python": py_ver,
        "version": __version__,
        "lan_ip": lan_ip,
        "demo_available": demo_ok,
        "checks": checks,
    }


def _print_doctor(report):
    print(f"AetherML Doctor (v{report['version']})")
    tag_map = {"ok": "[ok]", "optional": "[--]", "warn": "[!!]", "fail": "[XX]"}
    for item in report["checks"]:
        print(f"  {tag_map.get(item['status'], '[??]')} {item['name']:<14} {item['detail']}")
    print("\nTry: aether demo   (zero extra installs)")


def _resolve_app_url(args):
    if getattr(args, "raw_qr", False):
        return None
    val = getattr(args, "app_url", None)
    return val if val else None


def _print_human_error(error):
    print(f"Error: {error}", file=sys.stderr)
    if isinstance(error, SpecError) and error.report:
        unsupported = [f for f in error.report.get("findings", []) if f.get("status") == "unsupported"]
        for item in unsupported[:3]:
            if item.get("detail"):
                print(f"  Detail: {item['detail']}", file=sys.stderr)
            if item.get("suggestion"):
                print(f"  Hint: {item['suggestion']}", file=sys.stderr)
    msg = str(error).lower()
    if "onnxruntime" in msg and "pip install" not in msg:
        print('  Hint: pip install "aether-mobile[onnx]"', file=sys.stderr)
    elif "skl2onnx" in msg and "pip install" not in msg:
        print('  Hint: pip install "aether-mobile[sklearn]"', file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="aether",
        description=__doc__,
        epilog=_HELP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    subcommands = parser.add_subparsers(dest="command", required=False)

    demo_cmd = subcommands.add_parser("demo", help="Serve the built-in house price demo model over QR (zero extra installs).")
    demo_cmd.add_argument("--target", default=TARGET, help=f"Installed app target. Defaults to {TARGET}.")
    demo_cmd.add_argument("--host", help="Laptop IPv4 address. Defaults to the active private interface.")
    demo_cmd.add_argument("--port", type=int, default=8765)
    demo_cmd.add_argument("--seconds", type=int, default=300)
    demo_cmd.add_argument("--qr-dir", type=Path, default=None, help="Optional directory to save PNG QR files.")
    demo_cmd.add_argument(
        "--app-url",
        default=os.environ.get("AETHER_APP_URL", DEFAULT_APP_URL),
        help="HTTPS landing/handoff URL for phone cameras (defaults to open.html).",
    )
    demo_cmd.add_argument("--raw-qr", action="store_true", help="Emit a raw aether://import QR without the open.html handoff URL.")
    demo_cmd.add_argument("--no-terminal-qr", action="store_true", help="Do not print the QR code to stdout.")

    doctor_cmd = subcommands.add_parser("doctor", help="Check Python environment, optional ML packages, LAN IP, and port 8765.")
    doctor_cmd.add_argument("--json", action="store_true", help="Print diagnostics as JSON.")

    package = subcommands.add_parser("package", help="Build a .aether bundle from an app spec.")
    package.add_argument("definition", type=Path)
    package.add_argument("-o", "--output", type=Path)
    package.add_argument("--target", default=TARGET, help=f"App target. Use desktop for an explicit legacy archive. Defaults to {TARGET}.")
    run = subcommands.add_parser("run", help="Run an app spec on this computer.")
    run.add_argument("definition", type=Path)
    run.add_argument("--input", type=Path, required=True, help="JSON file with input values.")
    check = subcommands.add_parser("check", help="Check Android compatibility and desktop reference examples.",
                                   description="Checks declared requirements. Import inspection cannot prove dynamic Python or native code will run on a phone.")
    check.add_argument("project", type=Path)
    check.add_argument("--target", default=TARGET)
    check.add_argument("--json", action="store_true", help="Print a versioned compatibility report.")
    check.add_argument("--static-only", action="store_true",
                       help="Skip desktop examples. Loading a .py definition executes its top-level Python. "
                            "Use a .aether bundle to inspect a project as data.")
    check.add_argument("--device-api", type=int, choices=range(1, 1000), metavar="LEVEL")
    check.add_argument("--device-abi", action="append")
    subcommands.add_parser("capabilities", help="Print the current Android compatibility registry as JSON.")
    inspect = subcommands.add_parser("inspect", help="Verify a bundle and show its manifest.")
    inspect.add_argument("bundle", type=Path)
    target_check = subcommands.add_parser("preflight", help="Check a project against an Android app release.")
    target_check.add_argument("project", type=Path)
    target_check.add_argument("--target", default=TARGET, help=f"Installed app target. Defaults to {TARGET}.")
    preview = subcommands.add_parser("preview", help="Package or serve an Android-compatible project by QR.")
    preview.add_argument("project", type=Path)
    preview.add_argument("--target", default=TARGET, help=f"Installed app target. Defaults to {TARGET}.")
    preview.add_argument("--host", help="Laptop IPv4 address. Defaults to the active private interface.")
    preview.add_argument("--port", type=int, default=8765)
    preview.add_argument("--qr-dir", type=Path, default=Path("."))
    preview.add_argument("--seconds", type=int, default=300)
    preview.add_argument("--install-url", help="HTTPS app installation page for the separate install QR.")
    preview.add_argument("--app-url", help="Optional HTTPS handoff page URL for first-time app download before opening AetherML.")
    preview.add_argument("--raw-qr", action="store_true", help="Emit a raw aether://import QR without a handoff URL.")
    preview.add_argument("--terminal-qr", action="store_true", help="Render the QR code in the terminal as well.")
    serve_cmd = subcommands.add_parser("serve", help="Check, package, serve, and print the QR in the terminal.")
    serve_cmd.add_argument("project", type=Path)
    serve_cmd.add_argument("--target", default=TARGET, help=f"Installed app target. Defaults to {TARGET}.")
    serve_cmd.add_argument("--host", help="Laptop IPv4 address. Defaults to the active private interface.")
    serve_cmd.add_argument("--port", type=int, default=8765)
    serve_cmd.add_argument("--seconds", type=int, default=300)
    serve_cmd.add_argument("--qr-dir", type=Path, default=None, help="Optional directory to save PNG QR files.")
    serve_cmd.add_argument(
        "--app-url",
        default=os.environ.get("AETHER_APP_URL", DEFAULT_APP_URL),
        help="HTTPS landing/handoff URL for phone cameras (defaults to open.html; pass --raw-qr for offline LAN QR).",
    )
    serve_cmd.add_argument("--raw-qr", action="store_true", help="Emit a raw aether://import QR without the open.html handoff URL.")
    serve_cmd.add_argument("--install-url", help="Optional HTTPS app installation page when --qr-dir is set.")
    serve_cmd.add_argument("--no-terminal-qr", action="store_true", help="Do not print the QR code to stdout.")
    serve_cmd.add_argument("--watch", action="store_true", help="Rebuild and reprint the QR when files change.")
    init_cmd = subcommands.add_parser("init", help="Create a starter project template or wrap an existing .onnx/.tflite model.")
    init_cmd.add_argument("directory", nargs="?", type=Path, default=Path("."), help="Target folder (defaults to current directory).")
    init_cmd.add_argument("--runtime", choices=("onnx", "litert"), default="onnx", help="Target mobile runtime.")
    init_cmd.add_argument("--kind", choices=("tabular", "image"), default="tabular", help="Starter app spec template kind.")
    init_cmd.add_argument("--from-model", type=Path, default=None, help="Inspect an existing .onnx or .tflite model and auto-generate app.py.")
    init_cmd.add_argument("--force", action="store_true", help="Overwrite existing template files.")
    eval_cmd = subcommands.add_parser("eval", help="Evaluate an app spec or .aether bundle against a test dataset.")
    eval_cmd.add_argument("definition", type=Path, help="Python AppSpec (.py) or packaged .aether bundle.")
    eval_cmd.add_argument(
        "data", nargs="?", type=Path, default=None,
        help="Optional CSV, folder, or media ZIP test dataset (defaults to eval_set on AppSpec).",
    )
    eval_cmd.add_argument(
        "--target", action="append", default=None,
        help="Map expected CSV column name (e.g. --target price or --target out_name=price).",
    )
    eval_cmd.add_argument("--json", action="store_true", help="Print full evaluation metrics as JSON.")
    eval_cmd.add_argument("-o", "--output", type=Path, default=None, help="Optional path to write evaluation JSON report.")
    diff_cmd = subcommands.add_parser(
        "diff", aliases=["compare"], help="Compare two AetherML evaluation, benchmark, or run JSON reports.",
    )
    diff_cmd.add_argument("baseline", type=Path, help="Baseline report JSON (e.g. desktop aether eval -o).")
    diff_cmd.add_argument("candidate", type=Path, help="Candidate report JSON (e.g. exported Android run JSON).")
    diff_cmd.add_argument("--baseline-label", default=None, help="Optional display label for baseline report.")
    diff_cmd.add_argument("--candidate-label", default=None, help="Optional display label for candidate report.")
    diff_cmd.add_argument("--json", action="store_true", help="Print comparison metrics as JSON.")
    diff_cmd.add_argument("-o", "--output", type=Path, default=None, help="Optional path to write comparison JSON report.")
    export_apk_cmd = subcommands.add_parser(
        "export-apk", help="Build a standalone single-model Android APK from an app spec or .aether bundle.",
    )
    export_apk_cmd.add_argument("project", type=Path, help="Python AppSpec (.py) or packaged .aether bundle.")
    export_apk_cmd.add_argument("-o", "--output", type=Path, default=None, help="Output .apk path.")
    export_apk_cmd.add_argument("--name", default=None, help="Android launcher app name (defaults to project name).")
    export_apk_cmd.add_argument("--app-id", default=None, help="Android applicationId (defaults to dev.aether.app.<id>).")
    export_apk_cmd.add_argument("--template", type=Path, default=None, help="Base AetherML.apk path (auto-downloaded if omitted).")
    export_apk_cmd.add_argument("--target", default=TARGET, help=f"Installed app target. Defaults to {TARGET}.")
    export_apk_cmd.add_argument("--dev-tools", action="store_true", help="Keep Benchmark and Evaluate test set buttons visible.")
    export_apk_cmd.add_argument("--icon", type=Path, default=None, help="Optional PNG/JPEG/WebP image to replace the standalone launcher & header icon.")
    export_apk_cmd.add_argument("--accent-color", default=None, help="Optional 6-digit hex accent color for the standalone app theme (e.g. #0F766E).")
    export_apk_cmd.add_argument("--key", type=Path, default=None, help="PEM EC signing private key path.")
    export_apk_cmd.add_argument("--cert", type=Path, default=None, help="PEM signing X.509 certificate path.")
    export_apk_cmd.add_argument("--json", action="store_true", help="Print export metadata as JSON.")

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        if args.command == "capabilities":
            print(json.dumps(load_contract(), indent=2))
            return 0
        if args.command == "doctor":
            report = _run_doctor()
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                _print_doctor(report)
            return 0 if report["ok"] else 1
        if args.command == "demo":
            if not _DEMO_BUNDLE.is_file():
                raise SpecError("Built-in demo bundle is missing from this installation.")
            from .preview import serve

            print("AetherML Demo: serving built-in house_price.aether (ONNX, 14 inputs, offline-ready).")
            serve(
                _DEMO_BUNDLE,
                args.host,
                args.port,
                args.qr_dir,
                args.seconds,
                None,
                args.target,
                terminal_qr=not args.no_terminal_qr,
                app_url=_resolve_app_url(args),
            )
            return 0
        if args.command == "init":
            from .scaffold import check_template_dependencies, init_from_model, init_project

            if args.from_model is not None:
                result = init_from_model(args.directory, args.from_model, force=args.force)
                for path in result["created"]:
                    print(path)
                print(f"\nDetected: {result['runtime']} ({result['summary']})")
                if result["example_verified"]:
                    print("Added a verified Example('sample', ...) to app.py.")
                target_str = str(args.directory)
                print("\nNext steps:")
                if target_str != ".":
                    print(f"  cd {target_str}")
                print("  aether check app.py")
                print("  aether serve app.py")
                return 0
            created = init_project(args.directory, runtime=args.runtime, kind=args.kind, force=args.force)
            for path in created:
                print(path)
            missing = check_template_dependencies(runtime=args.runtime, kind=args.kind)
            if missing:
                print("\nMissing optional packages for this template:")
                for pkg, cmd in missing:
                    print(f"  - {pkg}: {cmd}")
            target_str = str(args.directory)
            print("\nNext steps:")
            if target_str != ".":
                print(f"  cd {target_str}")
            print("  python train.py")
            print("  aether check app.py")
            print("  aether serve app.py")
            return 0
        if args.command == "check":
            if args.json:
                with redirect_stdout(sys.stderr):
                    report = _check(args)
            else:
                report = _check(args)
            _print_check(report, args.json)
            return int(not report["compatible"])
        if args.command == "inspect":
            print(json.dumps(read_manifest(args.bundle), indent=2))
            return 0
        if args.command == "serve" and args.watch:
            from .preview import serve_watch

            serve_watch(
                args.project,
                _load_spec,
                args.host,
                args.port,
                args.qr_dir,
                args.seconds,
                args.install_url,
                args.target,
                terminal_qr=not args.no_terminal_qr,
                app_url=_resolve_app_url(args),
            )
            return 0
        if args.command in ("preflight", "preview", "serve"):
            with _project_bundle(args.project, args.target) as bundle:
                if args.command == "preflight":
                    _, report = preflight(bundle, args.target)
                    print(json.dumps(report, indent=2))
                elif args.command == "preview":
                    from .preview import serve

                    serve(
                        bundle,
                        args.host,
                        args.port,
                        args.qr_dir,
                        args.seconds,
                        args.install_url,
                        args.target,
                        terminal_qr=args.terminal_qr,
                        app_url=_resolve_app_url(args),
                    )
                else:
                    from .preview import serve

                    serve(
                        bundle,
                        args.host,
                        args.port,
                        args.qr_dir,
                        args.seconds,
                        args.install_url,
                        args.target,
                        terminal_qr=not args.no_terminal_qr,
                        app_url=_resolve_app_url(args),
                    )
            return 0
        if args.command == "diff" or args.command == "compare":
            base_json = load_report_json(args.baseline)
            cand_json = load_report_json(args.candidate)
            report = compare_reports(
                base_json,
                cand_json,
                baseline_label=args.baseline_label or args.baseline.name,
                candidate_label=args.candidate_label or args.candidate.name,
            )
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(json.dumps(report, indent=2, allow_nan=False) if args.json else format_diff_report(report))
            return 0
        if args.command == "export-apk":
            with _project_bundle(args.project, args.target) as bundle:
                summary = export_standalone_apk(
                    bundle,
                    args.output,
                    app_name=args.name,
                    app_id=args.app_id,
                    template_apk=args.template,
                    show_dev_tools=args.dev_tools,
                    icon_path=args.icon,
                    accent_color=args.accent_color,
                    key_path=args.key,
                    cert_path=args.cert,
                    target=args.target,
                )
            if args.json:
                print(json.dumps(summary, indent=2))
            else:
                mb = summary["size_bytes"] / (1024 * 1024)
                print(f"Exported standalone APK: {summary['output']} ({mb:.1f} MB)")
                print(f"App name: {summary['app_name']} | Package ID: {summary['app_id']} | Runtime: {summary['runtime']}")
                if summary.get("accent_color"):
                    print(f"Accent color: {summary['accent_color']}")
                if summary.get("custom_icon"):
                    replaced = summary.get("launcher_icons_replaced", 0)
                    print(f"Custom icon embedded ({replaced} launcher icon assets updated)")
                    if replaced == 0:
                        print(
                            "Warning: this template APK did not contain replaceable raster launcher icon paths "
                            "(use a newer AetherML template APK for home-screen launcher replacement).",
                            file=sys.stderr,
                        )
            return 0
        if args.command == "eval":
            targets = None
            if args.target:
                if any("=" in item for item in args.target):
                    targets = {}
                    for item in args.target:
                        if "=" not in item:
                            raise SpecError(f"Mix of plain and key=col --target flags is not supported ({item!r}).")
                        out_name, csv_col = item.split("=", 1)
                        targets[out_name.strip()] = csv_col.strip()
                elif len(args.target) == 1:
                    targets = args.target[0].strip()
                else:
                    raise SpecError("Use --target out_name=col_name when mapping multiple target columns.")
            suffix = args.definition.suffix.lower()
            if suffix == ".aether":
                with TemporaryDirectory() as directory:
                    bundle_spec = load_bundle_spec(args.definition, directory)
                    report = bundle_spec.evaluate(args.data, targets=targets)
            else:
                report = _load_spec(args.definition).evaluate(args.data, targets=targets)
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(json.dumps(report, indent=2, allow_nan=False) if args.json else format_eval_report(report))
            return 0 if report["rows_evaluated"] > 0 else 1
        app_spec = _load_spec(args.definition)
        if args.command == "package":
            destination = args.output or args.definition.with_suffix(".aether")
            print(app_spec.package(destination, target=None if args.target == "desktop" else args.target))
        else:
            inputs = json.loads(args.input.read_text(encoding="utf-8-sig"))
            print(json.dumps(app_spec.run(inputs), indent=2))
    except BrokenPipeError:
        return 0
    except (SpecError, OSError, ImportError, json.JSONDecodeError, SyntaxError) as error:
        if getattr(args, "json", False):
            response = {"error": str(error)}
            if isinstance(error, SpecError) and error.events:
                response["events"] = error.events
            if isinstance(error, SpecError) and error.report:
                response["compatibility"] = error.report
            print(json.dumps(response), file=sys.stderr)
        else:
            _print_human_error(error)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
