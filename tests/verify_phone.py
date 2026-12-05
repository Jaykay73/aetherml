"""End-to-end physical Android device verification for AetherML (ONNX + LiteRT)."""

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import re
import sqlite3
from statistics import median
import subprocess
import sys
import time
from uuid import uuid4
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from aether import read_manifest
from aether.android_profile import content_fingerprint
from aether.preview import local_address
from examples.delivery_time import expected as delivery_expected


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".work" / "phone"
PACKAGE = "dev.aether.mobile"
DEFAULT_APK = ROOT / "android/build/outputs/apk/debug/AetherML-debug.apk"
EXAMPLES = (
    ("delivery", ROOT / "examples/delivery_time.py"),
    ("customer_tier", ROOT / "examples/customer_tier_onnx.py"),
    ("shapes_onnx", ROOT / "examples/shapes_onnx.py"),
    ("shapes_litert", ROOT / "examples/shapes_litert.py"),
)


class Phone:
    def __init__(self, executable):
        self.executable = executable
        self.files = []
        self.dump = f"/data/local/tmp/aether-check-{uuid4().hex}.xml"

    def adb(self, *arguments):
        result = subprocess.run(
            [self.executable, *arguments], capture_output=True, timeout=45, check=False,
        )
        output = result.stdout.decode("utf-8", errors="replace").strip()
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf-8", errors="replace").strip() or output)
        return output

    def nodes(self):
        self.adb("shell", "uiautomator", "dump", self.dump)
        return list(ET.fromstring(self.adb("exec-out", "cat", self.dump)).iter("node"))

    def screen(self):
        return [item.get("text", "") for item in self.nodes()
                if item.get("package") == PACKAGE and item.get("text")]

    def tap(self, item):
        if item is None:
            raise RuntimeError("The expected Android control was unavailable.")
        x, y, right, bottom = map(int, re.findall(r"\d+", item.get("bounds")))
        self.adb("shell", "input", "tap", str((x + right) // 2), str((y + bottom) // 2))
        time.sleep(0.65)

    def find(self, label, *, attribute="text", package=PACKAGE):
        return next((node for node in self.nodes()
                     if node.get(attribute, "").casefold() == label.casefold()
                     and (package is None or node.get("package") == package)), None)

    def scroll(self, towards_bottom):
        view = next(node for node in self.nodes() if node.get("class") == "android.widget.ScrollView")
        left, top, right, bottom = map(int, re.findall(r"\d+", view.get("bounds")))
        upper, lower = top + (bottom - top) // 4, bottom - (bottom - top) // 4
        start, end = (lower, upper) if towards_bottom else (upper, lower)
        middle = (left + right) // 2
        self.adb("shell", "input", "swipe", str(middle), str(start), str(middle), str(end), "400")

    def locate(self, label, attribute="text", towards_bottom=True):
        item = self.find(label, attribute=attribute)
        for direction in (towards_bottom, not towards_bottom):
            for _ in range(5):
                if item is not None:
                    return item
                self.scroll(direction)
                item = self.find(label, attribute=attribute)
        if item is None:
            raise RuntimeError(f"Could not find the AetherML control {label!r}.")
        return item

    def tap_app(self, label):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            item = next((item for item in self.nodes()
                         if item.get("package") == PACKAGE and item.get("enabled") == "true"
                         and item.get("text", "").lower() == label.lower()), None)
            if item is not None:
                self.tap(item)
                return
            time.sleep(0.2)
        raise RuntimeError(f"The AetherML control {label!r} is unavailable.")

    def open(self):
        self.adb("shell", "am", "force-stop", PACKAGE)
        self.adb("shell", "am", "start", "-W", "-n", PACKAGE + "/.MainActivity")

    def library(self):
        return json.loads(self.adb("shell", "run-as", PACKAGE, "cat", "files/projects/index.json"))

    def network(self):
        settings = self.adb("shell", "settings", "get", "global", "airplane_mode_on")
        wifi = self.adb("shell", "cmd", "wifi", "status").splitlines()[0]
        active = next((line.strip() for line in self.adb("shell", "dumpsys", "connectivity").splitlines()
                       if line.strip().startswith("Active default network:")), "")
        return settings, wifi, active

    def put_image(self, path):
        filename = f"Aether-check-{uuid4().hex[:10]}.png"
        target = "/sdcard/Pictures/" + filename
        self.adb("push", str(path), target)
        self.files.append(target)
        self.adb("shell", "am", "broadcast", "-a", "android.intent.action.MEDIA_SCANNER_SCAN_FILE",
                 "-d", "file://" + target)
        return filename

    def pick(self, filename):
        def find_item(items, label):
            return next((item for item in items
                         if label in item.get("text", "") or label in item.get("content-desc", "")), None)

        items = self.nodes()
        image = find_item(items, filename)
        if image is None:
            self.tap(find_item(items, "Show roots"))
            roots = [item for item in self.nodes() if item.get("text") == "Images"]
            self.tap(roots[-1] if roots else None)
            items = self.nodes()
            image = find_item(items, filename)
            if image is None:
                self.tap(next((item for item in items if item.get("text") == "Pictures"), None))
                image = find_item(self.nodes(), filename)
        self.tap(image)

    def export(self):
        self.tap(self.locate("Save result as JSON"))
        show_roots = self.find("Show roots", attribute="content-desc", package=None)
        if show_roots is not None:
            self.tap(show_roots)
            self.tap(self.find("Downloads", package=None))
        filename = next(node.get("text") for node in self.nodes()
                        if node.get("class") == "android.widget.EditText"
                        and node.get("text", "").startswith("aether-run-"))
        assert re.fullmatch(r"aether-run-[\da-f]{8}\.json", filename), filename
        self.tap(self.find("Save", package=None))
        visible = self.wait_for(("Run result saved.", "Could not save"), 25)
        assert "Run result saved." in visible, visible
        target = "/sdcard/Download/" + filename
        local = WORK / filename
        self.adb("pull", target, str(local))
        self.adb("shell", "rm", "-f", target)
        return local

    def wait_for(self, texts, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            own = self.screen()
            if any(term in item for item in own for term in texts):
                return own
            time.sleep(3)
        raise RuntimeError("The expected AetherML status did not appear.")

    def cleanup(self):
        for file in self.files:
            self.adb("shell", "rm", "-f", file)
            self.adb("shell", "am", "broadcast", "-a", "android.intent.action.MEDIA_SCANNER_SCAN_FILE",
                     "-d", "file://" + file)
        self.adb("shell", "rm", "-f", self.dump)


@contextmanager
def airplane_mode(phone):
    previous, wifi, _ = phone.network()
    assert previous in {"0", "1"} and wifi == "Wifi is disabled", "Turn Wi-Fi off before the offline test."
    try:
        if previous == "0":
            phone.adb("shell", "cmd", "connectivity", "airplane-mode", "enable")
        for _ in range(15):
            if phone.network() == ("1", "Wifi is disabled", "Active default network: none"):
                break
            time.sleep(1)
        else:
            raise RuntimeError("The phone still has an active network.")
        yield
        assert phone.network() == ("1", "Wifi is disabled", "Active default network: none")
    finally:
        if previous == "0":
            phone.adb("shell", "cmd", "connectivity", "airplane-mode", "disable")


def latest_run(phone):
    result = subprocess.run(
        [phone.executable, "exec-out", "run-as", PACKAGE, "cat", "databases/aether-runs.db"],
        capture_output=True, check=False, timeout=45,
    )
    if result.returncode != 0 or not result.stdout.startswith(b"SQLite format 3\x00"):
        return None
    with sqlite3.connect(":memory:") as database:
        database.deserialize(result.stdout)
        row = database.execute("SELECT record FROM runs ORDER BY rowid DESC LIMIT 1").fetchone()
    return json.loads(row[0]) if row else None


def record_result(phone, manifest, submit, expected, tolerance=0):
    previous = latest_run(phone)
    submit()
    screen = phone.wait_for(("Prediction complete", "Run failed"), 120)
    current = latest_run(phone)
    if (not current or (previous and current["run_id"] == previous["run_id"])
            or any(current["project"].get(k) != v for k, v in manifest["project"].items())):
        raise RuntimeError("AetherML did not save a new run for the selected project.")
    if "content_sha256" in current["project"]:
        assert current["project"]["content_sha256"] == content_fingerprint(manifest)
    if expected is None:
        assert current["status"] == "failed" and "Run failed" in screen, screen
        return current
    assert "Prediction complete" in screen and current["status"] == "success", screen
    actual = current["outputs"]
    for key, value in expected.items():
        if isinstance(value, list):
            assert all(math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance)
                       for a, b in zip(actual[key], value, strict=True)), actual
        elif type(value) in (int, float):
            assert math.isclose(actual[key], value, rel_tol=tolerance, abs_tol=tolerance), actual
        else:
            assert actual[key] == value, actual
    return current


def example_run(phone, manifest):
    example = manifest["examples"][0]

    def submit():
        phone.tap(phone.locate("Try an example"))
        phone.tap_app(example["name"])

    return record_result(phone, manifest, submit, example["expected"], example["tolerance"])


def form_run(phone, manifest, expected):
    return record_result(phone, manifest, lambda: phone.tap(phone.locate("Run prediction")), expected, tolerance=1e-4)


def select_project(phone, name):
    phone.open()
    phone.tap_app("Projects")
    phone.tap_app(name)
    phone.wait_for((name,), 25)


def package(definition, destination):
    subprocess.run(
        [sys.executable, "-m", "aether", "package", str(definition), "-o", str(destination)],
        cwd=ROOT, timeout=90, check=True, capture_output=True,
    )
    return read_manifest(destination)


@contextmanager
def offline(phone):
    _, wifi, _ = phone.network()
    restore_wifi = wifi == "Wifi is enabled"
    try:
        if restore_wifi:
            phone.adb("shell", "svc", "wifi", "disable")
            for _ in range(15):
                if phone.network()[1] == "Wifi is disabled":
                    break
                time.sleep(1)
        with airplane_mode(phone):
            yield
    finally:
        if restore_wifi:
            phone.adb("shell", "svc", "wifi", "enable")


def timing(record, manifest, state):
    assert record["timing_schema_version"] == 1 and record["timing_state"] == "complete", record
    assert record["model_state"] == state and bool(record["model_loads"]) == (state == "cold"), record
    assert record["runtime"]["id"] == manifest["compatibility"]["runtime"]["id"], record
    assert record["runtime"]["version"] == manifest["compatibility"]["runtime"]["version"], record
    total = record["total_pipeline_ms"]
    assert total > 0 and total <= record["attempt_elapsed_ms"], record
    latest = 0
    assert len(record["step_timings"]) == len(manifest["steps"]), record
    for actual, declared in zip(record["step_timings"], manifest["steps"], strict=True):
        assert actual["step_id"] == declared["name"] and actual["status"] == "success", actual
        assert latest <= actual["start_ms"] <= actual["end_ms"] <= total, actual
        assert actual["duration_ms"] == actual["end_ms"] - actual["start_ms"], actual
        latest = actual["end_ms"]
    for load in record["model_loads"]:
        assert 0 <= load["start_ms"] <= load["end_ms"] <= total, load
    return total


def edit_distance(phone, distance):
    phone.tap(phone.locate("Route distance", "content-desc", towards_bottom=False))
    phone.adb("shell", "input", "keycombination", "KEYCODE_CTRL_LEFT", "KEYCODE_A")
    phone.adb("shell", "input", "text", str(distance))
    phone.adb("shell", "input", "keyevent", "4")


def import_qr(phone, bundle, host="127.0.0.1", usb=True, reject=False, error_message=None,
              preview_command=None, required_runtime=None):
    folder = WORK / ("qr-rejected" if reject else "qr-valid")
    command = [
        *(preview_command or [sys.executable, "-m", "aether", "preview"]), str(bundle),
        "--host", host, "--port", "0", "--qr-dir", str(folder), "--seconds", "550",
    ]
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, text=True) as server:
        port = None
        try:
            if not server.stdout.readline().startswith("Project QR:"):
                raise RuntimeError("Preview did not generate a QR code.")
            listening = server.stdout.readline()
            port = re.search(r":([0-9]+) for", listening).group(1)
            if usb:
                phone.adb("reverse", f"tcp:{port}", f"tcp:{port}")
            qr = phone.put_image(folder / "project-qr.png")
            time.sleep(0.8)
            phone.open()
            own = phone.wait_for(("Projects", "Open QR image"), 25)
            if "Projects" in own:
                phone.tap_app("Projects")
            phone.tap(phone.locate("Open QR image"))
            try:
                phone.pick(qr)
            except RuntimeError:
                time.sleep(2)
                phone.adb("shell", "input", "keyevent", "4")
                phone.tap(phone.locate("Open QR image"))
                phone.pick(qr)
            version = read_manifest(bundle)["project"]["version"]
            confirmation = phone.wait_for((
                "Download version " + version,
                "Could not read an Aether project QR",
                "This isn't a valid Aether project QR",
            ), 20)
            assert any("Download version " + version in text for text in confirmation), confirmation
            if required_runtime:
                assert any(f"Required runtime {required_runtime}" in text for text in confirmation), confirmation
            phone.tap_app("Download")
            expected = error_message or ("failed a reference example" if reject else "Project ready for offline testing.")
            visible = phone.wait_for((expected, "Could not", "The project link is unavailable"), 300)
            if not any(expected in item for item in visible):
                raise RuntimeError("The app did not reach the expected import result. " + " | ".join(visible))
            if server.wait(timeout=8) != 0:
                raise RuntimeError("The preview server could not complete the download.")
            return visible
        finally:
            if usb and port is not None:
                phone.adb("reverse", "--remove", f"tcp:{port}")
            if server.poll() is None:
                server.terminate()


def check_incompatible_import(phone, bundle):
    path = WORK / "missing-capability.aether"
    manifest = read_manifest(bundle)
    manifest["project"]["version"] = "missing-capability-check"
    manifest["compatibility"]["declarations"]["capabilities"].append("missing-fixture-plugin>=1")
    with ZipFile(bundle) as src, ZipFile(path, "w") as dst:
        for entry in src.infolist():
            if entry.filename == "manifest.json":
                continue
            dst.writestr(entry, src.read(entry))
        dst.writestr("manifest.json", json.dumps(manifest, allow_nan=False))
    test_preview = [sys.executable, "-c", "\n".join((
        "import sys",
        "import aether.preview",
        "from aether.bundle import read_manifest",
        "from aether.cli import main",
        "aether.preview.preflight = lambda bundle, target: (read_manifest(bundle), {})",
        "raise SystemExit(main(['preview', *sys.argv[1:]]))",
    ))]
    previous = phone.library()
    import_qr(phone, path, "127.0.0.1", True, reject=True, error_message="capability.missing", preview_command=test_preview)
    assert phone.library() == previous


def bad_example_bundle(bundle_path):
    bad_path = WORK / "wrong-reference.aether"
    manifest = read_manifest(bundle_path)
    manifest["project"]["version"] = "wrong-ref-check"
    manifest["examples"][0]["expected"]["estimated_minutes"] = -99999.0
    with ZipFile(bundle_path) as src, ZipFile(bad_path, "w") as dst:
        for entry in src.infolist():
            if entry.filename == "manifest.json":
                continue
            dst.writestr(entry, src.read(entry))
        dst.writestr("manifest.json", json.dumps(manifest, allow_nan=False))
    return bad_path


def verify(adb_path, apk_path, clean_uninstall=True):
    WORK.mkdir(parents=True, exist_ok=True)
    phone = Phone(adb_path)
    if phone.adb("get-state") != "device":
        raise RuntimeError("Connect and authorize a physical Android phone over ADB first.")

    if clean_uninstall:
        subprocess.run([adb_path, "uninstall", PACKAGE], capture_output=True, check=False)

    print(phone.adb("install", "-r", str(apk_path)), flush=True)
    report = {"apk_bytes": Path(apk_path).stat().st_size, "projects": {}, "completed": False}

    def save_report():
        (WORK / "phone-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    host = str(local_address("127.0.0.1"))
    try:
        phone.open()
        phone.wait_for(("Aether",), 25)
        manifests = {}
        for key, definition in EXAMPLES:
            bundle = WORK / f"{key}.aether"
            manifest = package(definition, bundle)
            runtime = manifest["compatibility"]["runtime"]
            print(f"QR-importing {key} ({runtime['id']} {runtime['version']})...", flush=True)
            import_qr(phone, bundle, host, True, required_runtime=f"{runtime['id']} {runtime['version']}")
            run = example_run(phone, manifest)
            report["device"] = run["device"]
            report["projects"][key] = {
                "runtime": runtime["id"],
                "first_import_ms": timing(run, manifest, "cold"),
                "content_sha256": content_fingerprint(manifest),
            }
            manifests[key] = manifest
            save_report()

        delivery_bundle = WORK / "delivery.aether"
        library_before = phone.library()
        check_incompatible_import(phone, delivery_bundle)
        assert phone.library() == library_before
        import_qr(phone, bad_example_bundle(delivery_bundle), "127.0.0.1", True, reject=True)
        assert phone.library() == library_before
        report["rejected_updates_preserved_library"] = True

        with offline(phone):
            for key, manifest in manifests.items():
                if phone.library()["active"] != manifest["project"]["id"]:
                    select_project(phone, manifest["project"]["name"])
                phone.open()
                phone.wait_for((manifest["project"]["name"],), 25)
                cold = example_run(phone, manifest)
                cold_ms = timing(cold, manifest, "cold")
                warm_runs = [timing(example_run(phone, manifest), manifest, "warm") for _ in range(3)]
                report["projects"][key].update({
                    "offline_cold_ms": cold_ms,
                    "offline_warm_ms": warm_runs,
                    "offline_warm_median_ms": median(warm_runs),
                })
                save_report()
                print(f"{key} offline: {cold_ms:.1f} ms cold, {median(warm_runs):.1f} ms warm median.", flush=True)

            delivery = manifests["delivery"]
            select_project(phone, delivery["project"]["name"])
            phone.open()
            phone.wait_for((delivery["project"]["name"],), 25)
            edit_distance(phone, 2475)
            phone.tap(phone.locate("Rush hour", "content-desc", towards_bottom=False))
            custom = form_run(phone, delivery, delivery_expected(2475, 1, True))
            timing(custom, delivery, "cold")
            phone.tap(phone.locate("Edit inputs"))
            edit_distance(phone, 5000)
            warm_edited = form_run(phone, delivery, delivery_expected(5000, 1, True))
            timing(warm_edited, delivery, "warm")
            phone.tap(phone.locate("New test"))
            assert not any("Total pipeline time" in t for t in phone.screen())

            phone.open()
            assert latest_run(phone) == warm_edited
            phone.tap_app("Run history")
            suffix = f"· {delivery['project']['name']} · Version {delivery['project']['version']}"
            entry = next(
                (node for node in phone.nodes()
                 if node.get("package") == PACKAGE and node.get("text", "").endswith(suffix)),
                None,
            )
            phone.tap(entry)
            phone.wait_for(("Total pipeline time",), 25)
            exported = json.loads(phone.export().read_text(encoding="utf-8"))
            assert exported == warm_edited and "inputs" not in exported
            report["repeat_ux_and_export_verified"] = True

        report["completed"] = True
        save_report()
        print(json.dumps(report, indent=2), flush=True)
    finally:
        phone.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--apk", type=Path, default=DEFAULT_APK)
    parser.add_argument("--keep-existing", action="store_true")
    args = parser.parse_args()
    verify(args.adb, args.apk, clean_uninstall=not args.keep_existing)
