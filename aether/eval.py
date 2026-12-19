"""Tabular CSV test-set loading, evaluation metrics, and report formatting."""

from collections.abc import Mapping
import csv
from dataclasses import dataclass
import io
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import zipfile

from .schema import Input, MISSING, Output, SpecError, check_json, finite_number, local_file

EVAL_CSV_LIMIT = 16 * 1024 * 1024
EVAL_ZIP_LIMIT = 64 * 1024 * 1024
EVAL_ZIP_MAX_FILES = 5_000
EVAL_MAX_ROWS = 50_000
EVAL_WORST_LIMIT = 5

_INT_PATTERN = re.compile(r"[+-]?[0-9]+")


def parse_csv_bool(text):
    """Parse a boolean CSV cell using canonical true/false or integral 1.0/0.0 tokens."""
    if not isinstance(text, str):
        raise SpecError("Expected text for boolean CSV cell.")
    normalized = text.strip().lower()
    if normalized in ("true", "1", "yes"):
        return True
    if normalized in ("false", "0", "no"):
        return False
    try:
        num = float(normalized)
    except ValueError:
        num = math.nan
    if math.isfinite(num):
        if num == 1.0:
            return True
        if num == 0.0:
            return False
    raise SpecError(f"Invalid boolean value {text!r}; expected true/false, 1/0, or yes/no.")


def parse_csv_int(text, name):
    """Parse an integer CSV cell, accepting pandas whole-number floats such as '2.0'."""
    if not isinstance(text, str):
        raise SpecError(f"Input '{name}' must be a whole integer.")
    stripped = text.strip()
    if not stripped:
        raise SpecError(f"Input '{name}' must be a whole integer, got {text!r}.")
    if _INT_PATTERN.fullmatch(stripped):
        return int(stripped, 10)
    try:
        value = float(stripped)
    except ValueError as error:
        raise SpecError(f"Input '{name}' must be a whole integer, got {text!r}.") from error
    if not math.isfinite(value) or value != math.trunc(value):
        raise SpecError(f"Input '{name}' must be a whole integer, got {text!r}.")
    return int(value)


def coerce_input_cell(control, raw_text, *, media_root=None):
    """Coerce a raw CSV string cell to the Input control's Python type and validate bounds."""
    text = "" if raw_text is None else str(raw_text)
    if text == "" or (control.kind != "text" and text.strip() == ""):
        if control.default is not MISSING:
            return control.default
        if not control.required:
            return None
        if control.kind == "text":
            raise SpecError(f"Missing required text value for '{control.name}'.")
        raise SpecError(f"Missing required value for '{control.name}'.")

    if control.kind in ("image", "audio"):
        if media_root is None:
            raise SpecError(f"Supply a dataset folder or ZIP with media files for '{control.name}'.")
        purpose = "Image file" if control.kind == "image" else "Audio file"
        return local_file(media_root, text.strip(), purpose)
    if control.kind == "integer":
        value = parse_csv_int(text, control.name)
    elif control.kind == "number":
        stripped = text.strip()
        try:
            value = float(stripped)
        except ValueError as error:
            raise SpecError(f"Input '{control.name}' must be a finite number, got {text!r}.") from error
        if not math.isfinite(value):
            raise SpecError(f"Input '{control.name}' must be a finite number, got {text!r}.")
    elif control.kind == "toggle":
        value = parse_csv_bool(text)
    elif control.kind == "choice":
        value = text if text in control.choices else text.strip()
    elif control.kind == "text":
        value = text
    else:
        raise SpecError(f"Tabular CSV evaluation does not support '{control.kind}' inputs.")

    control.validate(value)
    return value


def _coerce_expected_cell(output, raw_text):
    text = "" if raw_text is None else str(raw_text)
    if output.view == "score":
        stripped = text.strip()
        if not stripped:
            raise SpecError(f"Missing expected numeric value for '{output.name}'.")
        try:
            value = float(stripped)
        except ValueError as error:
            raise SpecError(f"Expected value for '{output.name}' must be a finite number, got {text!r}.") from error
        if not math.isfinite(value):
            raise SpecError(f"Expected value for '{output.name}' must be a finite number, got {text!r}.")
        return value
    if output.view == "label":
        stripped = text.strip()
        if not stripped:
            raise SpecError(f"Missing expected label for '{output.name}'.")
        return stripped
    raise SpecError(f"Unsupported evaluation output view '{output.view}'.")


@dataclass(frozen=True)
class CsvRow:
    """Single non-blank CSV data row with its 1-based data row index."""

    row_number: int
    cells: dict[str, str]


def _resolve_header(headers, name):
    if name in headers:
        return name
    lowered = name.lower()
    for col in headers:
        if col.lower() == lowered:
            return col
    return None


def load_tabular_csv(
    path, inputs, outputs, *, targets=None, max_bytes=EVAL_CSV_LIMIT, max_rows=EVAL_MAX_ROWS, allow_media=False,
):
    """Load and validate header/columns from an evaluation CSV."""
    if not allow_media and any(control.kind in ("image", "audio") for control in inputs):
        raise SpecError("Tabular CSV evaluation supports tabular app specs (no image or audio inputs).")

    csv_path = Path(path)
    if not csv_path.is_file():
        raise SpecError(f"Evaluation CSV '{csv_path}' was not found.")
    size = csv_path.stat().st_size
    if size > max_bytes:
        raise SpecError(f"Evaluation CSV exceeds the {max_bytes // (1024 * 1024)} MB size limit.")

    try:
        raw_text = csv_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise SpecError("Evaluation CSV must be valid UTF-8 text.") from error

    reader = csv.reader(io.StringIO(raw_text, newline=""))
    headers = None
    rows = []
    data_row_num = 0

    for record in reader:
        if not record or all(cell == "" for cell in record):
            continue
        if headers is None:
            headers = [col.strip() for col in record]
            if not headers or any(not col for col in headers):
                raise SpecError("Evaluation CSV header cannot contain empty column names.")
            if len(set(headers)) != len(headers):
                raise SpecError("Evaluation CSV header contains duplicate column names.")
            continue

        if len(record) > len(headers):
            raise SpecError(f"Row {data_row_num + 1} has {len(record)} columns, expected {len(headers)}.")
        data_row_num += 1
        if data_row_num > max_rows:
            raise SpecError(f"Evaluation CSV exceeds the {max_rows} row limit.")
        padded = list(record) + [""] * (len(headers) - len(record))
        rows.append(CsvRow(data_row_num, dict(zip(headers, padded))))

    if headers is None:
        raise SpecError("Evaluation CSV is empty.")
    if not rows:
        raise SpecError("Evaluation CSV has headers but no data rows.")

    input_col_map = {}
    for control in inputs:
        resolved = _resolve_header(headers, control.name)
        if resolved is not None:
            input_col_map[control.name] = resolved

    missing_required = [
        control.name for control in inputs
        if control.required and control.default is MISSING and control.name not in input_col_map
    ]
    if missing_required:
        raise SpecError(
            "Evaluation CSV is missing required input columns: "
            + ", ".join(missing_required)
            + ". CSV columns: "
            + ", ".join(headers)
            + "."
        )

    evaluable = tuple(control for control in outputs if control.view in ("score", "label"))
    if not evaluable:
        raise SpecError("Evaluation requires at least one 'score' or 'label' output.")

    eval_outputs = []
    output_col_map = {}
    if targets is None:
        for control in evaluable:
            resolved = _resolve_header(headers, control.name)
            if resolved is not None:
                eval_outputs.append(control)
                output_col_map[control.name] = resolved
        if not eval_outputs:
            matched_inputs = set(input_col_map.values())
            extra_cols = [col for col in headers if col not in matched_inputs]
            expected_str = ", ".join(control.name for control in evaluable)
            if extra_cols:
                hint_cols = ", ".join(extra_cols)
                raise SpecError(
                    f"Evaluation CSV has no column matching expected output ({expected_str}). "
                    f"Unmatched CSV columns: {hint_cols}. Pass --target <column> (e.g. --target {extra_cols[-1]})."
                )
            raise SpecError(
                f"Evaluation CSV must include an expected output column ({expected_str}). "
                f"CSV columns: {', '.join(headers)}."
            )
    elif isinstance(targets, str):
        resolved = _resolve_header(headers, targets)
        if resolved is None:
            raise SpecError(
                f"Target column '{targets}' was not found in CSV. CSV columns: {', '.join(headers)}."
            )
        primary_out = evaluable[0]
        eval_outputs.append(primary_out)
        output_col_map[primary_out.name] = resolved
    elif isinstance(targets, Mapping):
        by_name = {control.name: control for control in evaluable}
        if not targets:
            raise SpecError("Supply at least one output target mapping.")
        for out_name, csv_name in targets.items():
            if out_name not in by_name:
                raise SpecError(
                    f"Unknown evaluable output '{out_name}'; expected one of {', '.join(by_name)}."
                )
            if not isinstance(csv_name, str) or not csv_name.strip():
                raise SpecError(f"Supply a valid CSV column name for output '{out_name}'.")
            resolved = _resolve_header(headers, csv_name.strip())
            if resolved is None:
                raise SpecError(
                    f"Target column '{csv_name}' for '{out_name}' was not found in CSV. "
                    f"CSV columns: {', '.join(headers)}."
                )
            output_col_map[out_name] = resolved
        eval_outputs = [control for control in evaluable if control.name in output_col_map]
    else:
        raise SpecError("Supply targets as a CSV column name or a mapping of output names to CSV columns.")

    return rows, tuple(eval_outputs), input_col_map, output_col_map


def percentile(sorted_values, p):
    """Compute linear-interpolated quantile matching BenchmarkStats and EvalMetrics.java."""
    n = len(sorted_values)
    if n == 0:
        raise ValueError("Cannot compute percentile of empty sequence.")
    if n == 1:
        return float(sorted_values[0])
    pos = p * (n - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def compute_latency(durations_ms):
    """Compute latency summary statistics in milliseconds."""
    if not durations_ms:
        return {
            "median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0,
            "mean_ms": 0.0, "total_ms": 0.0, "throughput_rps": 0.0,
        }
    values = [float(v) for v in durations_ms]
    if any(not math.isfinite(v) or v < 0.0 for v in values):
        raise ValueError("Latency durations must be finite and nonnegative.")
    sorted_vals = sorted(values)
    total = math.fsum(values)
    median_val = percentile(sorted_vals, 0.50)
    return {
        "min_ms": sorted_vals[0],
        "median_ms": median_val,
        "p95_ms": percentile(sorted_vals, 0.95),
        "max_ms": sorted_vals[-1],
        "mean_ms": total / len(values),
        "total_ms": total,
        "throughput_rps": (1000.0 / median_val) if median_val > 0.0 else 0.0,
    }


def compute_regression(samples):
    """Compute MAE, RMSE, R^2, max error, mean bias, and top-5 worst errors."""
    if not samples:
        raise ValueError("Cannot compute regression metrics on zero samples.")
    count = len(samples)
    abs_sum = 0.0
    sq_sum = 0.0
    bias_sum = 0.0
    exp_sum = 0.0
    max_error = 0.0
    misses = []

    for row_num, expected, predicted in samples:
        exp = float(expected)
        pred = float(predicted)
        err = pred - exp
        abs_err = abs(err)
        abs_sum += abs_err
        sq_sum += err * err
        bias_sum += err
        exp_sum += exp
        if abs_err > max_error:
            max_error = abs_err
        misses.append({
            "row": int(row_num),
            "expected": exp,
            "predicted": pred,
            "error": err,
            "abs_error": abs_err,
        })

    exp_mean = exp_sum / count
    ss_tot = math.fsum((float(expected) - exp_mean) ** 2 for _, expected, _ in samples)
    r2 = (1.0 - (sq_sum / ss_tot)) if ss_tot > 0.0 else None

    misses.sort(key=lambda item: (-item["abs_error"], item["row"]))
    return {
        "task": "regression",
        "count": count,
        "mae": abs_sum / count,
        "rmse": math.sqrt(sq_sum / count),
        "r2": r2,
        "max_error": max_error,
        "mean_bias": bias_sum / count,
        "worst": misses[:EVAL_WORST_LIMIT],
    }


def compute_classification(samples):
    """Compute accuracy, macro F1, per-class stats, confusion matrix, and top-5 worst errors."""
    if not samples:
        raise ValueError("Cannot compute classification metrics on zero samples.")
    classes = sorted({str(exp) for _, exp, _, _ in samples} | {str(pred) for _, _, pred, _ in samples})
    index_by_class = {label: idx for idx, label in enumerate(classes)}
    num_classes = len(classes)
    matrix = [[0] * num_classes for _ in range(num_classes)]

    correct = 0
    misses = []
    has_confidence = False

    for row_num, expected, predicted, confidence in samples:
        exp = str(expected)
        pred = str(predicted)
        matrix[index_by_class[exp]][index_by_class[pred]] += 1
        if exp == pred:
            correct += 1
        else:
            entry = {"row": int(row_num), "expected": exp, "predicted": pred}
            if confidence is not None:
                entry["confidence"] = float(confidence)
                has_confidence = True
            misses.append(entry)

    per_class = {}
    f1_sum = 0.0
    for idx, label in enumerate(classes):
        tp = matrix[idx][idx]
        support = sum(matrix[idx])
        pred_total = sum(matrix[r][idx] for r in range(num_classes))
        precision = (tp / pred_total) if pred_total > 0 else 0.0
        recall = (tp / support) if support > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
        per_class[label] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        f1_sum += f1

    if has_confidence:
        misses.sort(key=lambda item: (-item.get("confidence", -1.0), item["row"]))
    else:
        misses.sort(key=lambda item: item["row"])

    return {
        "task": "classification",
        "count": len(samples),
        "correct": correct,
        "accuracy": correct / len(samples),
        "macro_f1": f1_sum / num_classes,
        "classes": classes,
        "per_class": per_class,
        "confusion": matrix if num_classes <= 20 else None,
        "worst": misses[:EVAL_WORST_LIMIT],
    }


def _classify_score_links(spec):
    """Map classify label output variable names to sibling scores output variable names if present."""
    links = {}
    for bound in getattr(spec, "_steps", ()):
        step = bound.step
        if getattr(step, "scores_output", None) and getattr(step, "output", None):
            links[step.output] = step.scores_output
    return links


def _is_zip_symlink(info):
    mode = (info.external_attr >> 16) & 0o170000
    return mode == 0o120000


def _find_manifest_csv(root_dir):
    root = Path(root_dir)
    csvs = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".csv"]
    for candidate in csvs:
        if candidate.name.lower() == "manifest.csv":
            return candidate
    if len(csvs) == 1:
        return csvs[0]
    if not csvs:
        raise SpecError("Evaluation dataset folder or ZIP must contain manifest.csv (or a single root .csv).")
    raise SpecError("Multiple CSV files found in evaluation folder/ZIP; name the evaluation table manifest.csv.")


def _extract_eval_zip(zip_path, dest_dir):
    root = Path(dest_dir).resolve()
    total = 0
    count = 0
    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            for info in archive.infolist():
                count += 1
                if count > EVAL_ZIP_MAX_FILES:
                    raise SpecError(f"Evaluation ZIP exceeds {EVAL_ZIP_MAX_FILES} entries.")
                if _is_zip_symlink(info):
                    raise SpecError(f"Evaluation ZIP cannot contain symlinks ({info.filename}).")
                name = info.filename.replace("\\", "/")
                if not name or name.startswith("/") or ":" in name:
                    raise SpecError(f"Unsafe path '{info.filename}' in evaluation ZIP.")
                parts = [p for p in name.split("/") if p]
                if any(p in (".", "..") for p in parts):
                    raise SpecError(f"Unsafe traversal path '{info.filename}' in evaluation ZIP.")
                target = (root / Path(*parts)).resolve() if parts else root
                if not target.is_relative_to(root):
                    raise SpecError(f"Unsafe path '{info.filename}' in evaluation ZIP.")
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info, "r") as src, target.open("wb") as dst:
                    while chunk := src.read(65536):
                        total += len(chunk)
                        if total > EVAL_ZIP_LIMIT:
                            raise SpecError(f"Evaluation ZIP exceeds the {EVAL_ZIP_LIMIT // (1024 * 1024)} MB limit.")
                        dst.write(chunk)
    except zipfile.BadZipFile as error:
        raise SpecError(f"Could not read evaluation ZIP '{zip_path}': {error}") from error
    return _find_manifest_csv(root)


def _reconstruct_input(field):
    default = field.get("default", MISSING)
    return Input(
        field["name"],
        kind=field["type"],
        label=field.get("label"),
        default=default,
        required=field.get("required", True),
        minimum=field.get("minimum"),
        maximum=field.get("maximum"),
        choices=tuple(field.get("choices", ())),
        formats=tuple(field["formats"]) if "formats" in field else None,
        orientation=field.get("orientation", "preserve"),
        unit=field.get("unit"),
        description=field.get("description"),
    )


def _reconstruct_output(field):
    return Output(
        field["name"],
        view=field.get("view", "json"),
        label=field.get("label"),
        unit=field.get("unit"),
        description=field.get("description"),
    )


def _reconstruct_step(step):
    from .models import LiteRTModel, OnnxModel
    from .native_ops import (
        AffineValues, AudioPreprocess, Classify, DetectBoxes, ExtractScalar, ImagePreprocess,
        MathTransform, OneHotEncode, TabularFeatures, TextTokenize,
    )

    kind = step["kind"]
    name = step["name"]
    label = step.get("display_name")
    if kind in ("onnx", "litert"):
        model_rel = step["model"].removeprefix("assets/")
        in_map = {
            spec["name"]: step["inputs"][f"in_{i}"]["value"]
            for i, spec in enumerate(step["input_specs"])
        }
        out_map = {
            spec["name"]: var
            for spec, var in zip(step["output_specs"], step["outputs"], strict=True)
        }
        cls = OnnxModel if kind == "onnx" else LiteRTModel
        return cls(model_rel, inputs=in_map, outputs=out_map, name=name, label=label)
    if kind == "image_preprocess":
        return ImagePreprocess(
            step["inputs"]["image"]["value"],
            step["outputs"][0],
            size=tuple(step["size"]),
            color=step["color"],
            resize=step["resize"],
            layout=step["layout"],
            scale=step["scale"],
            mean=step.get("mean"),
            std=step.get("std"),
            dtype=step["dtype"],
            name=name,
            label=label,
        )
    if kind == "audio_preprocess":
        return AudioPreprocess(
            step["inputs"]["audio"]["value"],
            step["outputs"][0],
            sample_rate=step["sample_rate"],
            max_samples=step["max_samples"],
            frame_length=step["frame_length"],
            frame_step=step["frame_step"],
            n_mels=step.get("n_mels"),
            log_offset=step.get("log_offset"),
            layout=step["layout"],
            name=name,
            label=label,
        )
    if kind == "tabular_features":
        return TabularFeatures(
            tuple(step["order"]),
            output=step["outputs"][0],
            dtype=step["dtype"],
            rank=step["rank"],
            name=name,
            label=label,
        )
    if kind == "affine_values":
        transforms = {
            out_name: (step["inputs"][out_name]["value"], rule[0], rule[1])
            for out_name, rule in step["rules"].items()
        }
        return AffineValues(name, transforms, label=label)
    if kind == "math_transform":
        transforms = {
            out_name: (step["inputs"][out_name]["value"], *rule)
            for out_name, rule in step["rules"].items()
        }
        return MathTransform(name, transforms, label=label)
    if kind == "one_hot_encode":
        return OneHotEncode(
            step["inputs"]["value"]["value"],
            tuple(step["choices"]),
            tuple(step["outputs"]),
            name=name,
            label=label,
        )
    if kind == "text_tokenize":
        outputs = step["outputs"]
        return TextTokenize(
            step["inputs"]["text"]["value"],
            vocab=step["vocab"],
            output=outputs[0],
            mask_output=outputs[1] if len(outputs) > 1 else None,
            max_length=step["max_length"],
            lowercase=step["lowercase"],
            mode=step["mode"],
            unk_token=step["unk_token"],
            pad_id=step["pad_id"],
            cls_id=step.get("cls_id"),
            sep_id=step.get("sep_id"),
            dtype=step["dtype"],
            name=name,
            label=label,
        )
    if kind == "classify":
        outputs = step["outputs"]
        return Classify(
            step["inputs"]["value"]["value"],
            tuple(step["labels"]),
            output=outputs[0],
            scores_output=outputs[1] if len(outputs) > 1 else None,
            softmax=step["softmax"],
            name=name,
            label=label,
        )
    if kind == "detect_boxes":
        return DetectBoxes(
            step["inputs"]["value"]["value"],
            tuple(step["labels"]),
            output=step["outputs"][0],
            box_format=step["box_format"],
            score_threshold=step["score_threshold"],
            iou_threshold=step["iou_threshold"],
            max_detections=step["max_detections"],
            score_mode=step["score_mode"],
            name=name,
            label=label,
        )
    if kind == "extract_scalar":
        return ExtractScalar(
            step["inputs"]["value"]["value"],
            output=step["outputs"][0],
            index=step["index"],
            name=name,
            label=label,
        )
    raise SpecError(f"Unsupported bundle step kind '{kind}' for aether eval.")


def load_bundle_spec(bundle_path, workdir):
    """Verify and reconstruct a runnable AppSpec from a native .aether archive."""
    from .android_profile import BUNDLE_LIMIT
    from .bundle import _verify, open_bundle
    from .pipeline import AppSpec

    work = Path(workdir).resolve()
    with open_bundle(bundle_path, BUNDLE_LIMIT) as archive:
        manifest = _verify(archive, verify_project=True, max_bytes=BUNDLE_LIMIT)
        if manifest.get("execution") != "native-pipeline-v1":
            raise SpecError("aether eval on .aether bundles requires a native ONNX or LiteRT bundle.")
        total_written = 0
        for record in manifest["files"]:
            rel = record["path"]
            expected_size = record["bytes"]
            parts = rel.split("/")
            target = (work / Path(*parts)).resolve()
            if not target.is_relative_to(work):
                raise SpecError(f"Unsafe asset path '{rel}' in bundle.")
            target.parent.mkdir(parents=True, exist_ok=True)
            written = 0
            with archive.open(rel, "r") as src, target.open("wb") as dst:
                while chunk := src.read(65536):
                    written += len(chunk)
                    total_written += len(chunk)
                    if total_written > BUNDLE_LIMIT or written > expected_size:
                        raise SpecError("The expanded bundle exceeds the inspection size limit.")
                    dst.write(chunk)
            if written != expected_size:
                raise SpecError(f"Bundle file '{rel}' has the wrong size.")

    proj = manifest["project"]
    eval_meta = manifest.get("eval_set")
    eval_rel = eval_meta["asset"].removeprefix("assets/") if isinstance(eval_meta, dict) and eval_meta.get("asset") else None
    assets_root = work / "assets"
    assets_root.mkdir(parents=True, exist_ok=True)
    return AppSpec(
        *(_reconstruct_step(step) for step in manifest["steps"]),
        inputs=[_reconstruct_input(field) for field in manifest["inputs"]],
        outputs=[_reconstruct_output(field) for field in manifest["outputs"]],
        name=proj["name"],
        version=proj["version"],
        project_id=proj["id"],
        root=assets_root,
        eval_set=eval_rel,
    )


def evaluate_spec(spec, data=None, *, targets=None):
    """Run an AppSpec across a CSV, directory, or ZIP test set and compute evaluation + latency metrics."""
    has_media = any(control.kind in ("image", "audio") for control in spec.inputs)
    temp_dir = None
    try:
        if data is None:
            if getattr(spec, "eval_set", None) is None:
                raise SpecError("Supply a CSV/ZIP path or set eval_set on AppSpec.")
            csv_path = local_file(spec.root, spec.eval_set, "Evaluation CSV")
            source_name = spec.eval_set
            media_root = csv_path.parent if has_media else None
        else:
            candidate = Path(data)
            source_name = candidate.name
            if candidate.is_dir():
                if not has_media:
                    csv_path = _find_manifest_csv(candidate)
                    media_root = None
                else:
                    csv_path = _find_manifest_csv(candidate)
                    media_root = candidate.resolve()
            elif candidate.is_file() and candidate.suffix.lower() == ".zip":
                if not has_media:
                    raise SpecError("ZIP datasets are for image or audio specs; pass a .csv file for tabular specs.")
                temp_dir = TemporaryDirectory()
                csv_path = _extract_eval_zip(candidate, temp_dir.name)
                media_root = Path(temp_dir.name).resolve()
            else:
                csv_path = candidate
                media_root = candidate.resolve().parent if has_media else None

        rows, eval_outputs, input_col_map, output_col_map = load_tabular_csv(
            csv_path, spec.inputs, spec.outputs, targets=targets, allow_media=has_media,
        )
        score_links = _classify_score_links(spec)

        samples_by_output = {out.name: [] for out in eval_outputs}
        durations_ms = []
        errors = []
        rows_failed = 0

        for row in rows:
            try:
                row_inputs = {}
                for control in spec.inputs:
                    csv_col = input_col_map.get(control.name)
                    if csv_col is not None:
                        row_inputs[control.name] = coerce_input_cell(
                            control, row.cells[csv_col], media_root=media_root,
                        )
                    elif control.default is not MISSING:
                        row_inputs[control.name] = control.default
                    elif not control.required:
                        row_inputs[control.name] = None
                expected_by_output = {
                    out.name: _coerce_expected_cell(out, row.cells[output_col_map[out.name]])
                    for out in eval_outputs
                }
            except SpecError as error:
                rows_failed += 1
                if len(errors) < EVAL_WORST_LIMIT:
                    errors.append({"row": row.row_number, "message": str(error)})
                continue

            start_ns = perf_counter_ns()
            try:
                run_result = spec.run(row_inputs)
            except Exception as error:
                rows_failed += 1
                if len(errors) < EVAL_WORST_LIMIT:
                    errors.append({"row": row.row_number, "message": str(error)})
                continue
            elapsed_ms = (perf_counter_ns() - start_ns) / 1e6

            try:
                outputs_map = run_result["outputs"]
                per_row = {}
                for out in eval_outputs:
                    predicted = outputs_map[out.name]
                    if out.view == "score":
                        if not finite_number(predicted):
                            raise SpecError(f"Output '{out.name}' produced a non-finite score on row {row.row_number}.")
                        per_row[out.name] = (row.row_number, expected_by_output[out.name], float(predicted))
                    else:
                        confidence = None
                        scores_key = score_links.get(out.name)
                        if scores_key and isinstance(outputs_map.get(scores_key), (list, tuple)) and outputs_map[scores_key]:
                            confidence = max(float(s) for s in outputs_map[scores_key])
                        per_row[out.name] = (row.row_number, expected_by_output[out.name], str(predicted), confidence)
            except (SpecError, KeyError, TypeError, ValueError) as error:
                rows_failed += 1
                if len(errors) < EVAL_WORST_LIMIT:
                    errors.append({"row": row.row_number, "message": str(error)})
                continue

            durations_ms.append(elapsed_ms)
            for out_name, sample in per_row.items():
                samples_by_output[out_name].append(sample)
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()

    rows_evaluated = len(durations_ms)
    metrics = {}
    if rows_evaluated > 0:
        for out in eval_outputs:
            if out.view == "score":
                metrics[out.name] = compute_regression(samples_by_output[out.name])
            else:
                metrics[out.name] = compute_classification(samples_by_output[out.name])

    report = {
        "source": source_name,
        "project": {"id": spec.project_id, "name": spec.name, "version": spec.version},
        "rows_total": len(rows),
        "rows_evaluated": rows_evaluated,
        "rows_failed": rows_failed,
        "errors": errors,
        "primary_output": eval_outputs[0].name,
        "latency": compute_latency(durations_ms),
        "metrics": metrics,
    }
    check_json(report, "Evaluation report")
    return report


def _fmt_num(value):
    if value is None:
        return "n/a"
    return f"{value:.4g}"


def format_eval_report(report):
    """Render a concise human-readable terminal evaluation summary."""
    proj = report["project"]
    lines = [
        f"Evaluation {proj['name']} (v{proj['version']}) · {report['source']}",
        f"Rows: {report['rows_evaluated']}/{report['rows_total']} evaluated"
        + (f", {report['rows_failed']} failed" if report["rows_failed"] else ""),
    ]
    lat = report["latency"]
    if report["rows_evaluated"] > 0:
        lines.append(
            f"Latency: median {lat['median_ms']:.2f} ms · p95 {lat['p95_ms']:.2f} ms "
            f"· {lat['throughput_rps']:.1f} inf/s · total {lat['total_ms']:.1f} ms"
        )
    for name, metric in report["metrics"].items():
        if metric["task"] == "regression":
            r2_str = f"{metric['r2']:.4f}" if metric["r2"] is not None else "n/a"
            lines.append(
                f"Output '{name}' (regression): MAE {_fmt_num(metric['mae'])} "
                f"· RMSE {_fmt_num(metric['rmse'])} · R2 {r2_str} · MaxErr {_fmt_num(metric['max_error'])}"
            )
            for item in metric["worst"]:
                lines.append(
                    f"  worst row {item['row']}: expected {_fmt_num(item['expected'])}, "
                    f"predicted {_fmt_num(item['predicted'])} (err {_fmt_num(item['error'])})"
                )
        else:
            lines.append(
                f"Output '{name}' (classification): accuracy {metric['accuracy'] * 100:.1f}% "
                f"({metric['correct']}/{metric['count']}) · macro-F1 {metric['macro_f1']:.3f}"
            )
            for label, stats in metric["per_class"].items():
                lines.append(
                    f"  class {label}: P {stats['precision']:.3f} · R {stats['recall']:.3f} "
                    f"· F1 {stats['f1']:.3f} (n={stats['support']})"
                )
            for item in metric["worst"]:
                conf = f" ({item['confidence'] * 100:.1f}% conf)" if "confidence" in item else ""
                lines.append(
                    f"  miss row {item['row']}: expected {item['expected']} -> predicted {item['predicted']}{conf}"
                )
    for err in report["errors"]:
        lines.append(f"Row error #{err['row']}: {err['message']}")
    return "\n".join(lines)
