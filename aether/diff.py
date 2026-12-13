"""Compare AetherML desktop evaluation/run reports with exported Android reports."""

import json
import math
from pathlib import Path

from .schema import SpecError, check_json


def load_report_json(path):
    """Load and parse a UTF-8 JSON evaluation, benchmark, or run report."""
    report_path = Path(path)
    if not report_path.is_file():
        raise SpecError(f"Report JSON '{report_path}' was not found.")
    try:
        data = json.loads(report_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SpecError(f"Could not parse JSON report '{report_path}': {error}") from error
    if not isinstance(data, dict):
        raise SpecError(f"Report JSON '{report_path}' must contain a JSON object.")
    return data


def _normalize_report(data, fallback_label):
    if not isinstance(data, dict):
        raise SpecError("Each report passed to compare_reports must be a JSON object.")

    project = data.get("project") if isinstance(data.get("project"), dict) else {}
    device = data.get("device") if isinstance(data.get("device"), dict) else {}
    runtime = data.get("runtime") if isinstance(data.get("runtime"), dict) else {}
    memory = data.get("memory") if isinstance(data.get("memory"), dict) else {}

    default_label = fallback_label
    if device.get("model"):
        default_label = str(device["model"])
    elif project.get("name"):
        default_label = f"{fallback_label} ({project['name']})"

    if isinstance(data.get("evaluation"), dict):
        ev = data["evaluation"]
        return {
            "kind": "evaluation",
            "label": default_label,
            "project": project,
            "device": device,
            "runtime": runtime,
            "memory": memory,
            "rows_total": ev.get("rows_total"),
            "rows_evaluated": ev.get("rows_evaluated"),
            "rows_failed": ev.get("rows_failed"),
            "latency": ev.get("latency") or {},
            "metrics": ev.get("metrics") or {},
            "outputs": {},
        }

    if isinstance(data.get("metrics"), dict) and "rows_evaluated" in data:
        return {
            "kind": "evaluation",
            "label": default_label,
            "project": project,
            "device": device,
            "runtime": runtime,
            "memory": memory,
            "rows_total": data.get("rows_total"),
            "rows_evaluated": data.get("rows_evaluated"),
            "rows_failed": data.get("rows_failed"),
            "latency": data.get("latency") or {},
            "metrics": data["metrics"],
            "outputs": {},
        }

    if isinstance(data.get("benchmark"), dict):
        bench = data["benchmark"]
        latency = {
            "cold_ms": bench.get("cold_ms"),
            "min_ms": bench.get("min_ms"),
            "median_ms": bench.get("median_ms"),
            "p95_ms": bench.get("p95_ms"),
            "max_ms": bench.get("max_ms"),
            "mean_ms": bench.get("mean_ms"),
            "throughput_rps": bench.get("throughput_rps"),
        }
        return {
            "kind": "benchmark",
            "label": default_label,
            "project": project,
            "device": device,
            "runtime": runtime,
            "memory": memory,
            "latency": latency,
            "metrics": {},
            "outputs": data.get("outputs") if isinstance(data.get("outputs"), dict) else {},
        }

    if isinstance(data.get("outputs"), dict):
        ms = data.get("total_pipeline_ms", data.get("elapsed_ms"))
        return {
            "kind": "run",
            "label": default_label,
            "project": project,
            "device": device,
            "runtime": runtime,
            "memory": memory,
            "latency": {"median_ms": ms, "total_ms": ms} if isinstance(ms, (int, float)) else {},
            "metrics": {},
            "outputs": data["outputs"],
        }

    raise SpecError("Unrecognized AetherML report format (expected evaluation, benchmark, or run outputs).")


def _num_delta(base, cand):
    if isinstance(base, (int, float)) and isinstance(cand, (int, float)) and not isinstance(base, bool) and not isinstance(cand, bool):
        if math.isfinite(base) and math.isfinite(cand):
            return float(cand) - float(base)
    return None


def _compare_latency(base_lat, cand_lat):
    fields = ("median_ms", "p95_ms", "min_ms", "max_ms", "mean_ms", "total_ms", "throughput_rps", "cold_ms")
    out = {}
    for key in fields:
        b_val = base_lat.get(key)
        c_val = cand_lat.get(key)
        if b_val is not None or c_val is not None:
            entry = {"baseline": b_val, "candidate": c_val}
            delta = _num_delta(b_val, c_val)
            if delta is not None:
                entry["delta"] = delta
            out[key] = entry
    b_med = base_lat.get("median_ms")
    c_med = cand_lat.get("median_ms")
    if (
        isinstance(b_med, (int, float)) and isinstance(c_med, (int, float))
        and b_med > 0 and c_med > 0
    ):
        out["speedup_vs_baseline"] = float(b_med) / float(c_med)
    return out


def _compare_eval_metrics(base_metrics, cand_metrics):
    shared = [name for name in base_metrics if name in cand_metrics]
    if not shared:
        raise SpecError("No matching evaluated output names found between the two evaluation reports.")
    compared = {}
    for name in shared:
        b = base_metrics[name]
        c = cand_metrics[name]
        task = b.get("task")
        if task != c.get("task"):
            raise SpecError(f"Output '{name}' has mismatched task types ({task} vs {c.get('task')}).")
        if task == "regression":
            compared[name] = {
                "task": "regression",
                "baseline": {k: b.get(k) for k in ("count", "mae", "rmse", "r2", "max_error", "mean_bias")},
                "candidate": {k: c.get(k) for k in ("count", "mae", "rmse", "r2", "max_error", "mean_bias")},
                "delta": {
                    "mae": _num_delta(b.get("mae"), c.get("mae")),
                    "rmse": _num_delta(b.get("rmse"), c.get("rmse")),
                    "r2": _num_delta(b.get("r2"), c.get("r2")),
                    "max_error": _num_delta(b.get("max_error"), c.get("max_error")),
                    "mean_bias": _num_delta(b.get("mean_bias"), c.get("mean_bias")),
                },
            }
        else:
            compared[name] = {
                "task": "classification",
                "baseline": {k: b.get(k) for k in ("count", "correct", "accuracy", "macro_f1")},
                "candidate": {k: c.get(k) for k in ("count", "correct", "accuracy", "macro_f1")},
                "delta": {
                    "accuracy": _num_delta(b.get("accuracy"), c.get("accuracy")),
                    "macro_f1": _num_delta(b.get("macro_f1"), c.get("macro_f1")),
                },
            }
    return compared


def _compare_outputs(base_out, cand_out):
    compared = {}
    for key in [k for k in base_out if k in cand_out and k != "classes"]:
        b_val = base_out[key]
        c_val = cand_out[key]
        if (
            isinstance(b_val, (int, float)) and not isinstance(b_val, bool)
            and isinstance(c_val, (int, float)) and not isinstance(c_val, bool)
        ):
            abs_diff = abs(float(c_val) - float(b_val))
            rel_diff = abs_diff / abs(float(b_val)) if b_val != 0 else None
            compared[key] = {
                "type": "number",
                "baseline": b_val,
                "candidate": c_val,
                "delta": float(c_val) - float(b_val),
                "abs_diff": abs_diff,
                "rel_diff": rel_diff,
            }
        elif isinstance(b_val, list) and isinstance(c_val, list) and len(b_val) == len(c_val):
            if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (*b_val, *c_val)):
                max_diff = max((abs(float(y) - float(x)) for x, y in zip(b_val, c_val)), default=0.0)
                compared[key] = {
                    "type": "vector",
                    "length": len(b_val),
                    "max_abs_diff": max_diff,
                    "agree": max_diff <= 1e-4,
                }
            else:
                compared[key] = {"type": "value", "baseline": b_val, "candidate": c_val, "agree": b_val == c_val}
        else:
            compared[key] = {"type": "value", "baseline": b_val, "candidate": c_val, "agree": b_val == c_val}
    return compared


def compare_reports(baseline, candidate, *, baseline_label=None, candidate_label=None):
    """Compare two AetherML JSON reports (evaluation, benchmark, or single run)."""
    base = _normalize_report(baseline, baseline_label or "baseline")
    cand = _normalize_report(candidate, candidate_label or "candidate")
    if baseline_label:
        base["label"] = baseline_label
    if candidate_label:
        cand["label"] = candidate_label

    if base["kind"] == "evaluation" and cand["kind"] == "evaluation":
        kind = "evaluation"
    elif base["kind"] != "evaluation" and cand["kind"] != "evaluation":
        kind = "run" if "run" in (base["kind"], cand["kind"]) else "benchmark"
    else:
        raise SpecError("Cannot compare an evaluation report with a single-run/benchmark report.")

    base_sha = base["project"].get("content_sha256")
    cand_sha = cand["project"].get("content_sha256")
    diff = {
        "kind": kind,
        "baseline": {
            "label": base["label"],
            "kind": base["kind"],
            "project": base["project"],
            "device": base["device"],
            "runtime": base["runtime"],
            "memory": base["memory"],
        },
        "candidate": {
            "label": cand["label"],
            "kind": cand["kind"],
            "project": cand["project"],
            "device": cand["device"],
            "runtime": cand["runtime"],
            "memory": cand["memory"],
        },
        "same_project_id": (
            bool(base["project"].get("id"))
            and base["project"].get("id") == cand["project"].get("id")
        ),
        "same_bundle_sha256": (bool(base_sha) and base_sha == cand_sha) if (base_sha and cand_sha) else None,
        "latency": _compare_latency(base["latency"], cand["latency"]),
    }

    if kind == "evaluation":
        diff["baseline"]["rows_evaluated"] = base["rows_evaluated"]
        diff["baseline"]["rows_total"] = base["rows_total"]
        diff["candidate"]["rows_evaluated"] = cand["rows_evaluated"]
        diff["candidate"]["rows_total"] = cand["rows_total"]
        diff["metrics"] = _compare_eval_metrics(base["metrics"], cand["metrics"])
    else:
        diff["outputs"] = _compare_outputs(base["outputs"], cand["outputs"])

    check_json(diff, "Comparison report")
    return diff


def _fmt_num(val):
    if val is None:
        return "n/a"
    if isinstance(val, (int, float)):
        return f"{val:.4g}"
    return str(val)


def _fmt_signed(val, suffix=""):
    if val is None:
        return "n/a"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.4g}{suffix}"


def format_diff_report(diff):
    """Render a concise terminal comparison between baseline and candidate reports."""
    base = diff["baseline"]
    cand = diff["candidate"]
    proj_name = base["project"].get("name") or cand["project"].get("name") or "AetherML"
    lines = [
        f"Compare {proj_name} ({diff['kind']})",
        f"  Baseline : {base['label']}",
        f"  Candidate: {cand['label']}",
    ]
    if diff.get("same_bundle_sha256") is False:
        lines.append("  Warning  : bundle content_sha256 differs between baseline and candidate!")

    if diff["kind"] == "evaluation":
        lines.append(
            f"  Rows     : {base.get('rows_evaluated')}/{base.get('rows_total')} vs "
            f"{cand.get('rows_evaluated')}/{cand.get('rows_total')}"
        )
        for name, item in diff["metrics"].items():
            b = item["baseline"]
            c = item["candidate"]
            d = item["delta"]
            if item["task"] == "regression":
                lines.append(
                    f"  Metric '{name}' (regression): "
                    f"MAE {_fmt_num(b['mae'])} -> {_fmt_num(c['mae'])} ({_fmt_signed(d['mae'])}) | "
                    f"RMSE {_fmt_num(b['rmse'])} -> {_fmt_num(c['rmse'])} ({_fmt_signed(d['rmse'])}) | "
                    f"R2 {_fmt_num(b['r2'])} -> {_fmt_num(c['r2'])} ({_fmt_signed(d['r2'])})"
                )
            else:
                b_acc = b["accuracy"] * 100 if b.get("accuracy") is not None else None
                c_acc = c["accuracy"] * 100 if c.get("accuracy") is not None else None
                d_acc = d["accuracy"] * 100 if d.get("accuracy") is not None else None
                lines.append(
                    f"  Metric '{name}' (classification): "
                    f"Accuracy {_fmt_num(b_acc)}% -> {_fmt_num(c_acc)}% ({_fmt_signed(d_acc, '%')}) | "
                    f"Macro-F1 {_fmt_num(b['macro_f1'])} -> {_fmt_num(c['macro_f1'])} ({_fmt_signed(d['macro_f1'])})"
                )
    else:
        for name, item in diff.get("outputs", {}).items():
            if item["type"] == "number":
                lines.append(
                    f"  Output '{name}': {_fmt_num(item['baseline'])} -> {_fmt_num(item['candidate'])} "
                    f"(abs diff {_fmt_num(item['abs_diff'])})"
                )
            elif item["type"] == "vector":
                lines.append(
                    f"  Output '{name}': vector[{item['length']}] max abs diff {_fmt_num(item['max_abs_diff'])} "
                    f"({'agree' if item['agree'] else 'DRIFT'})"
                )
            else:
                lines.append(
                    f"  Output '{name}': {item['baseline']!r} -> {item['candidate']!r} "
                    f"({'agree' if item['agree'] else 'DIFFER'})"
                )

    lat = diff.get("latency", {})
    if "median_ms" in lat:
        med = lat["median_ms"]
        line = f"  Latency  : median {_fmt_num(med['baseline'])} ms -> {_fmt_num(med['candidate'])} ms"
        if "p95_ms" in lat:
            p95 = lat["p95_ms"]
            line += f" | p95 {_fmt_num(p95['baseline'])} ms -> {_fmt_num(p95['candidate'])} ms"
        if "speedup_vs_baseline" in lat:
            line += f" (median {lat['speedup_vs_baseline']:.2f}x speedup)"
        lines.append(line)

    for tag, side in (("Base mem ", base), ("Cand mem ", cand)):
        mem = side.get("memory") or {}
        if mem.get("rss_after_mb") is not None:
            lines.append(
                f"  {tag}: RSS {mem.get('rss_after_mb')} MB | Peak {mem.get('rss_peak_mb')} MB | "
                f"Delta {mem.get('rss_delta_mb', 'n/a')} MB"
            )
    return "\n".join(lines)
