#!/usr/bin/env python3
"""
Build baseline reference tables and compare optimization runs against them.

Usage:
    python -m evaluation.build_baseline_comparisons \
        --run-metrics evaluation/out/run_metrics.csv \
        --standard-baselines evaluation/input/standard_baselines.csv \
        --sampling-baselines evaluation/input/sampling_baselines.csv \
        --output-dir evaluation/out
"""

import argparse
import csv
import json
import logging
import math
from pathlib import Path
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


BASELINES_COLUMNS = [
    "target",
    "load_scenario",
    "primary_metric_name",
    "baseline_metric_unit",
    "Y_base",
    "Y_samp",
    "sampling_best_iteration",
    "sampling_time_budget_seconds",
    "standard_source_path",
    "sampling_source_path",
    "has_standard_baseline",
    "has_sampling_baseline",
]

COMPARISON_COLUMNS = [
    "run_id",
    "run_dir",
    "target",
    "load_scenario",
    "condition",
    "run_index",
    "primary_metric_name",
    "Y_final",
    "Y_base",
    "Y_samp",
    "delta_abs_base",
    "delta_rel_base",
    "delta_abs_samp",
    "delta_rel_samp",
    "has_standard_baseline",
    "has_sampling_baseline",
]

STANDARD_COLUMNS = {
    "target",
    "load_scenario",
    "primary_metric_name",
    "Y_base",
    "baseline_metric_unit",
    "source_path",
}

SAMPLING_COLUMNS = {
    "target",
    "load_scenario",
    "primary_metric_name",
    "Y_samp",
    "sampling_best_iteration",
    "sampling_time_budget_seconds",
    "source_path",
}

COMPACT_COLUMNS = {
    "target",
    "load_scenario",
    "Y_base",
    "Y_samp",
    "primary_metric_name",
    "baseline_metric_unit",
}

COMBINED_COLUMNS = {
    "target",
    "load_scenario",
    "primary_metric_name",
    "baseline_metric_unit",
    "Y_base",
    "Y_samp",
    "sampling_best_iteration",
    "sampling_time_budget_seconds",
    "standard_source_path",
    "sampling_source_path",
}

PRIMARY_METRIC_PRIORITY = {
    "postgresql": [
        "transactions_per_second",
        "tps",
        "tpcb_like_transactions_per_second",
    ],
    "nginx": [
        "requests_per_second",
        "rps",
        "http_throughput_requests_per_second",
    ],
    "libvpx": [
        "encoding_fps",
        "fps",
        "encoding_encoding_fps",
    ],
}

GENERIC_METRIC_PRIORITY = [
    "throughput",
    "transactions_per_second",
    "tps",
    "requests_per_second",
    "rps",
    "encoding_fps",
    "fps",
    "score",
]

SCENARIO_ALIASES = {
    "s1_idle": "idle",
    "idle": "idle",
    "s2_moderate": "moderate",
    "moderate": "moderate",
    "s3_high": "high",
    "high": "high",
}

TARGETS = {"libvpx", "nginx", "postgresql"}


def safe_float(value: Any) -> float | None:
    """Parse a float, treating empty values as missing."""
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def safe_int(value: Any) -> int | None:
    """Parse an integer, treating empty values as missing."""
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def clean_text(value: Any) -> str:
    """Normalize optional text values for CSV output and matching."""
    if value is None:
        return ""
    return str(value).strip()


def baseline_key(target: Any, load_scenario: Any) -> tuple[str, str]:
    """Build the target/scenario key used for baseline matching."""
    return (clean_text(target).lower(), clean_text(load_scenario).lower())


def read_csv_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    """Read CSV rows and return rows plus field names."""
    if not path.exists():
        logger.warning(f"Baseline input not found: {path}")
        return [], []

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader), list(reader.fieldnames or [])


def load_run_metrics(path: Path) -> list[dict[str, str]]:
    """Load run_metrics.csv rows."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def make_standard_record(row: dict[str, Any], fallback_source: Path) -> dict[str, Any]:
    """Convert a CSV row into a standard-baseline record."""
    return {
        "target": clean_text(row.get("target")),
        "load_scenario": clean_text(row.get("load_scenario")),
        "primary_metric_name": clean_text(row.get("primary_metric_name")),
        "baseline_metric_unit": clean_text(row.get("baseline_metric_unit")),
        "Y_base": safe_float(row.get("Y_base")),
        "standard_source_path": clean_text(row.get("standard_source_path"))
        or clean_text(row.get("source_path"))
        or str(fallback_source),
    }


def make_sampling_record(row: dict[str, Any], fallback_source: Path) -> dict[str, Any]:
    """Convert a CSV row into a sampling-baseline record."""
    return {
        "target": clean_text(row.get("target")),
        "load_scenario": clean_text(row.get("load_scenario")),
        "primary_metric_name": clean_text(row.get("primary_metric_name")),
        "Y_samp": safe_float(row.get("Y_samp")),
        "sampling_best_iteration": safe_int(row.get("sampling_best_iteration")),
        "sampling_time_budget_seconds": safe_float(row.get("sampling_time_budget_seconds")),
        "sampling_source_path": clean_text(row.get("sampling_source_path"))
        or clean_text(row.get("source_path"))
        or str(fallback_source),
    }


def merge_standard_record(
    records: dict[tuple[str, str], dict[str, Any]],
    record: dict[str, Any],
    strict: bool,
) -> None:
    """Add a standard baseline, keeping the first duplicate in non-strict mode."""
    key = baseline_key(record["target"], record["load_scenario"])
    if key in records:
        message = (
            "Duplicate standard baseline for "
            f"{record['target']}/{record['load_scenario']}"
        )
        if strict:
            raise ValueError(message)
        logger.warning(f"{message}; keeping first row")
        return
    records[key] = record


def sampling_record_is_better(
    candidate: dict[str, Any], current: dict[str, Any]
) -> bool:
    """Return True if candidate should replace current for sampling baselines."""
    candidate_value = candidate.get("Y_samp")
    current_value = current.get("Y_samp")
    if candidate_value is None:
        return False
    if current_value is None:
        return True
    return candidate_value > current_value


def merge_sampling_record(
    records: dict[tuple[str, str], dict[str, Any]],
    record: dict[str, Any],
    strict: bool,
    duplicate_error: bool = True,
) -> None:
    """Add a sampling baseline, keeping the highest Y_samp in non-strict mode."""
    key = baseline_key(record["target"], record["load_scenario"])
    if key in records:
        message = (
            "Duplicate sampling baseline for "
            f"{record['target']}/{record['load_scenario']}"
        )
        if strict and duplicate_error:
            raise ValueError(message)
        if sampling_record_is_better(record, records[key]):
            logger.warning(f"{message}; keeping row with highest Y_samp")
            records[key] = record
        else:
            logger.warning(f"{message}; keeping existing row with highest Y_samp")
        return
    records[key] = record


def is_compact_baseline_format(fieldnames: list[str]) -> bool:
    """Return True if a CSV field set matches the compact combined format."""
    return COMPACT_COLUMNS.issubset(set(fieldnames))


def is_combined_baseline_format(fieldnames: list[str]) -> bool:
    """Return True if a CSV field set matches the manual combined format."""
    return COMBINED_COLUMNS.issubset(set(fieldnames))


def load_standard_baselines(path: Path, strict: bool = False) -> dict[tuple[str, str], dict[str, Any]]:
    """Load standard/default baseline rows from CSV."""
    rows, fieldnames = read_csv_rows(path)
    records: dict[tuple[str, str], dict[str, Any]] = {}
    if not rows:
        return records

    if not (
        STANDARD_COLUMNS.issubset(set(fieldnames))
        or is_compact_baseline_format(fieldnames)
        or is_combined_baseline_format(fieldnames)
    ):
        logger.warning(f"Unexpected standard baseline CSV schema: {path}")

    for row in rows:
        merge_standard_record(records, make_standard_record(row, path), strict)
    return records


def load_sampling_baselines(path: Path, strict: bool = False) -> dict[tuple[str, str], dict[str, Any]]:
    """Load random-sampling baseline rows from CSV."""
    rows, fieldnames = read_csv_rows(path)
    records: dict[tuple[str, str], dict[str, Any]] = {}
    if not rows:
        return records

    if not (
        SAMPLING_COLUMNS.issubset(set(fieldnames))
        or is_compact_baseline_format(fieldnames)
        or is_combined_baseline_format(fieldnames)
    ):
        logger.warning(f"Unexpected sampling baseline CSV schema: {path}")

    for row in rows:
        merge_sampling_record(records, make_sampling_record(row, path), strict)
    return records


def load_baseline_references(
    standard_path: Path,
    sampling_path: Path,
    combined_path: Path | None = None,
    strict: bool = False,
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    """Load standard and sampling baseline references from the configured CSVs."""
    standard_records: dict[tuple[str, str], dict[str, Any]] = {}
    sampling_records: dict[tuple[str, str], dict[str, Any]] = {}
    processed_paths: set[Path] = set()

    for path, role in [(standard_path, "standard"), (sampling_path, "sampling")]:
        resolved = path.resolve()
        if resolved in processed_paths:
            continue
        processed_paths.add(resolved)

        rows, fieldnames = read_csv_rows(path)
        if not rows:
            continue

        compact = is_compact_baseline_format(fieldnames)
        combined = is_combined_baseline_format(fieldnames)
        if role == "standard" or compact:
            if not (STANDARD_COLUMNS.issubset(set(fieldnames)) or compact or combined):
                logger.warning(f"Unexpected standard baseline CSV schema: {path}")
            for row in rows:
                merge_standard_record(
                    standard_records,
                    make_standard_record(row, path),
                    strict,
                )

        if role == "sampling" or compact:
            if not (SAMPLING_COLUMNS.issubset(set(fieldnames)) or compact or combined):
                logger.warning(f"Unexpected sampling baseline CSV schema: {path}")
            for row in rows:
                merge_sampling_record(
                    sampling_records,
                    make_sampling_record(row, path),
                    strict,
                )

    if combined_path and combined_path.exists():
        combined_standard, combined_sampling = load_combined_baselines(
            combined_path,
            strict=strict,
        )
        fill_standard_from_fallback(standard_records, combined_standard)
        fill_sampling_from_scan(sampling_records, combined_sampling)

    return standard_records, sampling_records


def load_combined_baselines(
    path: Path,
    strict: bool = False,
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    """Load a manual combined baseline CSV containing Y_base and Y_samp."""
    rows, fieldnames = read_csv_rows(path)
    standard_records: dict[tuple[str, str], dict[str, Any]] = {}
    sampling_records: dict[tuple[str, str], dict[str, Any]] = {}
    if not rows:
        return standard_records, sampling_records

    if not (is_combined_baseline_format(fieldnames) or is_compact_baseline_format(fieldnames)):
        logger.warning(f"Unexpected combined baseline CSV schema: {path}")

    for row in rows:
        merge_standard_record(standard_records, make_standard_record(row, path), strict)
        merge_sampling_record(sampling_records, make_sampling_record(row, path), strict)

    return standard_records, sampling_records


def select_primary_metric(
    metrics: dict[str, Any],
    target: str,
) -> tuple[str, float] | None:
    """Select the higher-is-better primary metric from a metrics dictionary."""
    if not metrics:
        return None

    priority = []
    target_lower = target.lower()
    if target_lower in PRIMARY_METRIC_PRIORITY:
        priority.extend(PRIMARY_METRIC_PRIORITY[target_lower])
    priority.extend(GENERIC_METRIC_PRIORITY)

    for wanted in priority:
        for metric_name, value in metrics.items():
            metric_lower = metric_name.lower()
            parsed = safe_float(value)
            if parsed is not None and (wanted == metric_lower or wanted in metric_lower):
                return metric_name, parsed

    for metric_name, value in metrics.items():
        parsed = safe_float(value)
        if parsed is not None:
            return metric_name, parsed

    return None


def infer_target_and_scenario(
    data: dict[str, Any],
    source_path: Path,
) -> tuple[str, str]:
    """Infer target and load scenario from JSON data and result path."""
    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    target = clean_text(data.get("target") or metadata.get("target")).lower()
    load_scenario = clean_text(
        data.get("load_scenario")
        or data.get("scenario")
        or metadata.get("load_scenario")
        or metadata.get("scenario")
    ).lower()

    parts = [part.lower() for part in source_path.parts]
    if not target:
        for part in parts:
            if part in TARGETS:
                target = part
                break

    if not load_scenario:
        for part in parts:
            if part in SCENARIO_ALIASES:
                load_scenario = SCENARIO_ALIASES[part]
                break

    return target, load_scenario


def metric_unit(primary_metric_name: str, target: str) -> str:
    """Infer a compact unit label for the baseline metric."""
    metric = primary_metric_name.lower()
    target = target.lower()
    if "fps" in metric or target == "libvpx":
        return "fps"
    if "transaction" in metric or "tps" in metric or target == "postgresql":
        return "tps"
    if "request" in metric or "rps" in metric or target == "nginx":
        return "rps"
    return ""


def extract_standard_record_from_json(
    data: dict[str, Any],
    source_path: Path,
) -> dict[str, Any] | None:
    """Extract a standard/default baseline record from supported JSON outputs."""
    target, load_scenario = infer_target_and_scenario(data, source_path)
    if not target or not load_scenario:
        return None

    primary_metric_name = ""
    y_base = safe_float(data.get("primary_metric"))

    metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
    if y_base is None:
        selected = select_primary_metric(metrics, target)
        if selected:
            primary_metric_name, y_base = selected
    elif metrics:
        selected = select_primary_metric(metrics, target)
        primary_metric_name = selected[0] if selected else "primary_metric"
    else:
        primary_metric_name = clean_text(data.get("primary_metric_name")) or "primary_metric"

    if y_base is None:
        for result in data.get("results", []):
            if not isinstance(result, dict):
                continue
            if result.get("success") is False:
                continue
            result_metrics = result.get("metrics")
            if not isinstance(result_metrics, dict):
                continue
            selected = select_primary_metric(result_metrics, target)
            if selected:
                primary_metric_name, y_base = selected
                break

    if y_base is None:
        return None

    return {
        "target": target,
        "load_scenario": load_scenario,
        "primary_metric_name": primary_metric_name,
        "baseline_metric_unit": metric_unit(primary_metric_name, target),
        "Y_base": y_base,
        "standard_source_path": str(source_path),
    }


def extract_sampling_record_from_json(data: dict[str, Any], source_path: Path) -> dict[str, Any] | None:
    """Extract a sampling baseline record from supported JSON shapes."""
    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}

    target, load_scenario = infer_target_and_scenario(data, source_path)
    target = target or clean_text(metadata.get("target"))
    load_scenario = (
        load_scenario
        or data.get("load_scenario")
        or data.get("scenario")
        or metadata.get("load_scenario")
        or metadata.get("scenario")
    )
    y_samp = (
        safe_float(data.get("best_metric"))
        if data.get("best_metric") not in (None, "")
        else None
    )
    if y_samp is None:
        y_samp = safe_float(data.get("best_primary_metric"))
    if y_samp is None:
        y_samp = safe_float(summary.get("best_metric"))
    if y_samp is None:
        y_samp = safe_float(summary.get("best_primary_metric"))

    if not target or not load_scenario or y_samp is None:
        return None

    best_iteration = data.get("best_iteration")
    if best_iteration in (None, ""):
        best_iteration = summary.get("best_iteration")

    time_budget = data.get("time_limit_seconds")
    if time_budget in (None, ""):
        time_budget = data.get("time_budget_seconds")
    if time_budget in (None, "") and data.get("time_limit_minutes") not in (None, ""):
        parsed_minutes = safe_float(data.get("time_limit_minutes"))
        if parsed_minutes is not None:
            time_budget = parsed_minutes * 60
    if time_budget in (None, ""):
        time_budget = summary.get("time_limit_seconds")
    if time_budget in (None, ""):
        time_budget = summary.get("time_budget_seconds")
    if time_budget in (None, ""):
        time_budget = data.get("total_duration_seconds")

    return {
        "target": clean_text(target),
        "load_scenario": clean_text(load_scenario),
        "primary_metric_name": clean_text(data.get("primary_metric_name"))
        or clean_text(summary.get("primary_metric_name")),
        "Y_samp": y_samp,
        "sampling_best_iteration": safe_int(best_iteration),
        "sampling_time_budget_seconds": safe_float(time_budget),
        "sampling_source_path": str(source_path),
    }


def scan_standard_results(root: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Recursively scan default-baseline JSON outputs."""
    records: dict[tuple[str, str], dict[str, Any]] = {}
    if not root.exists():
        logger.warning(f"Baseline results root not found: {root}")
        return records

    for json_path in root.rglob("*.json"):
        path_lower = str(json_path).lower()
        if "baseline_results" not in path_lower:
            continue
        if not (
            json_path.name == "default_baseline_results.json"
            or "/default_deploy/" in path_lower
            or "/baseline_deploy/" in path_lower
        ):
            continue
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(f"Skipping unreadable standard baseline JSON {json_path}: {exc}")
            continue
        if not isinstance(data, dict):
            continue

        record = extract_standard_record_from_json(data, json_path)
        if record:
            merge_standard_record(records, record, strict=False)

    return records


def scan_sampling_results(root: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Recursively scan JSON files for random-sampling baseline summaries."""
    records: dict[tuple[str, str], dict[str, Any]] = {}
    if not root.exists():
        logger.warning(f"Sampling results root not found: {root}")
        return records

    for json_path in root.rglob("*.json"):
        path_lower = str(json_path).lower()
        if "test_results" in path_lower or json_path.name == "optimization_history.json":
            continue
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(f"Skipping unreadable sampling JSON {json_path}: {exc}")
            continue

        if not isinstance(data, dict):
            continue

        record = extract_sampling_record_from_json(data, json_path)
        if record:
            merge_sampling_record(
                records,
                record,
                strict=False,
                duplicate_error=False,
            )

    return records


def fill_standard_from_fallback(
    standard_records: dict[tuple[str, str], dict[str, Any]],
    fallback_records: dict[tuple[str, str], dict[str, Any]],
) -> None:
    """Use fallback standard baselines only for missing combinations."""
    for key, record in fallback_records.items():
        if key not in standard_records:
            standard_records[key] = record


def fill_sampling_from_scan(
    sampling_records: dict[tuple[str, str], dict[str, Any]],
    scanned_records: dict[tuple[str, str], dict[str, Any]],
) -> None:
    """Use scanned sampling baselines only for combinations missing in CSV."""
    for key, record in scanned_records.items():
        if key not in sampling_records:
            sampling_records[key] = record


def compute_delta(value: float | None, baseline: float | None) -> tuple[Any, Any]:
    """Compute absolute and relative deltas, leaving missing values empty."""
    if value is None or baseline is None:
        return "", ""

    delta_abs = value - baseline
    if baseline == 0:
        return delta_abs, ""
    return delta_abs, delta_abs / abs(baseline)


def build_baseline_rows(
    run_rows: list[dict[str, str]],
    standard_records: dict[tuple[str, str], dict[str, Any]],
    sampling_records: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build rows for baselines.csv."""
    run_keys: set[tuple[str, str]] = set()
    run_metric_names: dict[tuple[str, str], str] = {}
    for row in run_rows:
        key = baseline_key(row.get("target"), row.get("load_scenario"))
        run_keys.add(key)
        if key not in run_metric_names and clean_text(row.get("primary_metric_name")):
            run_metric_names[key] = clean_text(row.get("primary_metric_name"))

    keys = run_keys | set(standard_records.keys()) | set(sampling_records.keys())
    baseline_rows = []
    for key in sorted(keys):
        standard = standard_records.get(key, {})
        sampling = sampling_records.get(key, {})
        target = standard.get("target") or sampling.get("target") or key[0]
        load_scenario = standard.get("load_scenario") or sampling.get("load_scenario") or key[1]
        primary_metric_name = (
            standard.get("primary_metric_name")
            or sampling.get("primary_metric_name")
            or run_metric_names.get(key, "")
        )
        y_base = standard.get("Y_base")
        y_samp = sampling.get("Y_samp")
        baseline_rows.append({
            "target": target,
            "load_scenario": load_scenario,
            "primary_metric_name": primary_metric_name,
            "baseline_metric_unit": standard.get("baseline_metric_unit", ""),
            "Y_base": y_base if y_base is not None else "",
            "Y_samp": y_samp if y_samp is not None else "",
            "sampling_best_iteration": sampling.get("sampling_best_iteration")
            if sampling.get("sampling_best_iteration") is not None else "",
            "sampling_time_budget_seconds": sampling.get("sampling_time_budget_seconds")
            if sampling.get("sampling_time_budget_seconds") is not None else "",
            "standard_source_path": standard.get("standard_source_path", ""),
            "sampling_source_path": sampling.get("sampling_source_path", ""),
            "has_standard_baseline": y_base is not None,
            "has_sampling_baseline": y_samp is not None,
        })

    return baseline_rows


def sort_run_index(value: Any) -> int:
    """Parse run_index for stable numeric sorting."""
    parsed = safe_int(value)
    return parsed if parsed is not None else 0


def build_comparison_rows(
    run_rows: list[dict[str, str]],
    standard_records: dict[tuple[str, str], dict[str, Any]],
    sampling_records: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build rows for baseline_comparisons.csv."""
    comparison_rows = []
    for row in run_rows:
        key = baseline_key(row.get("target"), row.get("load_scenario"))
        standard = standard_records.get(key, {})
        sampling = sampling_records.get(key, {})
        y_final = safe_float(row.get("Y_final"))
        y_base = standard.get("Y_base")
        y_samp = sampling.get("Y_samp")
        delta_abs_base, delta_rel_base = compute_delta(y_final, y_base)
        delta_abs_samp, delta_rel_samp = compute_delta(y_final, y_samp)

        comparison_rows.append({
            "run_id": clean_text(row.get("run_id")),
            "run_dir": clean_text(row.get("run_dir")),
            "target": clean_text(row.get("target")),
            "load_scenario": clean_text(row.get("load_scenario")),
            "condition": clean_text(row.get("condition")),
            "run_index": clean_text(row.get("run_index")),
            "primary_metric_name": clean_text(row.get("primary_metric_name")),
            "Y_final": y_final if y_final is not None else "",
            "Y_base": y_base if y_base is not None else "",
            "Y_samp": y_samp if y_samp is not None else "",
            "delta_abs_base": delta_abs_base,
            "delta_rel_base": delta_rel_base,
            "delta_abs_samp": delta_abs_samp,
            "delta_rel_samp": delta_rel_samp,
            "has_standard_baseline": y_base is not None,
            "has_sampling_baseline": y_samp is not None,
        })

    comparison_rows.sort(
        key=lambda r: (
            r["target"],
            r["load_scenario"],
            r["condition"],
            sort_run_index(r["run_index"]),
        )
    )
    return comparison_rows


def validate_strict(
    run_rows: list[dict[str, str]],
    standard_records: dict[tuple[str, str], dict[str, Any]],
    sampling_records: dict[tuple[str, str], dict[str, Any]],
) -> None:
    """Apply strict-mode checks that depend on run-level data."""
    errors = []
    for row in run_rows:
        key = baseline_key(row.get("target"), row.get("load_scenario"))
        run_id = clean_text(row.get("run_id"))
        if safe_float(row.get("Y_final")) is None:
            errors.append(f"Run {run_id} has missing Y_final")
        if standard_records.get(key, {}).get("Y_base") is None:
            errors.append(f"Run {run_id} has no matching standard baseline")
        if sampling_records.get(key, {}).get("Y_samp") is None:
            errors.append(f"Run {run_id} has no matching sampling baseline")

    if errors:
        raise ValueError("; ".join(errors))


def baseline_value_counts(
    baseline_rows: list[dict[str, Any]]
) -> tuple[int, int, int]:
    """Count baseline rows with standard, sampling, and both values."""
    y_base_count = sum(1 for row in baseline_rows if row["Y_base"] != "")
    y_samp_count = sum(1 for row in baseline_rows if row["Y_samp"] != "")
    both_count = sum(1 for row in baseline_rows if row["Y_base"] != "" and row["Y_samp"] != "")
    return y_base_count, y_samp_count, both_count


def validate_strict_outputs(
    baseline_rows: list[dict[str, Any]],
    comparison_rows: list[dict[str, Any]],
) -> None:
    """Apply strict-mode checks that depend on generated rows."""
    errors = []
    y_base_count, y_samp_count, _ = baseline_value_counts(baseline_rows)

    if y_base_count == 0 and y_samp_count == 0:
        errors.append("No baseline values found")

    for row in baseline_rows:
        label = f"{row['target']}/{row['load_scenario']}"
        if row["Y_base"] == "":
            errors.append(f"Missing Y_base for baseline row {label}")
        if row["Y_samp"] == "":
            errors.append(f"Missing Y_samp for baseline row {label}")

    for row in comparison_rows:
        run_id = row["run_id"]
        if row["delta_abs_base"] == "":
            errors.append(f"Run {run_id} has empty delta_abs_base")
        if row["delta_abs_samp"] == "":
            errors.append(f"Run {run_id} has empty delta_abs_samp")

    if errors:
        raise ValueError("; ".join(errors))


def write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    """Write rows to a UTF-8 CSV file."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def build_baseline_comparisons(
    run_metrics_path: Path,
    standard_baselines_path: Path,
    sampling_baselines_path: Path,
    output_dir: Path,
    combined_baselines_path: Path | None = None,
    sampling_results_root: Path | None = None,
    auto_scan_results_final: bool = False,
    strict: bool = False,
) -> tuple[Path, Path]:
    """Build baselines.csv and baseline_comparisons.csv."""
    logger.info(f"Loading run metrics from {run_metrics_path}")
    run_rows = load_run_metrics(run_metrics_path)
    logger.info(f"Loaded {len(run_rows)} run metric rows")

    standard_records, sampling_records = load_baseline_references(
        standard_baselines_path,
        sampling_baselines_path,
        combined_path=combined_baselines_path,
        strict=strict,
    )

    scanner_root = sampling_results_root
    if scanner_root is None and auto_scan_results_final and Path("results_final").exists():
        scanner_root = Path("results_final")

    if scanner_root is not None:
        scanned_standard_records = scan_standard_results(scanner_root)
        scanned_sampling_records = scan_sampling_results(scanner_root)
        fill_standard_from_fallback(standard_records, scanned_standard_records)
        fill_sampling_from_scan(sampling_records, scanned_sampling_records)

    if strict:
        validate_strict(run_rows, standard_records, sampling_records)

    baseline_rows = build_baseline_rows(run_rows, standard_records, sampling_records)
    comparison_rows = build_comparison_rows(run_rows, standard_records, sampling_records)

    y_base_count, y_samp_count, both_count = baseline_value_counts(baseline_rows)
    if y_base_count == 0 and y_samp_count == 0:
        message = "WARNING: No baseline values found. FF2 comparisons cannot be computed."
        print(message)
        logger.warning(message)

    if strict:
        validate_strict_outputs(baseline_rows, comparison_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    baselines_path = output_dir / "baselines.csv"
    comparisons_path = output_dir / "baseline_comparisons.csv"
    write_csv(baselines_path, BASELINES_COLUMNS, baseline_rows)
    write_csv(comparisons_path, COMPARISON_COLUMNS, comparison_rows)

    missing_standard = sum(1 for row in comparison_rows if not row["has_standard_baseline"])
    missing_sampling = sum(1 for row in comparison_rows if not row["has_sampling_baseline"])
    combo_count = len({
        baseline_key(row["target"], row["load_scenario"])
        for row in baseline_rows
    })

    print("\n=== Baseline Comparison Summary ===")
    print(f"Run metric rows: {len(run_rows)}")
    print(f"Baseline rows: {len(baseline_rows)}")
    print(f"Comparison rows: {len(comparison_rows)}")
    print(f"Target/load_scenario baseline combinations: {combo_count}")
    print(f"Rows with Y_base: {y_base_count}")
    print(f"Rows with Y_samp: {y_samp_count}")
    print(f"Rows with both baselines: {both_count}")
    print(f"Missing standard baselines: {missing_standard}")
    print(f"Missing sampling baselines: {missing_sampling}")
    print(f"Baselines output: {baselines_path}")
    print(f"Comparisons output: {comparisons_path}")

    if len(baseline_rows) != 9:
        logger.warning(
            f"Expected 9 baseline rows for complete thesis matrix, got {len(baseline_rows)}"
        )
    if len(comparison_rows) != 90:
        logger.warning(
            "Expected 90 comparison rows for complete thesis matrix, "
            f"got {len(comparison_rows)}"
        )

    return baselines_path, comparisons_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build baseline reference and comparison CSVs"
    )
    parser.add_argument(
        "--run-metrics",
        type=str,
        default="evaluation/out/run_metrics.csv",
        help="Path to run_metrics.csv",
    )
    parser.add_argument(
        "--standard-baselines",
        type=str,
        default="evaluation/input/standard_baselines.csv",
        help="Path to standard baseline CSV",
    )
    parser.add_argument(
        "--sampling-baselines",
        type=str,
        default="evaluation/input/sampling_baselines.csv",
        help="Path to sampling baseline CSV",
    )
    parser.add_argument(
        "--combined-baselines",
        type=str,
        default="evaluation/input/baselines_manual.csv",
        help="Optional combined baseline CSV with both standard and sampling values",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="evaluation/out",
        help="Directory for output CSV files",
    )
    parser.add_argument(
        "--sampling-results-root",
        type=str,
        default=None,
        help="Optional root directory for random-sampling JSON outputs",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on missing run baselines, missing Y_final, or duplicate CSV baselines",
    )

    args = parser.parse_args()
    sampling_root = Path(args.sampling_results_root) if args.sampling_results_root else None

    build_baseline_comparisons(
        run_metrics_path=Path(args.run_metrics),
        standard_baselines_path=Path(args.standard_baselines),
        sampling_baselines_path=Path(args.sampling_baselines),
        output_dir=Path(args.output_dir),
        combined_baselines_path=Path(args.combined_baselines),
        sampling_results_root=sampling_root,
        auto_scan_results_final=True,
        strict=args.strict,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
