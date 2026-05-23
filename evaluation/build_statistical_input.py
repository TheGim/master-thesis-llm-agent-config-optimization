#!/usr/bin/env python3
"""
Build the run-level input table for later statistical tests.

This module only merges and normalizes existing run-level metrics.

Usage:
    python -m evaluation.build_statistical_input \
        --run-metrics evaluation/out/run_metrics.csv \
        --baseline-comparisons evaluation/out/baseline_comparisons.csv \
        --output evaluation/out/statistical_input.csv \
        --manifest evaluation/out/statistical_input_manifest.json \
        --strict
"""

import argparse
import csv
import json
import logging
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


RUN_METRICS_REQUIRED_COLUMNS = [
    "run_id",
    "run_dir",
    "target",
    "load_scenario",
    "condition",
    "run_index",
    "primary_metric_name",
    "total_iterations",
    "successful_iterations",
    "failed_iterations_total",
    "T_first",
    "success_within_3_iterations",
    "N_fail",
    "N_rec_until_first_success",
    "N_rec_total",
    "D_debug_total",
    "C_max",
    "Y_initial",
    "Y_final",
    "best_iteration",
    "final_iteration",
    "final_iteration_metric",
    "converged",
    "T_tau_95",
    "mean_delta",
    "median_delta",
    "positive_delta_share",
    "negative_delta_share",
    "zero_delta_share",
    "best_delta",
    "worst_delta",
    "mean_system_load_cpu_percent",
    "mean_system_load_memory_percent",
    "mean_system_load_load_1min",
    "changed_parameters_count_total",
    "changed_parameters_unique",
    "changed_parameters_unique_count",
]

BASELINE_REQUIRED_COLUMNS = [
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

STATISTICAL_INPUT_COLUMNS = [
    # Identifiers
    "run_id",
    "run_dir",
    "target",
    "load_scenario",
    "condition",
    "run_index",
    "primary_metric_name",
    # Run status
    "run_status",
    "initial_configuration_success",
    "has_post_baseline_iteration",
    "has_post_baseline_success",
    "optimization_completed",
    "valid_for_ff1",
    "valid_for_ff2",
    "valid_for_ff3_delta",
    "partial_run_reason",
    # FF1
    "T_first",
    "success_within_3_iterations",
    "N_fail",
    "failed_iterations_total",
    "N_rec_until_first_success",
    "N_rec_total",
    "has_recovery",
    "D_debug_total",
    "has_debugging",
    "C_max",
    "config_changed",
    # FF2
    "Y_initial",
    "Y_final",
    "Y_base",
    "Y_samp",
    "delta_abs_base",
    "delta_rel_base",
    "delta_abs_samp",
    "delta_rel_samp",
    "has_standard_baseline",
    "has_sampling_baseline",
    # FF3
    "best_iteration",
    "final_iteration",
    "final_iteration_metric",
    "total_iterations",
    "successful_iterations",
    "converged",
    "T_tau_95",
    "mean_delta",
    "median_delta",
    "positive_delta_share",
    "negative_delta_share",
    "zero_delta_share",
    "best_delta",
    "worst_delta",
    # Descriptive/context
    "mean_system_load_cpu_percent",
    "mean_system_load_memory_percent",
    "mean_system_load_load_1min",
    "changed_parameters_count_total",
    "changed_parameters_unique",
    "changed_parameters_unique_count",
]

SHARED_FIELDS = [
    "target",
    "load_scenario",
    "condition",
    "run_index",
    "primary_metric_name",
]

EXPECTED_TARGETS = ["libvpx", "nginx", "postgresql"]
EXPECTED_LOAD_SCENARIOS = ["idle", "moderate", "high"]
EXPECTED_CONDITIONS = ["no_pm", "pm"]
EXPECTED_ROW_COUNT = 90
EXPECTED_GROUP_SIZE = 5


def clean_text(value: Any) -> str:
    """Return a stripped string, treating None as missing."""
    if value is None:
        return ""
    return str(value).strip()


def is_missing(value: Any) -> bool:
    """Return True if a CSV value is missing."""
    return value is None or clean_text(value) == ""


def safe_float(value: Any) -> float | None:
    """Parse a float, treating empty strings as missing."""
    if is_missing(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_int(value: Any) -> int | None:
    """Parse an integer, treating empty strings as missing."""
    if is_missing(value):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def normalize_bool(value: Any, missing: str = "false") -> str:
    """Normalize common boolean spellings to lowercase true/false."""
    if is_missing(value):
        return missing
    text = clean_text(value).lower()
    if text in {"true", "1", "yes", "y"}:
        return "true"
    if text in {"false", "0", "no", "n"}:
        return "false"
    return missing


def bool_from_positive_number(value: Any) -> str:
    """Return true if value parses to a number greater than zero."""
    parsed = safe_float(value)
    return "true" if parsed is not None and parsed > 0 else "false"


def bool_from_greater_than_one(value: Any) -> str:
    """Return true if value parses to a number greater than one."""
    parsed = safe_float(value)
    return "true" if parsed is not None and parsed > 1 else "false"


def bool_text(value: bool) -> str:
    """Return lowercase CSV boolean text."""
    return "true" if value else "false"


def normalize_changed_parameters(value: Any, warnings: list[str]) -> str:
    """Store changed_parameters_unique as a compact JSON string."""
    if is_missing(value):
        return ""
    text = clean_text(value)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        warnings.append("changed_parameters_unique contains invalid JSON")
        return text
    return json.dumps(parsed, separators=(",", ":"), ensure_ascii=False)


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV file with UTF-8 encoding."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def validate_columns(
    fieldnames: list[str],
    required_columns: list[str],
    label: str,
    warnings: list[str],
    strict: bool,
) -> None:
    """Validate that required input columns are present."""
    missing = [col for col in required_columns if col not in fieldnames]
    if missing:
        message = f"{label} missing required columns: {', '.join(missing)}"
        handle_validation_issue(message, warnings, strict)


def handle_validation_issue(message: str, warnings: list[str], strict: bool) -> None:
    """Raise in strict mode, otherwise collect and log a warning."""
    if strict:
        raise ValueError(message)
    warnings.append(message)
    logger.warning(message)


def index_by_run_id(
    rows: list[dict[str, str]],
    label: str,
    warnings: list[str],
    strict: bool,
) -> dict[str, dict[str, str]]:
    """Index rows by run_id and validate uniqueness."""
    result: dict[str, dict[str, str]] = {}
    seen_counts: Counter[str] = Counter()

    for row in rows:
        run_id = clean_text(row.get("run_id"))
        seen_counts[run_id] += 1
        if run_id not in result:
            result[run_id] = row

    duplicates = sorted(run_id for run_id, count in seen_counts.items() if count > 1)
    if duplicates:
        handle_validation_issue(
            f"{label} contains duplicate run_id values: {', '.join(duplicates)}",
            warnings,
            strict,
        )

    return result


def compare_float_strings(left: Any, right: Any) -> bool:
    """Compare numeric CSV values while preserving missing mismatch behavior."""
    left_num = safe_float(left)
    right_num = safe_float(right)
    if left_num is None or right_num is None:
        return clean_text(left) == clean_text(right)
    return abs(left_num - right_num) <= 1e-9


def validate_join(
    run_rows: list[dict[str, str]],
    baseline_rows: list[dict[str, str]],
    run_index: dict[str, dict[str, str]],
    baseline_index: dict[str, dict[str, str]],
    warnings: list[str],
    strict: bool,
) -> None:
    """Validate run_id coverage and shared field consistency."""
    run_ids = set(run_index)
    baseline_ids = set(baseline_index)

    missing_in_baseline = sorted(run_ids - baseline_ids)
    if missing_in_baseline:
        handle_validation_issue(
            "run_id values missing from baseline_comparisons.csv: "
            + ", ".join(missing_in_baseline),
            warnings,
            strict,
        )

    missing_in_run_metrics = sorted(baseline_ids - run_ids)
    if missing_in_run_metrics:
        handle_validation_issue(
            "run_id values missing from run_metrics.csv: "
            + ", ".join(missing_in_run_metrics),
            warnings,
            strict,
        )

    for run_id in sorted(run_ids & baseline_ids):
        run_row = run_index[run_id]
        baseline_row = baseline_index[run_id]
        for field in SHARED_FIELDS:
            if clean_text(run_row.get(field)) != clean_text(baseline_row.get(field)):
                handle_validation_issue(
                    f"run_id {run_id} has mismatched {field}: "
                    f"run_metrics={clean_text(run_row.get(field))}, "
                    f"baseline_comparisons={clean_text(baseline_row.get(field))}",
                    warnings,
                    strict,
                )
        if not compare_float_strings(run_row.get("Y_final"), baseline_row.get("Y_final")):
            handle_validation_issue(
                f"run_id {run_id} has mismatched Y_final: "
                f"run_metrics={clean_text(run_row.get('Y_final'))}, "
                f"baseline_comparisons={clean_text(baseline_row.get('Y_final'))}",
                warnings,
                strict,
            )

    if strict:
        for row in run_rows:
            run_id = clean_text(row.get("run_id"))
            baseline_row = baseline_index.get(run_id, {})
            strict_required_values = [
                ("Y_final", row.get("Y_final")),
                ("Y_base", baseline_row.get("Y_base")),
                ("Y_samp", baseline_row.get("Y_samp")),
                ("delta_abs_base", baseline_row.get("delta_abs_base")),
                ("delta_abs_samp", baseline_row.get("delta_abs_samp")),
            ]
            for field, value in strict_required_values:
                if is_missing(value):
                    raise ValueError(f"run_id {run_id} has missing {field}")


def derive_run_status_fields(
    run_row: dict[str, str],
    baseline_row: dict[str, str],
) -> dict[str, str]:
    """Derive status and per-question validity fields without changing core metrics."""
    total_iterations = safe_int(run_row.get("total_iterations"))
    successful_iterations = safe_int(run_row.get("successful_iterations"))

    initial_configuration_success = not is_missing(run_row.get("T_first"))
    has_post_baseline_iteration = total_iterations is not None and total_iterations > 1
    has_post_baseline_success = (
        has_post_baseline_iteration
        and successful_iterations is not None
        and successful_iterations > 1
    )
    optimization_completed = has_post_baseline_success

    if optimization_completed:
        run_status = "complete"
    elif initial_configuration_success:
        run_status = "partial"
    else:
        run_status = "failed"

    valid_for_ff1 = initial_configuration_success
    valid_for_ff2 = (
        not is_missing(run_row.get("Y_final"))
        and not is_missing(baseline_row.get("Y_base"))
        and not is_missing(baseline_row.get("Y_samp"))
    )
    valid_for_ff3_delta = (
        not is_missing(run_row.get("mean_delta"))
        and has_post_baseline_success
    )
    partial_run_reason = (
        "initial benchmark succeeded, but no successful post-baseline optimization iteration was recorded"
        if run_status == "partial"
        else ""
    )

    return {
        "run_status": run_status,
        "initial_configuration_success": bool_text(initial_configuration_success),
        "has_post_baseline_iteration": bool_text(has_post_baseline_iteration),
        "has_post_baseline_success": bool_text(has_post_baseline_success),
        "optimization_completed": bool_text(optimization_completed),
        "valid_for_ff1": bool_text(valid_for_ff1),
        "valid_for_ff2": bool_text(valid_for_ff2),
        "valid_for_ff3_delta": bool_text(valid_for_ff3_delta),
        "partial_run_reason": partial_run_reason,
    }


def build_output_row(
    run_row: dict[str, str],
    baseline_row: dict[str, str] | None,
    warnings: list[str],
) -> dict[str, Any]:
    """Merge one run_metrics row with its baseline comparison row."""
    baseline_row = baseline_row or {}
    status_fields = derive_run_status_fields(run_row, baseline_row)
    return {
        "run_id": clean_text(run_row.get("run_id")),
        "run_dir": clean_text(run_row.get("run_dir")),
        "target": clean_text(run_row.get("target")),
        "load_scenario": clean_text(run_row.get("load_scenario")),
        "condition": clean_text(run_row.get("condition")),
        "run_index": clean_text(run_row.get("run_index")),
        "primary_metric_name": clean_text(run_row.get("primary_metric_name")),
        # Run status
        **status_fields,
        # FF1
        "T_first": clean_text(run_row.get("T_first")),
        "success_within_3_iterations": normalize_bool(
            run_row.get("success_within_3_iterations"),
            missing="false",
        ),
        "N_fail": clean_text(run_row.get("N_fail")),
        "failed_iterations_total": clean_text(run_row.get("failed_iterations_total")),
        "N_rec_until_first_success": clean_text(run_row.get("N_rec_until_first_success")),
        "N_rec_total": clean_text(run_row.get("N_rec_total")),
        "has_recovery": bool_from_positive_number(run_row.get("N_rec_total")),
        "D_debug_total": clean_text(run_row.get("D_debug_total")),
        "has_debugging": bool_from_positive_number(run_row.get("D_debug_total")),
        "C_max": clean_text(run_row.get("C_max")),
        "config_changed": bool_from_greater_than_one(run_row.get("C_max")),
        # FF2
        "Y_initial": clean_text(run_row.get("Y_initial")),
        "Y_final": clean_text(run_row.get("Y_final")),
        "Y_base": clean_text(baseline_row.get("Y_base")),
        "Y_samp": clean_text(baseline_row.get("Y_samp")),
        "delta_abs_base": clean_text(baseline_row.get("delta_abs_base")),
        "delta_rel_base": clean_text(baseline_row.get("delta_rel_base")),
        "delta_abs_samp": clean_text(baseline_row.get("delta_abs_samp")),
        "delta_rel_samp": clean_text(baseline_row.get("delta_rel_samp")),
        "has_standard_baseline": normalize_bool(
            baseline_row.get("has_standard_baseline"),
            missing="false",
        ),
        "has_sampling_baseline": normalize_bool(
            baseline_row.get("has_sampling_baseline"),
            missing="false",
        ),
        # FF3
        "best_iteration": clean_text(run_row.get("best_iteration")),
        "final_iteration": clean_text(run_row.get("final_iteration")),
        "final_iteration_metric": clean_text(run_row.get("final_iteration_metric")),
        "total_iterations": clean_text(run_row.get("total_iterations")),
        "successful_iterations": clean_text(run_row.get("successful_iterations")),
        "converged": normalize_bool(run_row.get("converged"), missing=""),
        "T_tau_95": clean_text(run_row.get("T_tau_95")),
        "mean_delta": clean_text(run_row.get("mean_delta")),
        "median_delta": clean_text(run_row.get("median_delta")),
        "positive_delta_share": clean_text(run_row.get("positive_delta_share")),
        "negative_delta_share": clean_text(run_row.get("negative_delta_share")),
        "zero_delta_share": clean_text(run_row.get("zero_delta_share")),
        "best_delta": clean_text(run_row.get("best_delta")),
        "worst_delta": clean_text(run_row.get("worst_delta")),
        # Descriptive/context
        "mean_system_load_cpu_percent": clean_text(run_row.get("mean_system_load_cpu_percent")),
        "mean_system_load_memory_percent": clean_text(run_row.get("mean_system_load_memory_percent")),
        "mean_system_load_load_1min": clean_text(run_row.get("mean_system_load_load_1min")),
        "changed_parameters_count_total": clean_text(run_row.get("changed_parameters_count_total")),
        "changed_parameters_unique": normalize_changed_parameters(
            run_row.get("changed_parameters_unique"),
            warnings,
        ),
        "changed_parameters_unique_count": clean_text(run_row.get("changed_parameters_unique_count")),
    }


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Sort statistical rows by target, scenario, condition, and run index."""
    run_idx = safe_int(row.get("run_index"))
    return (
        clean_text(row.get("target")),
        clean_text(row.get("load_scenario")),
        clean_text(row.get("condition")),
        run_idx if run_idx is not None else 0,
    )


def group_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Count rows by target/load_scenario/condition."""
    counts: Counter[str] = Counter()
    for row in rows:
        key = "|".join([
            clean_text(row.get("target")),
            clean_text(row.get("load_scenario")),
            clean_text(row.get("condition")),
        ])
        counts[key] += 1
    return dict(sorted(counts.items()))


def expected_group_keys() -> list[str]:
    """Return expected thesis-matrix group keys."""
    return [
        f"{target}|{scenario}|{condition}"
        for target in EXPECTED_TARGETS
        for scenario in EXPECTED_LOAD_SCENARIOS
        for condition in EXPECTED_CONDITIONS
    ]


def missing_values_summary(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Count missing values for every output column."""
    return {
        column: sum(1 for row in rows if is_missing(row.get(column)))
        for column in STATISTICAL_INPUT_COLUMNS
    }


def validate_output_matrix(
    rows: list[dict[str, Any]],
    warnings: list[str],
    strict: bool,
) -> dict[str, Any]:
    """Validate matrix dimensions and allowed categorical values."""
    counts = group_counts(rows)
    expected_keys = expected_group_keys()
    groups_with_five = sum(1 for key in expected_keys if counts.get(key, 0) == EXPECTED_GROUP_SIZE)

    if len(rows) != EXPECTED_ROW_COUNT:
        handle_validation_issue(
            f"Expected {EXPECTED_ROW_COUNT} output rows, got {len(rows)}",
            warnings,
            strict,
        )

    for row in rows:
        run_id = clean_text(row.get("run_id"))
        target = clean_text(row.get("target"))
        scenario = clean_text(row.get("load_scenario"))
        condition = clean_text(row.get("condition"))
        if target not in EXPECTED_TARGETS:
            handle_validation_issue(
                f"run_id {run_id} has unexpected target: {target}",
                warnings,
                strict,
            )
        if scenario not in EXPECTED_LOAD_SCENARIOS:
            handle_validation_issue(
                f"run_id {run_id} has unexpected load_scenario: {scenario}",
                warnings,
                strict,
            )
        if condition not in EXPECTED_CONDITIONS:
            handle_validation_issue(
                f"run_id {run_id} has unexpected condition: {condition}",
                warnings,
                strict,
            )

    for key in expected_keys:
        if counts.get(key, 0) != EXPECTED_GROUP_SIZE:
            handle_validation_issue(
                f"Expected {EXPECTED_GROUP_SIZE} runs for group {key}, got {counts.get(key, 0)}",
                warnings,
                strict,
            )

    return {
        "group_counts": counts,
        "expected_group_count": len(expected_keys),
        "groups_with_exactly_5_runs": groups_with_five,
    }


def ready_for_statistical_tests(
    rows: list[dict[str, Any]],
    missing_summary: dict[str, int],
    counts: dict[str, int],
) -> bool:
    """Return whether the output is complete enough for later statistical tests."""
    if len(rows) != EXPECTED_ROW_COUNT:
        return False
    for field in ["Y_final", "Y_base", "Y_samp", "delta_abs_base", "delta_abs_samp"]:
        if missing_summary.get(field, 0) != 0:
            return False
    return all(counts.get(key, 0) == EXPECTED_GROUP_SIZE for key in expected_group_keys())


def ready_for_delta_tests(rows: list[dict[str, Any]]) -> bool:
    """Return whether FF3 delta-style tests have usable complete-run inputs."""
    valid_count = sum(1 for row in rows if clean_text(row.get("valid_for_ff3_delta")) == "true")
    if valid_count == 0:
        return False

    delta_fields = [
        "mean_delta",
        "median_delta",
        "positive_delta_share",
        "negative_delta_share",
        "zero_delta_share",
        "best_delta",
        "worst_delta",
    ]
    for row in rows:
        if clean_text(row.get("run_status")) == "complete":
            for field in delta_fields:
                if is_missing(row.get(field)):
                    return False
    return True


def run_status_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize run status and per-question validity flags."""
    status_counts = Counter(clean_text(row.get("run_status")) for row in rows)
    status_counts.pop("", None)

    def ids_for_status(status: str) -> list[str]:
        return [
            clean_text(row.get("run_id"))
            for row in rows
            if clean_text(row.get("run_status")) == status
        ]

    return {
        "run_status_counts": dict(sorted(status_counts.items())),
        "partial_runs": ids_for_status("partial"),
        "failed_runs": ids_for_status("failed"),
        "complete_runs": ids_for_status("complete"),
        "valid_for_ff1_count": sum(
            1 for row in rows if clean_text(row.get("valid_for_ff1")) == "true"
        ),
        "valid_for_ff2_count": sum(
            1 for row in rows if clean_text(row.get("valid_for_ff2")) == "true"
        ),
        "valid_for_ff3_delta_count": sum(
            1 for row in rows if clean_text(row.get("valid_for_ff3_delta")) == "true"
        ),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write statistical_input.csv."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=STATISTICAL_INPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Write statistical_input_manifest.json."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")


def build_statistical_input(
    run_metrics_path: Path,
    baseline_comparisons_path: Path,
    output_path: Path,
    manifest_path: Path,
    strict: bool = False,
) -> tuple[Path, Path]:
    """Build statistical_input.csv and its manifest."""
    validation_warnings: list[str] = []

    run_fieldnames, run_rows = read_csv_rows(run_metrics_path)
    baseline_fieldnames, baseline_rows = read_csv_rows(baseline_comparisons_path)
    validate_columns(run_fieldnames, RUN_METRICS_REQUIRED_COLUMNS, "run_metrics.csv", validation_warnings, strict)
    validate_columns(
        baseline_fieldnames,
        BASELINE_REQUIRED_COLUMNS,
        "baseline_comparisons.csv",
        validation_warnings,
        strict,
    )

    run_index = index_by_run_id(run_rows, "run_metrics.csv", validation_warnings, strict)
    baseline_index = index_by_run_id(
        baseline_rows,
        "baseline_comparisons.csv",
        validation_warnings,
        strict,
    )
    validate_join(run_rows, baseline_rows, run_index, baseline_index, validation_warnings, strict)

    output_rows = [
        build_output_row(row, baseline_index.get(clean_text(row.get("run_id"))), validation_warnings)
        for row in run_rows
    ]
    output_rows.sort(key=sort_key)

    matrix_info = validate_output_matrix(output_rows, validation_warnings, strict)
    missing_summary = missing_values_summary(output_rows)
    ready = ready_for_statistical_tests(
        output_rows,
        missing_summary,
        matrix_info["group_counts"],
    )
    status_info = run_status_summary(output_rows)
    delta_ready = ready_for_delta_tests(output_rows)

    write_csv(output_path, output_rows)

    targets = sorted({row["target"] for row in output_rows if row["target"]})
    load_scenarios = sorted({row["load_scenario"] for row in output_rows if row["load_scenario"]})
    conditions = sorted({row["condition"] for row in output_rows if row["condition"]})
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_metrics_path": str(run_metrics_path),
        "baseline_comparisons_path": str(baseline_comparisons_path),
        "output_path": str(output_path),
        "total_rows": len(output_rows),
        "targets": targets,
        "load_scenarios": load_scenarios,
        "conditions": conditions,
        "group_counts": matrix_info["group_counts"],
        "missing_values_summary": missing_summary,
        "validation_warnings": validation_warnings,
        "strict_mode": strict,
        "ready_for_statistical_tests": ready,
        "ready_for_delta_tests": delta_ready,
        **status_info,
    }
    write_manifest(manifest_path, manifest)

    print("\n=== Statistical Input Summary ===")
    print(f"run_metrics rows: {len(run_rows)}")
    print(f"baseline_comparisons rows: {len(baseline_rows)}")
    print(f"output rows: {len(output_rows)}")
    print(f"targets: {len(targets)}")
    print(f"load scenarios: {len(load_scenarios)}")
    print(f"conditions: {len(conditions)}")
    print(f"expected groups: {matrix_info['expected_group_count']}")
    print(f"groups with exactly 5 runs: {matrix_info['groups_with_exactly_5_runs']}")
    print(f"missing Y_final: {missing_summary['Y_final']}")
    print(f"missing Y_base: {missing_summary['Y_base']}")
    print(f"missing Y_samp: {missing_summary['Y_samp']}")
    print(f"missing delta_abs_base: {missing_summary['delta_abs_base']}")
    print(f"missing delta_abs_samp: {missing_summary['delta_abs_samp']}")
    print(f"run_status_counts: {status_info['run_status_counts']}")
    print(f"valid_for_ff1: {status_info['valid_for_ff1_count']}")
    print(f"valid_for_ff2: {status_info['valid_for_ff2_count']}")
    print(f"valid_for_ff3_delta: {status_info['valid_for_ff3_delta_count']}")
    print(f"output path: {output_path}")
    print(f"manifest path: {manifest_path}")
    print(f"ready_for_statistical_tests: {str(ready).lower()}")
    print(f"ready_for_delta_tests: {str(delta_ready).lower()}")

    return output_path, manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build run-level statistical input table"
    )
    parser.add_argument(
        "--run-metrics",
        type=str,
        default="evaluation/out/run_metrics.csv",
        help="Path to run_metrics.csv",
    )
    parser.add_argument(
        "--baseline-comparisons",
        type=str,
        default="evaluation/out/baseline_comparisons.csv",
        help="Path to baseline_comparisons.csv",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evaluation/out/statistical_input.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default="evaluation/out/statistical_input_manifest.json",
        help="Output manifest JSON path",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on validation issues",
    )

    args = parser.parse_args()
    build_statistical_input(
        run_metrics_path=Path(args.run_metrics),
        baseline_comparisons_path=Path(args.baseline_comparisons),
        output_path=Path(args.output),
        manifest_path=Path(args.manifest),
        strict=args.strict,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
