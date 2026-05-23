#!/usr/bin/env python3
"""Run compact descriptive FF2 evaluation for chapter 6."""

import argparse
import csv
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DESCRIPTIVE_COLUMNS = [
    "scope",
    "group",
    "target",
    "load_scenario",
    "condition",
    "n",
    "primary_metric_name",
    "Y_base",
    "Y_samp",
    "median_Y_final",
    "mean_Y_final",
    "min_Y_final",
    "max_Y_final",
    "iqr_Y_final",
    "runs_above_base_count",
    "runs_above_base_rate",
    "runs_below_base_count",
    "runs_below_base_rate",
    "runs_equal_base_count",
    "runs_equal_base_rate",
    "median_delta_abs_base",
    "mean_delta_abs_base",
    "min_delta_abs_base",
    "max_delta_abs_base",
    "iqr_delta_abs_base",
    "median_delta_rel_base",
    "mean_delta_rel_base",
    "min_delta_rel_base",
    "max_delta_rel_base",
    "iqr_delta_rel_base",
    "runs_above_samp_count",
    "runs_above_samp_rate",
    "runs_below_samp_count",
    "runs_below_samp_rate",
    "runs_equal_samp_count",
    "runs_equal_samp_rate",
    "median_delta_abs_samp",
    "mean_delta_abs_samp",
    "min_delta_abs_samp",
    "max_delta_abs_samp",
    "iqr_delta_abs_samp",
    "median_delta_rel_samp",
    "mean_delta_rel_samp",
    "min_delta_rel_samp",
    "max_delta_rel_samp",
    "iqr_delta_rel_samp",
    "partial_run_count",
    "notes",
]

REQUIRED_BASELINE_COLUMNS = [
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

REQUIRED_STATISTICAL_COLUMNS = ["run_id", "run_status", "valid_for_ff2", "condition"]

NUMERIC_REQUIRED_COLUMNS = [
    "Y_final",
    "Y_base",
    "Y_samp",
    "delta_abs_base",
    "delta_rel_base",
    "delta_abs_samp",
    "delta_rel_samp",
]

SCOPE_ORDER = [
    "all",
    "by_target",
    "by_load_scenario",
    "by_condition",
    "by_target_load_scenario",
    "by_target_load_scenario_condition",
]

CONDITION_ORDER = {"no_pm": 0, "pm": 1}

NO_SIGNIFICANCE_REASON = (
    "Y_base and Y_samp are aggregated reference values per target/load_scenario, "
    "not independent repeated baseline samples."
)


def safe_float(value: Any) -> float | None:
    """Parse finite floats while preserving missing values as missing."""
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float):
        parsed = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if stripped.lower() in {"", "na", "n/a", "nan", "null", "none"}:
            return None
        try:
            parsed = float(stripped)
        except ValueError:
            return None
    else:
        return None
    return parsed if math.isfinite(parsed) else None


def safe_bool(value: Any) -> bool | None:
    """Parse booleans from CSV values."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    if isinstance(value, str):
        stripped = value.strip().lower()
        if stripped in {"", "na", "n/a", "nan", "null", "none"}:
            return None
        if stripped in {"true", "1", "yes", "y"}:
            return True
        if stripped in {"false", "0", "no", "n"}:
            return False
    return None


def median(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.median(values)


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.fmean(values)


def minimum(values: list[float]) -> float | None:
    if not values:
        return None
    return min(values)


def maximum(values: list[float]) -> float | None:
    if not values:
        return None
    return max(values)


def quantile(values: list[float], probability: float) -> float | None:
    """Linear interpolation quantile using position (n - 1) * probability."""
    if not values:
        return None
    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * probability
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return sorted_values[lower_index]
    weight = position - lower_index
    return sorted_values[lower_index] * (1 - weight) + sorted_values[upper_index] * weight


def iqr(values: list[float]) -> float | None:
    if not values:
        return None
    q1 = quantile(values, 0.25)
    q3 = quantile(values, 0.75)
    if q1 is None or q3 is None:
        return None
    return q3 - q1


def format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.12g}"
    return str(value)


def read_csv_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    if not path.exists():
        raise ValueError(f"Input file not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader), list(reader.fieldnames or [])


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: format_value(row.get(column)) for column in columns})


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def write_markdown(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(content)


def require_columns(fieldnames: list[str], required: list[str], label: str) -> None:
    missing = [column for column in required if column not in fieldnames]
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")


def ensure_unique_run_ids(rows: list[dict[str, str]], label: str) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for row in rows:
        run_id = row.get("run_id", "")
        if run_id in seen:
            duplicates.add(run_id)
        seen.add(run_id)
    if duplicates:
        raise ValueError(f"{label} contains duplicate run_id values: {', '.join(sorted(duplicates))}")


def validate_numeric_value(row: dict[str, Any], column: str) -> None:
    if safe_float(row.get(column)) is None:
        raise ValueError(f"{column} is missing or invalid for included run_id {row.get('run_id')}")


def load_valid_rows(
    baseline_comparisons_path: Path, statistical_input_path: Path | None
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    validation_warnings: list[str] = []
    baseline_rows, baseline_columns = read_csv_rows(baseline_comparisons_path)
    require_columns(baseline_columns, REQUIRED_BASELINE_COLUMNS, "baseline_comparisons.csv")
    ensure_unique_run_ids(baseline_rows, "baseline_comparisons.csv")

    if not baseline_rows:
        raise ValueError("baseline_comparisons.csv contains no data rows")

    if statistical_input_path is None:
        rows = [dict(row) for row in baseline_rows]
    else:
        statistical_rows, statistical_columns = read_csv_rows(statistical_input_path)
        require_columns(statistical_columns, REQUIRED_STATISTICAL_COLUMNS, "statistical_input.csv")
        ensure_unique_run_ids(statistical_rows, "statistical_input.csv")

        baseline_ids = {row["run_id"] for row in baseline_rows}
        statistical_ids = {row["run_id"] for row in statistical_rows}
        if baseline_ids != statistical_ids:
            missing_in_baseline = sorted(statistical_ids - baseline_ids)
            missing_in_statistical = sorted(baseline_ids - statistical_ids)
            details: list[str] = []
            if missing_in_baseline:
                details.append(f"missing in baseline_comparisons.csv: {', '.join(missing_in_baseline[:5])}")
            if missing_in_statistical:
                details.append(f"missing in statistical_input.csv: {', '.join(missing_in_statistical[:5])}")
            raise ValueError("run_id values do not match between input files; " + "; ".join(details))

        statistical_by_run_id = {row["run_id"]: row for row in statistical_rows}
        rows = []
        for baseline_row in baseline_rows:
            statistical_row = statistical_by_run_id[baseline_row["run_id"]]
            if safe_bool(statistical_row.get("valid_for_ff2")) is not True:
                continue
            row = dict(baseline_row)
            row["run_status"] = statistical_row.get("run_status", "")
            if row.get("condition") != statistical_row.get("condition"):
                validation_warnings.append(
                    f"Condition mismatch for {row['run_id']}: baseline={row.get('condition')}, "
                    f"statistical_input={statistical_row.get('condition')}"
                )
            rows.append(row)

    if not rows:
        raise ValueError("No valid FF2 rows found")

    unexpected_conditions = sorted({row.get("condition", "") for row in rows} - {"no_pm", "pm"})
    if unexpected_conditions:
        raise ValueError(f"condition contains values other than no_pm and pm: {', '.join(unexpected_conditions)}")

    for row in rows:
        for column in NUMERIC_REQUIRED_COLUMNS:
            validate_numeric_value(row, column)
        if safe_bool(row.get("has_standard_baseline")) is not True:
            raise ValueError(f"has_standard_baseline is not true for included run_id {row.get('run_id')}")
        if safe_bool(row.get("has_sampling_baseline")) is not True:
            raise ValueError(f"has_sampling_baseline is not true for included run_id {row.get('run_id')}")

    return rows, validation_warnings, baseline_columns


def numeric_values(rows: list[dict[str, Any]], column: str) -> list[float]:
    return [value for row in rows if (value := safe_float(row.get(column))) is not None]


def summary_stats(rows: list[dict[str, Any]], column: str) -> dict[str, float | None]:
    values = numeric_values(rows, column)
    return {
        "median": median(values),
        "mean": mean(values),
        "min": minimum(values),
        "max": maximum(values),
        "iqr": iqr(values),
    }


def comparison_counts(rows: list[dict[str, Any]], delta_column: str) -> dict[str, Any]:
    values = numeric_values(rows, delta_column)
    denominator = len(values)
    above = sum(1 for value in values if value > 0)
    below = sum(1 for value in values if value < 0)
    equal = sum(1 for value in values if value == 0)
    return {
        "above_count": above,
        "above_rate": above / denominator if denominator else None,
        "below_count": below,
        "below_rate": below / denominator if denominator else None,
        "equal_count": equal,
        "equal_rate": equal / denominator if denominator else None,
    }


def single_value(rows: list[dict[str, Any]], column: str) -> Any:
    values = {row.get(column, "") for row in rows}
    if len(values) == 1:
        return next(iter(values))
    return ""


def baseline_value_for_group(rows: list[dict[str, Any]], column: str) -> float | None:
    target_load_pairs = {(row.get("target", ""), row.get("load_scenario", "")) for row in rows}
    if len(target_load_pairs) != 1:
        return None
    values = {safe_float(row.get(column)) for row in rows}
    values.discard(None)
    if len(values) == 1:
        return next(iter(values))
    return None


def descriptive_row(
    rows: list[dict[str, Any]],
    *,
    scope: str,
    group: str,
    target: str = "",
    load_scenario: str = "",
    condition: str = "",
) -> dict[str, Any]:
    y_final = summary_stats(rows, "Y_final")
    delta_abs_base = summary_stats(rows, "delta_abs_base")
    delta_rel_base = summary_stats(rows, "delta_rel_base")
    delta_abs_samp = summary_stats(rows, "delta_abs_samp")
    delta_rel_samp = summary_stats(rows, "delta_rel_samp")
    base_counts = comparison_counts(rows, "delta_abs_base")
    samp_counts = comparison_counts(rows, "delta_abs_samp")
    y_base = baseline_value_for_group(rows, "Y_base")
    y_samp = baseline_value_for_group(rows, "Y_samp")

    notes: list[str] = []
    if y_base is None or y_samp is None:
        notes.append("Y_base/Y_samp omitted for rows spanning multiple target/load_scenario combinations.")
    if not single_value(rows, "primary_metric_name"):
        notes.append("Multiple primary metrics represented.")

    return {
        "scope": scope,
        "group": group,
        "target": target,
        "load_scenario": load_scenario,
        "condition": condition,
        "n": len(rows),
        "primary_metric_name": single_value(rows, "primary_metric_name"),
        "Y_base": y_base,
        "Y_samp": y_samp,
        "median_Y_final": y_final["median"],
        "mean_Y_final": y_final["mean"],
        "min_Y_final": y_final["min"],
        "max_Y_final": y_final["max"],
        "iqr_Y_final": y_final["iqr"],
        "runs_above_base_count": base_counts["above_count"],
        "runs_above_base_rate": base_counts["above_rate"],
        "runs_below_base_count": base_counts["below_count"],
        "runs_below_base_rate": base_counts["below_rate"],
        "runs_equal_base_count": base_counts["equal_count"],
        "runs_equal_base_rate": base_counts["equal_rate"],
        "median_delta_abs_base": delta_abs_base["median"],
        "mean_delta_abs_base": delta_abs_base["mean"],
        "min_delta_abs_base": delta_abs_base["min"],
        "max_delta_abs_base": delta_abs_base["max"],
        "iqr_delta_abs_base": delta_abs_base["iqr"],
        "median_delta_rel_base": delta_rel_base["median"],
        "mean_delta_rel_base": delta_rel_base["mean"],
        "min_delta_rel_base": delta_rel_base["min"],
        "max_delta_rel_base": delta_rel_base["max"],
        "iqr_delta_rel_base": delta_rel_base["iqr"],
        "runs_above_samp_count": samp_counts["above_count"],
        "runs_above_samp_rate": samp_counts["above_rate"],
        "runs_below_samp_count": samp_counts["below_count"],
        "runs_below_samp_rate": samp_counts["below_rate"],
        "runs_equal_samp_count": samp_counts["equal_count"],
        "runs_equal_samp_rate": samp_counts["equal_rate"],
        "median_delta_abs_samp": delta_abs_samp["median"],
        "mean_delta_abs_samp": delta_abs_samp["mean"],
        "min_delta_abs_samp": delta_abs_samp["min"],
        "max_delta_abs_samp": delta_abs_samp["max"],
        "iqr_delta_abs_samp": delta_abs_samp["iqr"],
        "median_delta_rel_samp": delta_rel_samp["median"],
        "mean_delta_rel_samp": delta_rel_samp["mean"],
        "min_delta_rel_samp": delta_rel_samp["min"],
        "max_delta_rel_samp": delta_rel_samp["max"],
        "iqr_delta_rel_samp": delta_rel_samp["iqr"],
        "partial_run_count": sum(1 for row in rows if row.get("run_status") == "partial"),
        "notes": " ".join(notes),
    }


def condition_sort_key(condition: str) -> tuple[int, str]:
    return (CONDITION_ORDER.get(condition, 99), condition)


def generate_descriptive_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output_rows: list[dict[str, Any]] = [
        descriptive_row(rows, scope="all", group="all")
    ]

    for target in sorted({row.get("target", "") for row in rows}):
        target_rows = [row for row in rows if row.get("target", "") == target]
        output_rows.append(
            descriptive_row(target_rows, scope="by_target", group=target, target=target)
        )

    for load_scenario in sorted({row.get("load_scenario", "") for row in rows}):
        load_rows = [row for row in rows if row.get("load_scenario", "") == load_scenario]
        output_rows.append(
            descriptive_row(
                load_rows,
                scope="by_load_scenario",
                group=load_scenario,
                load_scenario=load_scenario,
            )
        )

    for condition in sorted({row.get("condition", "") for row in rows}, key=condition_sort_key):
        condition_rows = [row for row in rows if row.get("condition", "") == condition]
        output_rows.append(
            descriptive_row(
                condition_rows,
                scope="by_condition",
                group=condition,
                condition=condition,
            )
        )

    target_load_pairs = sorted(
        {(row.get("target", ""), row.get("load_scenario", "")) for row in rows}
    )
    for target, load_scenario in target_load_pairs:
        group_rows = [
            row
            for row in rows
            if row.get("target", "") == target and row.get("load_scenario", "") == load_scenario
        ]
        output_rows.append(
            descriptive_row(
                group_rows,
                scope="by_target_load_scenario",
                group=f"{target}|{load_scenario}",
                target=target,
                load_scenario=load_scenario,
            )
        )

    target_load_condition_keys = sorted(
        {
            (row.get("target", ""), row.get("load_scenario", ""), row.get("condition", ""))
            for row in rows
        },
        key=lambda item: (item[0], item[1], condition_sort_key(item[2])),
    )
    for target, load_scenario, condition in target_load_condition_keys:
        group_rows = [
            row
            for row in rows
            if row.get("target", "") == target
            and row.get("load_scenario", "") == load_scenario
            and row.get("condition", "") == condition
        ]
        output_rows.append(
            descriptive_row(
                group_rows,
                scope="by_target_load_scenario_condition",
                group=f"{target}|{load_scenario}|{condition}",
                target=target,
                load_scenario=load_scenario,
                condition=condition,
            )
        )

    return output_rows


def markdown_rate(value: Any) -> str:
    parsed = safe_float(value)
    if parsed is None:
        return ""
    return f"{parsed * 100:.1f}%"


def markdown_percent_delta(value: Any) -> str:
    parsed = safe_float(value)
    if parsed is None:
        return ""
    return f"{parsed * 100:+.1f}%"


def markdown_number(value: Any) -> str:
    parsed = safe_float(value)
    if parsed is None:
        return ""
    return f"{parsed:.3g}"


def generate_summary_markdown(
    rows: list[dict[str, Any]],
    descriptive_rows: list[dict[str, Any]],
) -> str:
    overall = next(row for row in descriptive_rows if row["scope"] == "all")
    by_target = [row for row in descriptive_rows if row["scope"] == "by_target"]
    by_load = [row for row in descriptive_rows if row["scope"] == "by_load_scenario"]
    by_condition = [row for row in descriptive_rows if row["scope"] == "by_condition"]
    by_target_load = [
        row for row in descriptive_rows if row["scope"] == "by_target_load_scenario"
    ]

    targets = sorted({row.get("target", "") for row in rows})
    load_scenarios = sorted({row.get("load_scenario", "") for row in rows})
    conditions = sorted({row.get("condition", "") for row in rows}, key=condition_sort_key)
    partial_count = sum(1 for row in rows if row.get("run_status") == "partial")

    lines = [
        "# FF2 Descriptive Summary",
        "",
        "FF2 is evaluated descriptively only. No significance tests are performed against the standard or sampling baselines because these baselines are aggregated reference values per target/load_scenario.",
        "",
        "## Dataset",
        "",
        f"- Valid FF2 runs: {len(rows)}",
        f"- Targets: {', '.join(targets)}",
        f"- Load scenarios: {', '.join(load_scenarios)}",
        f"- Conditions: {', '.join(conditions)}",
        f"- Partial runs included: {partial_count}",
        "",
        "## Overall Comparison",
        "",
        (
            f"- Above standard baseline: {overall['runs_above_base_count']}/{overall['n']} "
            f"({markdown_rate(overall['runs_above_base_rate'])}); median relative delta "
            f"{markdown_percent_delta(overall['median_delta_rel_base'])}"
        ),
        (
            f"- Above sampling baseline: {overall['runs_above_samp_count']}/{overall['n']} "
            f"({markdown_rate(overall['runs_above_samp_rate'])}); median relative delta "
            f"{markdown_percent_delta(overall['median_delta_rel_samp'])}"
        ),
        "",
        "## By Target",
        "",
        "| Target | n | Above Base | Median Rel Base | Above Sampling | Median Rel Sampling |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in by_target:
        lines.append(
            f"| {row['target']} | {row['n']} | {markdown_rate(row['runs_above_base_rate'])} | "
            f"{markdown_percent_delta(row['median_delta_rel_base'])} | "
            f"{markdown_rate(row['runs_above_samp_rate'])} | "
            f"{markdown_percent_delta(row['median_delta_rel_samp'])} |"
        )

    lines.extend(
        [
            "",
            "## By Load Scenario",
            "",
            "| Load Scenario | n | Above Base | Median Rel Base | Above Sampling | Median Rel Sampling |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in by_load:
        lines.append(
            f"| {row['load_scenario']} | {row['n']} | {markdown_rate(row['runs_above_base_rate'])} | "
            f"{markdown_percent_delta(row['median_delta_rel_base'])} | "
            f"{markdown_rate(row['runs_above_samp_rate'])} | "
            f"{markdown_percent_delta(row['median_delta_rel_samp'])} |"
        )

    lines.extend(
        [
            "",
            "## By Condition",
            "",
            "| Condition | n | Above Base | Median Rel Base | Above Sampling | Median Rel Sampling |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in by_condition:
        lines.append(
            f"| {row['condition']} | {row['n']} | {markdown_rate(row['runs_above_base_rate'])} | "
            f"{markdown_percent_delta(row['median_delta_rel_base'])} | "
            f"{markdown_rate(row['runs_above_samp_rate'])} | "
            f"{markdown_percent_delta(row['median_delta_rel_samp'])} |"
        )

    lines.extend(
        [
            "",
            "## By Target And Load Scenario",
            "",
            "| Target | Load Scenario | n | Y_base | Y_samp | Median Y_final | Median Rel Base | Median Rel Sampling |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in by_target_load:
        lines.append(
            f"| {row['target']} | {row['load_scenario']} | {row['n']} | "
            f"{markdown_number(row['Y_base'])} | {markdown_number(row['Y_samp'])} | "
            f"{markdown_number(row['median_Y_final'])} | "
            f"{markdown_percent_delta(row['median_delta_rel_base'])} | "
            f"{markdown_percent_delta(row['median_delta_rel_samp'])} |"
        )

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- All primary metrics are treated as higher-is-better; positive deltas mean the agent run outperformed the reference.",
            "- Interpret relative differences carefully because metrics differ by target.",
            "- Do not aggregate raw performance values across different targets for substantive interpretation.",
            "- Aggregated cross-target rows are useful only for direction/rate of improvement, not for comparing raw Y_final values.",
            "- Partial runs with valid_for_ff2=true remain included but should be reported.",
            "",
        ]
    )
    return "\n".join(lines)


def run_ff2_descriptive(
    baseline_comparisons_path: Path,
    descriptive_output_path: Path,
    summary_output_path: Path,
    manifest_path: Path,
    statistical_input_path: Path | None = None,
) -> dict[str, Any]:
    rows, validation_warnings, _baseline_columns = load_valid_rows(
        baseline_comparisons_path, statistical_input_path
    )
    description_rows = generate_descriptive_rows(rows)
    write_csv(descriptive_output_path, description_rows, DESCRIPTIVE_COLUMNS)
    write_markdown(summary_output_path, generate_summary_markdown(rows, description_rows))

    overall = next(row for row in description_rows if row["scope"] == "all")
    partial_runs = sorted(row["run_id"] for row in rows if row.get("run_status") == "partial")
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "baseline_comparisons_path": str(baseline_comparisons_path),
        "statistical_input_path": str(statistical_input_path) if statistical_input_path else None,
        "descriptive_output_path": str(descriptive_output_path),
        "summary_output_path": str(summary_output_path),
        "total_rows": len(read_csv_rows(baseline_comparisons_path)[0]),
        "valid_for_ff2_rows": len(rows),
        "targets": sorted({row.get("target", "") for row in rows}),
        "load_scenarios": sorted({row.get("load_scenario", "") for row in rows}),
        "conditions": sorted({row.get("condition", "") for row in rows}, key=condition_sort_key),
        "partial_runs": partial_runs,
        "partial_run_count": len(partial_runs),
        "descriptive_rows": len(description_rows),
        "methods_used": ["descriptive statistics", "absolute differences", "relative differences"],
        "libraries_used": [],
        "validation_warnings": validation_warnings,
        "no_significance_tests": True,
        "reason_no_significance_tests": NO_SIGNIFICANCE_REASON,
        "above_base_count": overall["runs_above_base_count"],
        "above_base_rate": overall["runs_above_base_rate"],
        "above_samp_count": overall["runs_above_samp_count"],
        "above_samp_rate": overall["runs_above_samp_rate"],
        "median_delta_rel_base": overall["median_delta_rel_base"],
        "median_delta_rel_samp": overall["median_delta_rel_samp"],
    }
    write_json(manifest_path, manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run descriptive FF2 evaluation.")
    parser.add_argument(
        "--baseline-comparisons",
        type=Path,
        required=True,
        help="Path to baseline_comparisons.csv",
    )
    parser.add_argument(
        "--statistical-input",
        type=Path,
        help="Optional path to statistical_input.csv for valid_for_ff2 filtering",
    )
    parser.add_argument(
        "--descriptive-output",
        type=Path,
        required=True,
        help="Path to statistics_ff2_descriptive.csv",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        required=True,
        help="Path to statistics_ff2_summary.md",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to statistics_ff2_manifest.json",
    )
    args = parser.parse_args()

    try:
        manifest = run_ff2_descriptive(
            baseline_comparisons_path=args.baseline_comparisons,
            statistical_input_path=args.statistical_input,
            descriptive_output_path=args.descriptive_output,
            summary_output_path=args.summary_output,
            manifest_path=args.manifest,
        )
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Input rows: {manifest['total_rows']}")
    print(f"Valid FF2 rows: {manifest['valid_for_ff2_rows']}")
    print(
        f"Above standard baseline: {manifest['above_base_count']} "
        f"({manifest['above_base_rate']:.4f})"
    )
    print(
        f"Above sampling baseline: {manifest['above_samp_count']} "
        f"({manifest['above_samp_rate']:.4f})"
    )
    print(f"Descriptive rows: {manifest['descriptive_rows']}")
    print(f"Descriptive output: {manifest['descriptive_output_path']}")
    print(f"Summary output: {manifest['summary_output_path']}")
    print(f"Manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
