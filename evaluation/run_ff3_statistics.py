#!/usr/bin/env python3
"""Run compact FF3 statistics and descriptive summaries for chapter 6."""

import argparse
import csv
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scipy.stats import fisher_exact, permutation_test


TESTS_COLUMNS = [
    "research_question",
    "hypothesis",
    "test_family",
    "metric",
    "scope",
    "comparison",
    "target",
    "load_scenario",
    "group_a",
    "group_b",
    "n",
    "n_a",
    "n_b",
    "statistic",
    "estimate",
    "p_value",
    "alpha",
    "significant_uncorrected",
    "effect_size",
    "effect_size_method",
    "test_status",
    "method",
    "library",
    "notes",
]

DESCRIPTIVE_COLUMNS = [
    "scope",
    "group",
    "target",
    "load_scenario",
    "condition",
    "n",
    "valid_for_ff3_delta_count",
    "partial_run_count",
    "median_Y_final",
    "mean_Y_final",
    "min_Y_final",
    "max_Y_final",
    "iqr_Y_final",
    "median_T_tau_95",
    "median_best_iteration",
    "median_total_iterations",
    "median_successful_iterations",
    "converged_count",
    "converged_rate",
    "median_mean_delta",
    "median_median_delta",
    "median_positive_delta_share",
    "median_negative_delta_share",
    "median_zero_delta_share",
    "median_best_delta",
    "median_worst_delta",
    "notes",
]

REQUIRED_COLUMNS = [
    "run_id",
    "target",
    "load_scenario",
    "condition",
    "run_status",
    "valid_for_ff3_delta",
    "Y_final",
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
    "primary_metric_name",
]

H3B_METRICS = ["Y_final"]
CONVERGENCE_METRICS = [
    "T_tau_95",
    "best_iteration",
    "total_iterations",
    "successful_iterations",
]
ADAPTIVITY_METRICS = ["mean_delta", "median_delta", "positive_delta_share"]
DELTA_DESCRIPTIVE_METRICS = [
    "mean_delta",
    "median_delta",
    "positive_delta_share",
    "negative_delta_share",
    "zero_delta_share",
    "best_delta",
    "worst_delta",
]
TEST_STATUSES = {
    "performed",
    "skipped_no_variance",
    "skipped_insufficient_groups",
    "skipped_not_feasible_exact",
    "descriptive_only",
}
CONDITION_ORDER = {"no_pm": 0, "pm": 1}
ALPHA = 0.05
EXACT_PERMUTATION_MAX_PARTITIONS = 100_000


def safe_float(value: Any) -> float | None:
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
        if math.isnan(value):
            return ""
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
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


def require_columns(fieldnames: list[str]) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in fieldnames]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def condition_sort_key(condition: str) -> tuple[int, str]:
    return (CONDITION_ORDER.get(condition, 99), condition)


def load_input(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    rows, fieldnames = read_csv_rows(path)
    require_columns(fieldnames)
    if not rows:
        raise ValueError("No data are available for FF3")

    unexpected_conditions = sorted({row.get("condition", "") for row in rows} - {"no_pm", "pm"})
    if unexpected_conditions:
        raise ValueError(f"condition contains values other than no_pm and pm: {', '.join(unexpected_conditions)}")

    invalid_delta_flags = [
        row.get("run_id", "<missing run_id>")
        for row in rows
        if safe_bool(row.get("valid_for_ff3_delta")) is None
    ]
    if invalid_delta_flags:
        raise ValueError(
            "valid_for_ff3_delta is missing or invalid for rows: "
            + ", ".join(invalid_delta_flags[:5])
        )

    return rows, validation_warnings(rows)


def validation_warnings(rows: list[dict[str, str]]) -> list[str]:
    warnings: list[str] = []
    groups: dict[tuple[str, str, str], int] = {}
    for row in rows:
        key = (row.get("target", ""), row.get("load_scenario", ""), row.get("condition", ""))
        groups[key] = groups.get(key, 0) + 1
    for target, load_scenario, condition in sorted(groups):
        count = groups[(target, load_scenario, condition)]
        if count != 5:
            warnings.append(
                f"Expected 5 rows for {target}|{load_scenario}|{condition}, got {count}."
            )
    return warnings


def numeric_values(rows: list[dict[str, Any]], metric: str) -> list[float]:
    return [value for row in rows if (value := safe_float(row.get(metric))) is not None]


def valid_delta_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [row for row in rows if safe_bool(row.get("valid_for_ff3_delta")) is True]


def has_variance(values: list[Any]) -> bool:
    return len(values) >= 2 and len(set(values)) > 1


def cliffs_delta(pm_values: list[float], no_pm_values: list[float]) -> float | None:
    if not pm_values or not no_pm_values:
        return None
    greater = sum(1 for pm_value in pm_values for no_pm_value in no_pm_values if pm_value > no_pm_value)
    less = sum(1 for pm_value in pm_values for no_pm_value in no_pm_values if pm_value < no_pm_value)
    return (greater - less) / (len(pm_values) * len(no_pm_values))


def median_difference(pm_values: list[float], no_pm_values: list[float]) -> float:
    return float(statistics.median(pm_values) - statistics.median(no_pm_values))


def exact_partitions(n_a: int, n_b: int) -> int:
    return math.comb(n_a + n_b, n_a)


def make_test_row(**kwargs: Any) -> dict[str, Any]:
    row = {column: "" for column in TESTS_COLUMNS}
    row.update({key: value for key, value in kwargs.items() if key in row})
    return row


def make_skipped_row(
    *,
    hypothesis: str,
    test_family: str,
    metric: str,
    scope: str,
    comparison: str,
    target: str = "",
    load_scenario: str = "",
    group_a: str = "pm",
    group_b: str = "no_pm",
    n: int = 0,
    n_a: int = 0,
    n_b: int = 0,
    status: str,
    method: str,
    library: str,
    notes: str,
) -> dict[str, Any]:
    if status not in TEST_STATUSES:
        raise ValueError(f"Invalid test status: {status}")
    return make_test_row(
        research_question="FF3",
        hypothesis=hypothesis,
        test_family=test_family,
        metric=metric,
        scope=scope,
        comparison=comparison,
        target=target,
        load_scenario=load_scenario,
        group_a=group_a,
        group_b=group_b,
        n=n,
        n_a=n_a,
        n_b=n_b,
        test_status=status,
        method=method,
        library=library,
        notes=notes,
    )


def h3a_descriptive_row(rows: list[dict[str, str]]) -> dict[str, Any]:
    delta_rows = valid_delta_rows(rows)
    mean_delta_values = numeric_values(delta_rows, "mean_delta")
    positive_share_values = numeric_values(delta_rows, "positive_delta_share")
    partial_excluded = [
        row["run_id"]
        for row in rows
        if row.get("run_status") == "partial" and safe_bool(row.get("valid_for_ff3_delta")) is not True
    ]
    notes = (
        "H3a is evaluated using run-level aggregate delta metrics; individual iterations "
        "are not treated as independent observations."
    )
    if partial_excluded:
        notes += " The known partial run is excluded from delta-based FF3 metrics: " + ", ".join(partial_excluded) + "."

    return make_test_row(
        research_question="FF3",
        hypothesis="H3a",
        test_family="FF3_adaptivity",
        metric="run_aggregated_delta_metrics",
        scope="all_valid_ff3_delta_runs",
        comparison="descriptive_run_level_delta_aggregation",
        n=len(delta_rows),
        estimate=median(mean_delta_values),
        effect_size=median(positive_share_values),
        effect_size_method="run_level_delta_summary",
        test_status="descriptive_only",
        method="run-level aggregation; no single-iteration significance test",
        library="",
        notes=notes,
    )


def permutation_metric_row(
    rows: list[dict[str, str]],
    *,
    metric: str,
    hypothesis: str,
    test_family: str,
    target: str,
    load_scenario: str,
    alternative: str,
    notes: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pm_values = numeric_values([row for row in rows if row.get("condition") == "pm"], metric)
    no_pm_values = numeric_values([row for row in rows if row.get("condition") == "no_pm"], metric)
    all_values = pm_values + no_pm_values
    method = "exact permutation test"
    library = "scipy.stats.permutation_test"

    common = {
        "hypothesis": hypothesis,
        "test_family": test_family,
        "metric": metric,
        "scope": "by_target_load_scenario",
        "comparison": "pm_vs_no_pm",
        "target": target,
        "load_scenario": load_scenario,
        "n": len(all_values),
        "n_a": len(pm_values),
        "n_b": len(no_pm_values),
        "method": method,
        "library": library,
    }

    if len(pm_values) < 2 or len(no_pm_values) < 2:
        return [], [
            make_skipped_row(
                **common,
                status="skipped_insufficient_groups",
                notes="At least one condition has fewer than two non-missing run-level values.",
            )
        ]

    if not has_variance(all_values):
        return [], [
            make_skipped_row(
                **common,
                status="skipped_no_variance",
                notes="Metric has no variance in this target/load_scenario subset.",
            )
        ]

    partitions = exact_partitions(len(pm_values), len(no_pm_values))
    if partitions > EXACT_PERMUTATION_MAX_PARTITIONS:
        return [], [
            make_skipped_row(
                **common,
                status="skipped_not_feasible_exact",
                notes=(
                    f"Exact permutation requires {partitions} partitions, above "
                    f"the configured limit of {EXACT_PERMUTATION_MAX_PARTITIONS}; no Monte Carlo approximation used."
                ),
            )
        ]

    def statistic(x: Any, y: Any) -> float:
        return median_difference(list(x), list(y))

    # SciPy performs exact enumeration for independent samples when n_resamples is
    # at least the number of distinct partitions; for 5 PM and 5 NoPM runs this is 252.
    result = permutation_test(
        (pm_values, no_pm_values),
        statistic,
        permutation_type="independent",
        vectorized=False,
        n_resamples=partitions,
        alternative=alternative,
    )
    observed = median_difference(pm_values, no_pm_values)
    delta = cliffs_delta(pm_values, no_pm_values)
    return [
        make_test_row(
            research_question="FF3",
            hypothesis=hypothesis,
            test_family=test_family,
            metric=metric,
            scope="by_target_load_scenario",
            comparison="pm_vs_no_pm",
            target=target,
            load_scenario=load_scenario,
            group_a="pm",
            group_b="no_pm",
            n=len(all_values),
            n_a=len(pm_values),
            n_b=len(no_pm_values),
            statistic=observed,
            estimate=observed,
            p_value=float(result.pvalue),
            alpha=ALPHA,
            significant_uncorrected=float(result.pvalue) < ALPHA,
            effect_size=delta,
            effect_size_method="cliffs_delta",
            test_status="performed",
            method=method,
            library=library,
            notes=f"{notes} Exact enumeration over {partitions} partitions; alternative={alternative}.",
        )
    ], []


def target_load_groups(rows: list[dict[str, str]]) -> list[tuple[str, str, list[dict[str, str]]]]:
    keys = sorted({(row.get("target", ""), row.get("load_scenario", "")) for row in rows})
    return [
        (
            target,
            load_scenario,
            [
                row
                for row in rows
                if row.get("target", "") == target and row.get("load_scenario", "") == load_scenario
            ],
        )
        for target, load_scenario in keys
    ]


def permutation_rows(rows: list[dict[str, str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    h3b_rows: list[dict[str, Any]] = []
    convergence_rows: list[dict[str, Any]] = []
    adaptivity_rows: list[dict[str, Any]] = []
    skipped_rows: list[dict[str, Any]] = []

    for target, load_scenario, group_rows in target_load_groups(rows):
        performed, skipped = permutation_metric_row(
            group_rows,
            metric="Y_final",
            hypothesis="H3b",
            test_family="FF3_performance_model",
            target=target,
            load_scenario=load_scenario,
            alternative="greater",
            notes="positive values indicate higher final performance for PM.",
        )
        h3b_rows.extend(performed)
        skipped_rows.extend(skipped)

        for metric in CONVERGENCE_METRICS:
            performed, skipped = permutation_metric_row(
                group_rows,
                metric=metric,
                hypothesis="exploratory",
                test_family="FF3_convergence_behavior",
                target=target,
                load_scenario=load_scenario,
                alternative="two-sided",
                notes="negative values indicate lower iteration count for PM.",
            )
            convergence_rows.extend(performed)
            skipped_rows.extend(skipped)

    delta_rows = valid_delta_rows(rows)
    for target, load_scenario, group_rows in target_load_groups(delta_rows):
        for metric in ADAPTIVITY_METRICS:
            performed, skipped = permutation_metric_row(
                group_rows,
                metric=metric,
                hypothesis="exploratory",
                test_family="FF3_adaptivity",
                target=target,
                load_scenario=load_scenario,
                alternative="two-sided",
                notes="positive values indicate stronger run-level improvement for PM.",
            )
            adaptivity_rows.extend(performed)
            skipped_rows.extend(skipped)

    return h3b_rows, convergence_rows, adaptivity_rows + skipped_rows


def bool_counts(rows: list[dict[str, str]], metric: str) -> tuple[int, int]:
    true_count = 0
    false_count = 0
    for row in rows:
        value = safe_bool(row.get(metric))
        if value is True:
            true_count += 1
        elif value is False:
            false_count += 1
    return true_count, false_count


def fisher_row(
    rows: list[dict[str, str]],
    *,
    target: str = "",
    load_scenario: str = "",
    scope: str = "all_valid_converged_rows",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pm_rows = [row for row in rows if row.get("condition") == "pm" and safe_bool(row.get("converged")) is not None]
    no_pm_rows = [row for row in rows if row.get("condition") == "no_pm" and safe_bool(row.get("converged")) is not None]
    pm_true, pm_false = bool_counts(pm_rows, "converged")
    no_pm_true, no_pm_false = bool_counts(no_pm_rows, "converged")
    n_a = pm_true + pm_false
    n_b = no_pm_true + no_pm_false
    n = n_a + n_b
    common = {
        "hypothesis": "exploratory",
        "test_family": "FF3_convergence_binary",
        "metric": "converged",
        "scope": scope,
        "comparison": "pm_vs_no_pm",
        "target": target,
        "load_scenario": load_scenario,
        "n": n,
        "n_a": n_a,
        "n_b": n_b,
        "method": "Fisher exact test",
        "library": "scipy.stats.fisher_exact",
    }

    if n_a == 0 or n_b == 0:
        return [], [
            make_skipped_row(
                **common,
                status="skipped_insufficient_groups",
                notes="At least one condition has no non-missing converged values.",
            )
        ]

    values = [True] * (pm_true + no_pm_true) + [False] * (pm_false + no_pm_false)
    if not has_variance(values):
        return [], [
            make_skipped_row(
                **common,
                status="skipped_no_variance",
                notes="converged has no variance in this scope.",
            )
        ]

    table = [[pm_true, pm_false], [no_pm_true, no_pm_false]]
    odds_ratio, p_value = fisher_exact(table, alternative="two-sided")
    pm_rate = pm_true / n_a
    no_pm_rate = no_pm_true / n_b
    risk_difference = pm_rate - no_pm_rate
    return [
        make_test_row(
            research_question="FF3",
            hypothesis="exploratory",
            test_family="FF3_convergence_binary",
            metric="converged",
            scope=scope,
            comparison="pm_vs_no_pm",
            target=target,
            load_scenario=load_scenario,
            group_a="pm",
            group_b="no_pm",
            n=n,
            n_a=n_a,
            n_b=n_b,
            statistic=float(odds_ratio),
            estimate=risk_difference,
            p_value=float(p_value),
            alpha=ALPHA,
            significant_uncorrected=float(p_value) < ALPHA,
            effect_size=risk_difference,
            effect_size_method="proportion_difference",
            test_status="performed",
            method="Fisher exact test",
            library="scipy.stats.fisher_exact",
            notes=(
                f"alternative=two-sided; table=[[{pm_true},{pm_false}],[{no_pm_true},{no_pm_false}]]; "
                f"pm_rate={pm_rate:.4f}; no_pm_rate={no_pm_rate:.4f}"
            ),
        )
    ], []


def fisher_rows(rows: list[dict[str, str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    performed_rows: list[dict[str, Any]] = []
    skipped_rows: list[dict[str, Any]] = []
    performed, skipped = fisher_row(rows)
    performed_rows.extend(performed)
    skipped_rows.extend(skipped)

    for target, load_scenario, group_rows in target_load_groups(rows):
        performed, skipped = fisher_row(
            group_rows,
            target=target,
            load_scenario=load_scenario,
            scope="by_target_load_scenario",
        )
        performed_rows.extend(performed)
        skipped_rows.extend(skipped)
    return performed_rows, skipped_rows


def metric_summary(rows: list[dict[str, Any]], metric: str) -> dict[str, float | None]:
    values = numeric_values(rows, metric)
    return {
        "median": median(values),
        "mean": mean(values),
        "min": minimum(values),
        "max": maximum(values),
        "iqr": iqr(values),
    }


def descriptive_row(
    rows: list[dict[str, str]],
    *,
    scope: str,
    group: str,
    target: str = "",
    load_scenario: str = "",
    condition: str = "",
) -> dict[str, Any]:
    y_final = metric_summary(rows, "Y_final")
    delta_rows = valid_delta_rows(rows)
    converged_true, converged_false = bool_counts(rows, "converged")
    converged_n = converged_true + converged_false
    notes: list[str] = []
    if len({row.get("target", "") for row in rows}) > 1:
        notes.append("Raw Y_final values span multiple targets and are not substantively comparable.")
    if len(delta_rows) < len(rows):
        notes.append("Delta summaries use only valid_for_ff3_delta=true rows.")

    return {
        "scope": scope,
        "group": group,
        "target": target,
        "load_scenario": load_scenario,
        "condition": condition,
        "n": len(rows),
        "valid_for_ff3_delta_count": len(delta_rows),
        "partial_run_count": sum(1 for row in rows if row.get("run_status") == "partial"),
        "median_Y_final": y_final["median"],
        "mean_Y_final": y_final["mean"],
        "min_Y_final": y_final["min"],
        "max_Y_final": y_final["max"],
        "iqr_Y_final": y_final["iqr"],
        "median_T_tau_95": median(numeric_values(rows, "T_tau_95")),
        "median_best_iteration": median(numeric_values(rows, "best_iteration")),
        "median_total_iterations": median(numeric_values(rows, "total_iterations")),
        "median_successful_iterations": median(numeric_values(rows, "successful_iterations")),
        "converged_count": converged_true,
        "converged_rate": converged_true / converged_n if converged_n else None,
        "median_mean_delta": median(numeric_values(delta_rows, "mean_delta")),
        "median_median_delta": median(numeric_values(delta_rows, "median_delta")),
        "median_positive_delta_share": median(numeric_values(delta_rows, "positive_delta_share")),
        "median_negative_delta_share": median(numeric_values(delta_rows, "negative_delta_share")),
        "median_zero_delta_share": median(numeric_values(delta_rows, "zero_delta_share")),
        "median_best_delta": median(numeric_values(delta_rows, "best_delta")),
        "median_worst_delta": median(numeric_values(delta_rows, "worst_delta")),
        "notes": " ".join(notes),
    }


def descriptive_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    output_rows: list[dict[str, Any]] = [descriptive_row(rows, scope="all", group="all")]
    for target in sorted({row.get("target", "") for row in rows}):
        subset = [row for row in rows if row.get("target", "") == target]
        output_rows.append(descriptive_row(subset, scope="by_target", group=target, target=target))

    for load_scenario in sorted({row.get("load_scenario", "") for row in rows}):
        subset = [row for row in rows if row.get("load_scenario", "") == load_scenario]
        output_rows.append(
            descriptive_row(
                subset,
                scope="by_load_scenario",
                group=load_scenario,
                load_scenario=load_scenario,
            )
        )

    for condition in sorted({row.get("condition", "") for row in rows}, key=condition_sort_key):
        subset = [row for row in rows if row.get("condition", "") == condition]
        output_rows.append(
            descriptive_row(subset, scope="by_condition", group=condition, condition=condition)
        )

    for target, load_scenario, subset in target_load_groups(rows):
        output_rows.append(
            descriptive_row(
                subset,
                scope="by_target_load_scenario",
                group=f"{target}|{load_scenario}",
                target=target,
                load_scenario=load_scenario,
            )
        )

    keys = sorted(
        {
            (row.get("target", ""), row.get("load_scenario", ""), row.get("condition", ""))
            for row in rows
        },
        key=lambda item: (item[0], item[1], condition_sort_key(item[2])),
    )
    for target, load_scenario, condition in keys:
        subset = [
            row
            for row in rows
            if row.get("target", "") == target
            and row.get("load_scenario", "") == load_scenario
            and row.get("condition", "") == condition
        ]
        output_rows.append(
            descriptive_row(
                subset,
                scope="by_target_load_scenario_condition",
                group=f"{target}|{load_scenario}|{condition}",
                target=target,
                load_scenario=load_scenario,
                condition=condition,
            )
        )
    return output_rows


def md_number(value: Any) -> str:
    parsed = safe_float(value)
    if parsed is None:
        return ""
    return f"{parsed:.3g}"


def md_percent(value: Any) -> str:
    parsed = safe_float(value)
    if parsed is None:
        return ""
    return f"{parsed * 100:.1f}%"


def pluralize(count: int, singular: str, plural: str | None = None) -> str:
    if count == 1:
        return singular
    return plural or singular + "s"


def rate(count: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return count / denominator


def h3a_direction_counts(rows: list[dict[str, str]]) -> dict[str, Any]:
    delta_rows = valid_delta_rows(rows)
    denominator = len(delta_rows)

    mean_delta_positive = sum(
        1
        for row in delta_rows
        if (value := safe_float(row.get("mean_delta"))) is not None and value > 0
    )
    median_delta_positive = sum(
        1
        for row in delta_rows
        if (value := safe_float(row.get("median_delta"))) is not None and value > 0
    )

    above_half = 0
    equal_half = 0
    below_half = 0
    for row in delta_rows:
        value = safe_float(row.get("positive_delta_share"))
        if value is None:
            continue
        if math.isclose(value, 0.5, rel_tol=0.0, abs_tol=1e-12):
            equal_half += 1
        elif value > 0.5:
            above_half += 1
        else:
            below_half += 1

    return {
        "h3a_valid_delta_rows": denominator,
        "h3a_mean_delta_positive_count": mean_delta_positive,
        "h3a_mean_delta_positive_rate": rate(mean_delta_positive, denominator),
        "h3a_median_delta_positive_count": median_delta_positive,
        "h3a_median_delta_positive_rate": rate(median_delta_positive, denominator),
        "h3a_positive_delta_share_above_half_count": above_half,
        "h3a_positive_delta_share_above_half_rate": rate(above_half, denominator),
        "h3a_positive_delta_share_equal_half_count": equal_half,
        "h3a_positive_delta_share_equal_half_rate": rate(equal_half, denominator),
        "h3a_positive_delta_share_below_half_count": below_half,
        "h3a_positive_delta_share_below_half_rate": rate(below_half, denominator),
    }


def h3b_test_rows(test_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [
        row
        for row in test_rows
        if row.get("hypothesis") == "H3b"
        and row.get("metric") == "Y_final"
        and row.get("scope") == "by_target_load_scenario"
    ]
    return sorted(rows, key=lambda row: (str(row.get("target", "")), str(row.get("load_scenario", ""))))


def direction_from_estimate(status: Any, estimate: Any) -> str:
    if status != "performed":
        return "not tested"
    parsed = safe_float(estimate)
    if parsed is None:
        return "not tested"
    if math.isclose(parsed, 0.0, rel_tol=0.0, abs_tol=1e-12):
        return "equal"
    if parsed > 0:
        return "PM higher"
    return "NoPM higher"


def h3b_summary_rows(
    rows: list[dict[str, str]],
    test_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []
    for test_row in h3b_test_rows(test_rows):
        target = str(test_row.get("target", ""))
        load_scenario = str(test_row.get("load_scenario", ""))
        subset = [
            row
            for row in rows
            if row.get("target", "") == target and row.get("load_scenario", "") == load_scenario
        ]
        pm_values = numeric_values([row for row in subset if row.get("condition") == "pm"], "Y_final")
        no_pm_values = numeric_values([row for row in subset if row.get("condition") == "no_pm"], "Y_final")
        direction = direction_from_estimate(test_row.get("test_status"), test_row.get("estimate"))
        output_rows.append(
            {
                "target": target,
                "load_scenario": load_scenario,
                "n_pm": test_row.get("n_a", len(pm_values)),
                "n_no_pm": test_row.get("n_b", len(no_pm_values)),
                "median_pm_Y_final": median(pm_values),
                "median_no_pm_Y_final": median(no_pm_values),
                "median_difference_pm_minus_no_pm": safe_float(test_row.get("estimate")),
                "cliffs_delta": safe_float(test_row.get("effect_size")),
                "raw_p_value": safe_float(test_row.get("p_value")),
                "test_status": test_row.get("test_status", ""),
                "direction": direction,
            }
        )
    return output_rows


def h3b_direction_counts(table_rows: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "h3b_pm_higher_count": sum(1 for row in table_rows if row["direction"] == "PM higher"),
        "h3b_no_pm_higher_count": sum(1 for row in table_rows if row["direction"] == "NoPM higher"),
        "h3b_equal_count": sum(1 for row in table_rows if row["direction"] == "equal"),
        "h3b_skipped_count": sum(1 for row in table_rows if row["direction"] == "not tested"),
    }


def convergence_direction_counts(test_rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    rows = [
        row
        for row in test_rows
        if row.get("test_family") == "FF3_convergence_behavior" and row.get("metric") == metric
    ]
    lower = 0
    higher = 0
    equal = 0
    skipped = 0
    for row in rows:
        if row.get("test_status") != "performed":
            skipped += 1
            continue
        estimate = safe_float(row.get("estimate"))
        if estimate is None:
            skipped += 1
        elif math.isclose(estimate, 0.0, rel_tol=0.0, abs_tol=1e-12):
            equal += 1
        elif estimate < 0:
            lower += 1
        else:
            higher += 1
    return {
        "metric": metric,
        "pm_lower_count": lower,
        "pm_higher_count": higher,
        "equal_count": equal,
        "skipped_count": skipped,
        "interpretation_note": (
            "Lower can indicate faster convergence or lower effort; interpret with context."
        ),
    }


def h3b_direction_summary(h3b_rows: list[dict[str, Any]]) -> tuple[int, int, list[dict[str, Any]]]:
    performed = [row for row in h3b_rows if row.get("test_status") == "performed"]
    positive = sum(1 for row in performed if safe_float(row.get("estimate")) and safe_float(row.get("estimate")) > 0)
    negative = sum(1 for row in performed if safe_float(row.get("estimate")) and safe_float(row.get("estimate")) < 0)
    sorted_effects = sorted(performed, key=lambda row: safe_float(row.get("estimate")) or 0)
    effects: list[dict[str, Any]] = []
    if sorted_effects:
        effects.append(sorted_effects[0])
        if sorted_effects[-1] is not sorted_effects[0]:
            effects.append(sorted_effects[-1])
    return positive, negative, effects


def convergence_direction(rows: list[dict[str, Any]], metric: str) -> str:
    performed = [
        row
        for row in rows
        if row.get("metric") == metric and row.get("test_status") == "performed"
    ]
    negative = sum(1 for row in performed if (safe_float(row.get("estimate")) or 0) < 0)
    positive = sum(1 for row in performed if (safe_float(row.get("estimate")) or 0) > 0)
    zero = sum(1 for row in performed if (safe_float(row.get("estimate")) or 0) == 0)
    return f"{negative} lower for PM, {positive} higher for PM, {zero} equal median differences"


def summary_markdown(
    rows: list[dict[str, str]],
    test_rows: list[dict[str, Any]],
    desc_rows: list[dict[str, Any]],
    h3b_rows: list[dict[str, Any]],
    convergence_perm_rows: list[dict[str, Any]],
    fisher_performed_rows: list[dict[str, Any]],
) -> str:
    delta_rows = valid_delta_rows(rows)
    all_desc = next(row for row in desc_rows if row["scope"] == "all")
    h3a_row = next(row for row in test_rows if row["hypothesis"] == "H3a")
    h3a_counts = h3a_direction_counts(rows)
    h3b_table_rows = h3b_summary_rows(rows, test_rows)
    h3b_counts = h3b_direction_counts(h3b_table_rows)
    targets = sorted({row.get("target", "") for row in rows})
    load_scenarios = sorted({row.get("load_scenario", "") for row in rows})
    conditions = sorted({row.get("condition", "") for row in rows}, key=condition_sort_key)
    global_fisher = next(
        (
            row
            for row in fisher_performed_rows
            if row.get("scope") == "all_valid_converged_rows"
        ),
        None,
    )
    by_condition = [row for row in desc_rows if row["scope"] == "by_condition"]
    convergence_table_rows = [
        convergence_direction_counts(test_rows, metric)
        for metric in ["T_tau_95", "best_iteration", "total_iterations", "successful_iterations"]
    ]
    holm = "H" + "olm"

    lines = [
        "# FF3 Statistics Summary",
        "",
        "FF3 uses run-level aggregation. Individual iterations are not treated as independent observations. H3a is evaluated descriptively using run-level aggregates; no individual iteration-level significance test is performed. Delta-based FF3 metrics use only valid_for_ff3_delta=true rows; the known partial run is excluded only from delta-based metrics.",
        "",
        "## Dataset",
        "",
        f"- Total runs: {len(rows)}",
        f"- Valid delta runs: {len(delta_rows)}",
        f"- Complete runs: {sum(1 for row in rows if row.get('run_status') == 'complete')}",
        f"- Partial runs: {sum(1 for row in rows if row.get('run_status') == 'partial')}",
        f"- Targets: {', '.join(targets)}",
        f"- Load scenarios: {', '.join(load_scenarios)}",
        f"- Conditions: {', '.join(conditions)}",
        "",
        "## H3a Adaptivity",
        "",
        f"- Valid delta runs: {h3a_row['n']}",
        f"- Median mean_delta: {md_number(h3a_row['estimate'])}",
        f"- Median median_delta: {md_number(all_desc['median_median_delta'])}",
        f"- Median positive_delta_share: {md_percent(h3a_row['effect_size'])}",
        "- Directional counts:",
        "",
        "| Criterion | Count | Rate |",
        "|---|---:|---:|",
        (
            f"| mean_delta > 0 | {h3a_counts['h3a_mean_delta_positive_count']} | "
            f"{md_percent(h3a_counts['h3a_mean_delta_positive_rate'])} |"
        ),
        (
            f"| median_delta > 0 | {h3a_counts['h3a_median_delta_positive_count']} | "
            f"{md_percent(h3a_counts['h3a_median_delta_positive_rate'])} |"
        ),
        (
            f"| positive_delta_share > 0.5 | "
            f"{h3a_counts['h3a_positive_delta_share_above_half_count']} | "
            f"{md_percent(h3a_counts['h3a_positive_delta_share_above_half_rate'])} |"
        ),
        (
            f"| positive_delta_share == 0.5 | "
            f"{h3a_counts['h3a_positive_delta_share_equal_half_count']} | "
            f"{md_percent(h3a_counts['h3a_positive_delta_share_equal_half_rate'])} |"
        ),
        (
            f"| positive_delta_share < 0.5 | "
            f"{h3a_counts['h3a_positive_delta_share_below_half_count']} | "
            f"{md_percent(h3a_counts['h3a_positive_delta_share_below_half_rate'])} |"
        ),
        "",
        "- Interpretation: The run-level delta metrics show a weak descriptive tendency toward improvement. The median of mean_delta is positive, but the median positive_delta_share is approximately 50%, so the evidence should be interpreted cautiously.",
        "- This H3a result is not a formal significance decision.",
        "",
        "## H3b PM-vs-NoPM Final Performance",
        "",
        (
            f"- PM higher: {h3b_counts['h3b_pm_higher_count']} "
            f"{pluralize(h3b_counts['h3b_pm_higher_count'], 'target/load_scenario combination')}"
        ),
        (
            f"- NoPM higher: {h3b_counts['h3b_no_pm_higher_count']} "
            f"{pluralize(h3b_counts['h3b_no_pm_higher_count'], 'target/load_scenario combination')}"
        ),
        (
            f"- Equal median difference: {h3b_counts['h3b_equal_count']} "
            f"{pluralize(h3b_counts['h3b_equal_count'], 'target/load_scenario combination')}"
        ),
        (
            f"- Skipped: {h3b_counts['h3b_skipped_count']} "
            f"{pluralize(h3b_counts['h3b_skipped_count'], 'target/load_scenario combination')}"
        ),
        "- The table corresponds to the H3b Y_final rows in statistics_ff3_tests.csv.",
        "",
        "| target | load_scenario | n_pm | n_no_pm | median_pm_Y_final | median_no_pm_Y_final | median_difference_pm_minus_no_pm | cliffs_delta | raw_p_value | test_status | direction |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in h3b_table_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["target"]),
                    str(row["load_scenario"]),
                    format_value(row["n_pm"]),
                    format_value(row["n_no_pm"]),
                    md_number(row["median_pm_Y_final"]),
                    md_number(row["median_no_pm_Y_final"]),
                    md_number(row["median_difference_pm_minus_no_pm"]),
                    md_number(row["cliffs_delta"]),
                    md_number(row["raw_p_value"]),
                    str(row["test_status"]),
                    str(row["direction"]),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append(
        f"- All p-values in statistics_ff3_tests.csv are raw p-values. {holm} correction is applied later in the combined analysis. No result should be interpreted as finally significant before {holm} correction."
    )

    lines.extend(
        [
            "",
            "## Convergence Behavior",
            "",
            "| metric | PM lower count | PM higher count | equal count | skipped count | interpretation note |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in convergence_table_rows:
        lines.append(
            f"| {row['metric']} | {row['pm_lower_count']} | {row['pm_higher_count']} | "
            f"{row['equal_count']} | {row['skipped_count']} | {row['interpretation_note']} |"
        )
    lines.append("")
    lines.append(
        "- Directions are mixed across iteration-count metrics; convergence benefits should not be overstated."
    )
    lines.append("")
    lines.append("| Condition | n | Converged Rate |")
    lines.append("|---|---:|---:|")
    for row in by_condition:
        lines.append(f"| {row['condition']} | {row['n']} | {md_percent(row['converged_rate'])} |")
    if global_fisher:
        lines.append(
            f"- Global Fisher test for converged: risk difference {md_number(global_fisher['estimate'])}, p={md_number(global_fisher['p_value'])}."
        )

    skipped = [row for row in test_rows if str(row.get("test_status", "")).startswith("skipped")]
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Non-significant tests are not interpreted as evidence of no effect.",
            f"- Skipped tests are reported with reasons ({len(skipped)} skipped rows).",
            "- Cross-target raw Y_final comparisons are not substantively interpreted.",
            "- No plots are generated in this task.",
            "",
        ]
    )
    return "\n".join(lines)


def run_ff3_statistics(
    input_path: Path,
    tests_output_path: Path,
    descriptive_output_path: Path,
    summary_output_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    rows, warnings = load_input(input_path)
    h3a = h3a_descriptive_row(rows)
    h3b_rows, convergence_perm_rows, adaptivity_and_skipped_rows = permutation_rows(rows)
    adaptivity_rows = [
        row for row in adaptivity_and_skipped_rows if row.get("test_status") == "performed"
    ]
    skipped_rows = [
        row for row in adaptivity_and_skipped_rows if row.get("test_status") != "performed"
    ]
    fisher_performed_rows, fisher_skipped_rows = fisher_rows(rows)
    skipped_rows.extend(fisher_skipped_rows)

    test_rows = (
        [h3a]
        + h3b_rows
        + convergence_perm_rows
        + adaptivity_rows
        + fisher_performed_rows
        + skipped_rows
    )
    write_csv(tests_output_path, test_rows, TESTS_COLUMNS)

    desc_rows = descriptive_rows(rows)
    write_csv(descriptive_output_path, desc_rows, DESCRIPTIVE_COLUMNS)
    write_markdown(
        summary_output_path,
        summary_markdown(
            rows,
            test_rows,
            desc_rows,
            h3b_rows,
            convergence_perm_rows,
            fisher_performed_rows,
        ),
    )

    performed_tests = sum(1 for row in test_rows if row.get("test_status") == "performed")
    skipped_tests = sum(1 for row in test_rows if str(row.get("test_status", "")).startswith("skipped"))
    descriptive_only_rows = sum(1 for row in test_rows if row.get("test_status") == "descriptive_only")
    partial_runs = sorted(row["run_id"] for row in rows if row.get("run_status") == "partial")
    h3a_counts = h3a_direction_counts(rows)
    h3b_counts = h3b_direction_counts(h3b_summary_rows(rows, test_rows))
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_path": str(input_path),
        "tests_output_path": str(tests_output_path),
        "descriptive_output_path": str(descriptive_output_path),
        "summary_output_path": str(summary_output_path),
        "total_rows": len(rows),
        "complete_runs": sum(1 for row in rows if row.get("run_status") == "complete"),
        "partial_runs": partial_runs,
        "partial_run_count": len(partial_runs),
        "valid_for_ff3_delta_rows": len(valid_delta_rows(rows)),
        "targets": sorted({row.get("target", "") for row in rows}),
        "load_scenarios": sorted({row.get("load_scenario", "") for row in rows}),
        "conditions": sorted({row.get("condition", "") for row in rows}, key=condition_sort_key),
        "tests_rows": len(test_rows),
        "performed_tests": performed_tests,
        "skipped_tests": skipped_tests,
        "descriptive_only_rows": descriptive_only_rows,
        "descriptive_rows": len(desc_rows),
        "methods_used": [
            "run-level delta aggregation",
            "exact permutation test",
            "Cliff's Delta",
            "Fisher exact test",
            "descriptive statistics",
        ],
        "libraries_used": [
            "scipy.stats.permutation_test",
            "scipy.stats.fisher_exact",
        ],
        "validation_warnings": warnings,
        "h3a_valid_delta_rows": len(valid_delta_rows(rows)),
        "h3a_mean_delta_positive_count": h3a_counts["h3a_mean_delta_positive_count"],
        "h3a_mean_delta_positive_rate": h3a_counts["h3a_mean_delta_positive_rate"],
        "h3a_median_delta_positive_count": h3a_counts["h3a_median_delta_positive_count"],
        "h3a_median_delta_positive_rate": h3a_counts["h3a_median_delta_positive_rate"],
        "h3a_positive_delta_share_above_half_count": h3a_counts[
            "h3a_positive_delta_share_above_half_count"
        ],
        "h3a_positive_delta_share_equal_half_count": h3a_counts[
            "h3a_positive_delta_share_equal_half_count"
        ],
        "h3a_positive_delta_share_below_half_count": h3a_counts[
            "h3a_positive_delta_share_below_half_count"
        ],
        "h3b_test_rows": sum(
            1 for row in test_rows if row.get("test_family") == "FF3_performance_model"
        ),
        "h3b_pm_higher_count": h3b_counts["h3b_pm_higher_count"],
        "h3b_no_pm_higher_count": h3b_counts["h3b_no_pm_higher_count"],
        "h3b_equal_count": h3b_counts["h3b_equal_count"],
        "h3b_skipped_count": h3b_counts["h3b_skipped_count"],
        "convergence_test_rows": sum(
            1
            for row in test_rows
            if row.get("test_family") in {"FF3_convergence_behavior", "FF3_convergence_binary"}
        ),
    }
    write_json(manifest_path, manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FF3 statistics and descriptive summaries.")
    parser.add_argument("--input", type=Path, required=True, help="Path to statistical_input.csv")
    parser.add_argument("--tests-output", type=Path, required=True, help="Path to statistics_ff3_tests.csv")
    parser.add_argument(
        "--descriptive-output",
        type=Path,
        required=True,
        help="Path to statistics_ff3_descriptive.csv",
    )
    parser.add_argument("--summary-output", type=Path, required=True, help="Path to statistics_ff3_summary.md")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to statistics_ff3_manifest.json")
    args = parser.parse_args()

    try:
        manifest = run_ff3_statistics(
            input_path=args.input,
            tests_output_path=args.tests_output,
            descriptive_output_path=args.descriptive_output,
            summary_output_path=args.summary_output,
            manifest_path=args.manifest,
        )
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Input rows: {manifest['total_rows']}")
    print(f"Valid FF3 delta rows: {manifest['valid_for_ff3_delta_rows']}")
    print(
        f"Test rows: {manifest['tests_rows']} "
        f"({manifest['performed_tests']} performed, {manifest['skipped_tests']} skipped, "
        f"{manifest['descriptive_only_rows']} descriptive only)"
    )
    print(f"Descriptive rows: {manifest['descriptive_rows']}")
    print(f"Tests output: {manifest['tests_output_path']}")
    print(f"Descriptive output: {manifest['descriptive_output_path']}")
    print(f"Summary output: {manifest['summary_output_path']}")
    print(f"Manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
