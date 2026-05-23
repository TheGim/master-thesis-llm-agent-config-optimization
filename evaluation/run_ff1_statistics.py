#!/usr/bin/env python3
"""Run compact FF1 statistics for chapter 6."""

import argparse
import csv
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scipy.stats import binomtest, fisher_exact, permutation_test
from statsmodels.stats.proportion import proportion_confint


TESTS_COLUMNS = [
    "research_question",
    "hypothesis",
    "test_family",
    "metric",
    "scope",
    "comparison",
    "group_a",
    "group_b",
    "n",
    "n_a",
    "n_b",
    "statistic",
    "estimate",
    "ci_lower",
    "ci_upper",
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
    "n",
    "success_within_3_iterations_count",
    "success_within_3_iterations_rate",
    "median_T_first",
    "median_N_fail",
    "median_N_rec_total",
    "median_D_debug_total",
    "median_C_max",
    "recovery_count",
    "recovery_rate",
    "debugging_count",
    "debugging_rate",
    "config_changed_count",
    "config_changed_rate",
    "partial_run_count",
]

REQUIRED_INPUT_COLUMNS = [
    "run_id",
    "target",
    "load_scenario",
    "condition",
    "run_status",
    "valid_for_ff1",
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
]

EFFORT_METRICS = ["N_fail", "N_rec_total", "D_debug_total", "C_max"]
BINARY_METRICS = ["has_recovery", "has_debugging", "config_changed"]
VALID_TEST_STATUSES = {
    "performed",
    "skipped_no_variance",
    "skipped_insufficient_groups",
    "skipped_not_feasible_exact",
}
EXACT_PERMUTATION_MAX_PARTITIONS = 100_000
ALPHA = 0.05


def safe_float(value: Any) -> float | None:
    """Parse a number without treating missing values as zero."""
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float):
        number = float(value)
        return None if math.isnan(number) else number
    if isinstance(value, str):
        stripped = value.strip().lower()
        if stripped in {"", "na", "n/a", "nan", "null", "none"}:
            return None
        try:
            number = float(stripped)
        except ValueError:
            return None
        return None if math.isnan(number) else number
    return None


def safe_int(value: Any) -> int | None:
    number = safe_float(value)
    if number is None:
        return None
    return int(number)


def safe_bool(value: Any) -> bool | None:
    """Parse a boolean without treating missing values as false."""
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


def format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return ""
        return f"{value:.12g}"
    return str(value)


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


def validate_input(rows: list[dict[str, str]], fieldnames: list[str] | None) -> list[str]:
    warnings: list[str] = []
    if not fieldnames:
        raise ValueError("Input file contains no header")

    missing_columns = [column for column in REQUIRED_INPUT_COLUMNS if column not in fieldnames]
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

    if not rows:
        raise ValueError("Input file contains no data rows")

    valid_rows = [row for row in rows if safe_bool(row.get("valid_for_ff1")) is True]
    if not valid_rows:
        raise ValueError("No rows with valid_for_ff1=true found")

    missing_success = [
        row.get("run_id", "<missing run_id>")
        for row in valid_rows
        if safe_bool(row.get("success_within_3_iterations")) is None
    ]
    if missing_success:
        example = ", ".join(missing_success[:5])
        raise ValueError(
            "success_within_3_iterations is missing or invalid for valid FF1 rows: "
            f"{example}"
        )

    conditions = {row.get("condition", "") for row in valid_rows}
    unexpected_conditions = sorted(conditions - {"pm", "no_pm"})
    if unexpected_conditions:
        warnings.append(
            "Condition-based tests expect only no_pm and pm; unexpected values: "
            + ", ".join(unexpected_conditions)
        )

    return warnings


def load_input(path: Path) -> tuple[list[dict[str, str]], list[str], list[str]]:
    if not path.exists():
        raise ValueError(f"Input file not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    warnings = validate_input(rows, fieldnames)
    return rows, fieldnames, warnings


def make_test_row(**kwargs: Any) -> dict[str, Any]:
    row = {column: "" for column in TESTS_COLUMNS}
    row.update({key: value for key, value in kwargs.items() if key in row})
    return row


def make_skipped_row(
    metric: str,
    status: str,
    scope: str,
    reason: str,
    *,
    comparison: str = "pm_vs_no_pm",
    group_a: str = "pm",
    group_b: str = "no_pm",
    n: int | None = None,
    n_a: int | None = None,
    n_b: int | None = None,
    method: str = "",
    library: str = "",
    hypothesis: str = "exploratory",
) -> dict[str, Any]:
    if status not in VALID_TEST_STATUSES:
        raise ValueError(f"Invalid test status: {status}")
    return make_test_row(
        research_question="FF1",
        hypothesis=hypothesis,
        test_family="FF1",
        metric=metric,
        scope=scope,
        comparison=comparison,
        group_a=group_a,
        group_b=group_b,
        n=n,
        n_a=n_a,
        n_b=n_b,
        test_status=status,
        method=method,
        library=library,
        notes=reason,
    )


def numeric_values(rows: list[dict[str, str]], metric: str) -> list[int]:
    return [value for row in rows if (value := safe_int(row.get(metric))) is not None]


def has_variance(values: list[Any]) -> bool:
    return len(values) >= 2 and len(set(values)) > 1


def median_or_none(values: list[int]) -> float | int | None:
    if not values:
        return None
    return statistics.median(values)


def rate(count: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return count / denominator


def count_true_and_false(rows: list[dict[str, str]], metric: str) -> tuple[int, int]:
    true_count = 0
    false_count = 0
    for row in rows:
        value = safe_bool(row.get(metric))
        if value is True:
            true_count += 1
        elif value is False:
            false_count += 1
    return true_count, false_count


def cliffs_delta(pm_values: list[int], no_pm_values: list[int]) -> float | None:
    if not pm_values or not no_pm_values:
        return None
    greater = sum(1 for pm_value in pm_values for no_pm_value in no_pm_values if pm_value > no_pm_value)
    less = sum(1 for pm_value in pm_values for no_pm_value in no_pm_values if pm_value < no_pm_value)
    return (greater - less) / (len(pm_values) * len(no_pm_values))


def h1_binomial_test(valid_rows: list[dict[str, str]]) -> dict[str, Any]:
    successes = sum(
        1 for row in valid_rows if safe_bool(row.get("success_within_3_iterations")) is True
    )
    n = len(valid_rows)
    result = binomtest(successes, n, p=0.8, alternative="greater")
    ci_lower, ci_upper = proportion_confint(
        count=successes, nobs=n, alpha=ALPHA, method="beta"
    )
    estimate = successes / n

    return make_test_row(
        research_question="FF1",
        hypothesis="H1",
        test_family="FF1",
        metric="success_within_3_iterations",
        scope="all_valid_ff1_runs",
        comparison="observed_proportion_vs_0.8",
        n=n,
        statistic=successes,
        estimate=estimate,
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        p_value=float(result.pvalue),
        alpha=ALPHA,
        significant_uncorrected=float(result.pvalue) < ALPHA,
        effect_size=estimate,
        effect_size_method="observed_proportion",
        test_status="performed",
        method="exact binomial test; Clopper-Pearson confidence interval",
        library="scipy.stats.binomtest; statsmodels.stats.proportion.proportion_confint",
        notes="Tests whether at least 80% of valid FF1 runs reached a runnable and evaluable configuration within 3 iterations.",
    )


def exact_permutation_row(
    metric: str,
    pm_values: list[int],
    no_pm_values: list[int],
    *,
    scope: str,
    notes_prefix: str = "",
) -> dict[str, Any]:
    def statistic(x: Any, y: Any) -> float:
        return float(statistics.median(list(x)) - statistics.median(list(y)))

    n_partitions = math.comb(len(pm_values) + len(no_pm_values), len(pm_values))
    result = permutation_test(
        (pm_values, no_pm_values),
        statistic,
        permutation_type="independent",
        vectorized=False,
        n_resamples=n_partitions,
        alternative="two-sided",
    )
    median_difference = statistic(pm_values, no_pm_values)
    delta = cliffs_delta(pm_values, no_pm_values)
    notes = (
        f"{notes_prefix}Exact enumeration over {n_partitions} partitions. "
        "Negative values indicate lower effort for PM."
    ).strip()

    return make_test_row(
        research_question="FF1",
        hypothesis="exploratory",
        test_family="FF1",
        metric=metric,
        scope=scope,
        comparison="pm_vs_no_pm",
        group_a="pm",
        group_b="no_pm",
        n=len(pm_values) + len(no_pm_values),
        n_a=len(pm_values),
        n_b=len(no_pm_values),
        statistic=median_difference,
        estimate=median_difference,
        p_value=float(result.pvalue),
        alpha=ALPHA,
        significant_uncorrected=float(result.pvalue) < ALPHA,
        effect_size=delta,
        effect_size_method="cliffs_delta",
        test_status="performed",
        method="exact permutation test; median(pm) - median(no_pm)",
        library="scipy.stats.permutation_test",
        notes=notes,
    )


def effort_metric_rows(
    valid_rows: list[dict[str, str]], metric: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    performed_rows: list[dict[str, Any]] = []
    skipped_rows: list[dict[str, Any]] = []
    pm_rows = [row for row in valid_rows if row.get("condition") == "pm"]
    no_pm_rows = [row for row in valid_rows if row.get("condition") == "no_pm"]
    pm_values = numeric_values(pm_rows, metric)
    no_pm_values = numeric_values(no_pm_rows, metric)
    all_values = pm_values + no_pm_values

    if not has_variance(all_values):
        skipped_rows.append(
            make_skipped_row(
                metric,
                "skipped_no_variance",
                "all_valid_ff1_runs",
                f"No variance across valid FF1 rows; median={format_value(median_or_none(all_values))}.",
                n=len(all_values),
                n_a=len(pm_values),
                n_b=len(no_pm_values),
                method="exact permutation test; median(pm) - median(no_pm)",
                library="scipy.stats.permutation_test",
            )
        )
        return performed_rows, skipped_rows

    if not pm_values or not no_pm_values:
        skipped_rows.append(
            make_skipped_row(
                metric,
                "skipped_insufficient_groups",
                "all_valid_ff1_runs",
                "At least one condition has no non-missing run-level values.",
                n=len(all_values),
                n_a=len(pm_values),
                n_b=len(no_pm_values),
                method="exact permutation test; median(pm) - median(no_pm)",
                library="scipy.stats.permutation_test",
            )
        )
        return performed_rows, skipped_rows

    n_partitions = math.comb(len(all_values), len(pm_values))
    if n_partitions <= EXACT_PERMUTATION_MAX_PARTITIONS:
        performed_rows.append(
            exact_permutation_row(metric, pm_values, no_pm_values, scope="all_valid_ff1_runs")
        )
        return performed_rows, skipped_rows

    skipped_rows.append(
        make_skipped_row(
            metric,
            "skipped_not_feasible_exact",
            "all_valid_ff1_runs",
            (
                f"Global exact permutation requires {n_partitions} partitions, above "
                f"the configured limit of {EXACT_PERMUTATION_MAX_PARTITIONS}; no Monte Carlo approximation used."
            ),
            n=len(all_values),
            n_a=len(pm_values),
            n_b=len(no_pm_values),
            method="exact permutation test; median(pm) - median(no_pm)",
            library="scipy.stats.permutation_test",
        )
    )

    strata: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in valid_rows:
        key = (row.get("target", ""), row.get("load_scenario", ""))
        strata.setdefault(key, []).append(row)

    for target, load_scenario in sorted(strata):
        stratum_rows = strata[(target, load_scenario)]
        scope = f"target={target};load_scenario={load_scenario}"
        stratum_pm_values = numeric_values(
            [row for row in stratum_rows if row.get("condition") == "pm"], metric
        )
        stratum_no_pm_values = numeric_values(
            [row for row in stratum_rows if row.get("condition") == "no_pm"], metric
        )
        stratum_values = stratum_pm_values + stratum_no_pm_values

        if not stratum_pm_values or not stratum_no_pm_values:
            skipped_rows.append(
                make_skipped_row(
                    metric,
                    "skipped_insufficient_groups",
                    scope,
                    "At least one condition is absent in this target/load_scenario subset.",
                    n=len(stratum_values),
                    n_a=len(stratum_pm_values),
                    n_b=len(stratum_no_pm_values),
                    method="exact permutation test; median(pm) - median(no_pm)",
                    library="scipy.stats.permutation_test",
                )
            )
            continue

        if not has_variance(stratum_values):
            skipped_rows.append(
                make_skipped_row(
                    metric,
                    "skipped_no_variance",
                    scope,
                    f"No variance in this target/load_scenario subset; median={format_value(median_or_none(stratum_values))}.",
                    n=len(stratum_values),
                    n_a=len(stratum_pm_values),
                    n_b=len(stratum_no_pm_values),
                    method="exact permutation test; median(pm) - median(no_pm)",
                    library="scipy.stats.permutation_test",
                )
            )
            continue

        stratum_partitions = math.comb(len(stratum_values), len(stratum_pm_values))
        if stratum_partitions > EXACT_PERMUTATION_MAX_PARTITIONS:
            skipped_rows.append(
                make_skipped_row(
                    metric,
                    "skipped_not_feasible_exact",
                    scope,
                    (
                        f"Subset exact permutation requires {stratum_partitions} partitions, above "
                        f"the configured limit of {EXACT_PERMUTATION_MAX_PARTITIONS}; no Monte Carlo approximation used."
                    ),
                    n=len(stratum_values),
                    n_a=len(stratum_pm_values),
                    n_b=len(stratum_no_pm_values),
                    method="exact permutation test; median(pm) - median(no_pm)",
                    library="scipy.stats.permutation_test",
                )
            )
            continue

        performed_rows.append(
            exact_permutation_row(
                metric,
                stratum_pm_values,
                stratum_no_pm_values,
                scope=scope,
                notes_prefix=f"Subset {target}/{load_scenario}. ",
            )
        )

    return performed_rows, skipped_rows


def fisher_metric_row(
    valid_rows: list[dict[str, str]], metric: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pm_rows = [row for row in valid_rows if row.get("condition") == "pm"]
    no_pm_rows = [row for row in valid_rows if row.get("condition") == "no_pm"]
    pm_true, pm_false = count_true_and_false(pm_rows, metric)
    no_pm_true, no_pm_false = count_true_and_false(no_pm_rows, metric)
    n_a = pm_true + pm_false
    n_b = no_pm_true + no_pm_false
    n = n_a + n_b
    values = [True] * (pm_true + no_pm_true) + [False] * (pm_false + no_pm_false)

    if not pm_rows or not no_pm_rows or n_a == 0 or n_b == 0:
        return [], [
            make_skipped_row(
                metric,
                "skipped_insufficient_groups",
                "all_valid_ff1_runs",
                "At least one condition has no non-missing binary values.",
                n=n,
                n_a=n_a,
                n_b=n_b,
                method="Fisher exact test",
                library="scipy.stats.fisher_exact",
            )
        ]

    if not has_variance(values):
        return [], [
            make_skipped_row(
                metric,
                "skipped_no_variance",
                "all_valid_ff1_runs",
                "No variance across valid FF1 rows; binary metric is reported descriptively only.",
                n=n,
                n_a=n_a,
                n_b=n_b,
                method="Fisher exact test",
                library="scipy.stats.fisher_exact",
            )
        ]

    table = [[pm_true, pm_false], [no_pm_true, no_pm_false]]
    odds_ratio, p_value = fisher_exact(table, alternative="two-sided")
    pm_rate = pm_true / n_a
    no_pm_rate = no_pm_true / n_b
    risk_difference = pm_rate - no_pm_rate

    return [
        make_test_row(
            research_question="FF1",
            hypothesis="exploratory",
            test_family="FF1",
            metric=metric,
            scope="all_valid_ff1_runs",
            comparison="pm_vs_no_pm",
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
                f"table=[[{pm_true},{pm_false}],[{no_pm_true},{no_pm_false}]]; "
                f"pm_rate={pm_rate:.4f}; no_pm_rate={no_pm_rate:.4f}"
            ),
        )
    ], []


def descriptive_row(rows: list[dict[str, str]], scope: str, group: str) -> dict[str, Any]:
    n = len(rows)
    success_true, success_false = count_true_and_false(rows, "success_within_3_iterations")
    recovery_true, recovery_false = count_true_and_false(rows, "has_recovery")
    debugging_true, debugging_false = count_true_and_false(rows, "has_debugging")
    config_changed_true, config_changed_false = count_true_and_false(rows, "config_changed")

    return {
        "scope": scope,
        "group": group,
        "n": n,
        "success_within_3_iterations_count": success_true,
        "success_within_3_iterations_rate": rate(success_true, success_true + success_false),
        "median_T_first": median_or_none(numeric_values(rows, "T_first")),
        "median_N_fail": median_or_none(numeric_values(rows, "N_fail")),
        "median_N_rec_total": median_or_none(numeric_values(rows, "N_rec_total")),
        "median_D_debug_total": median_or_none(numeric_values(rows, "D_debug_total")),
        "median_C_max": median_or_none(numeric_values(rows, "C_max")),
        "recovery_count": recovery_true,
        "recovery_rate": rate(recovery_true, recovery_true + recovery_false),
        "debugging_count": debugging_true,
        "debugging_rate": rate(debugging_true, debugging_true + debugging_false),
        "config_changed_count": config_changed_true,
        "config_changed_rate": rate(config_changed_true, config_changed_true + config_changed_false),
        "partial_run_count": sum(1 for row in rows if row.get("run_status") == "partial"),
    }


def descriptive_rows(valid_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    rows = [descriptive_row(valid_rows, "all", "all")]
    for target in sorted({row.get("target", "") for row in valid_rows}):
        rows.append(
            descriptive_row(
                [row for row in valid_rows if row.get("target", "") == target],
                "by_target",
                target,
            )
        )
    for load_scenario in sorted({row.get("load_scenario", "") for row in valid_rows}):
        rows.append(
            descriptive_row(
                [row for row in valid_rows if row.get("load_scenario", "") == load_scenario],
                "by_load_scenario",
                load_scenario,
            )
        )
    for condition in sorted({row.get("condition", "") for row in valid_rows}):
        rows.append(
            descriptive_row(
                [row for row in valid_rows if row.get("condition", "") == condition],
                "by_condition",
                condition,
            )
        )
    return rows


def md_number(value: Any) -> str:
    parsed = safe_float(value)
    if parsed is None:
        return ""
    if 0 < abs(parsed) < 0.001:
        return f"{parsed:.3g}"
    return f"{parsed:.3f}"


def summary_markdown(
    valid_rows: list[dict[str, str]],
    h1_row: dict[str, Any],
    tests_rows: list[dict[str, Any]],
    description_rows: list[dict[str, Any]],
) -> str:
    n = len(valid_rows)
    successes = int(h1_row["statistic"])
    all_row = next(row for row in description_rows if row["scope"] == "all")
    by_target = [row for row in description_rows if row["scope"] == "by_target"]
    by_condition = [row for row in description_rows if row["scope"] == "by_condition"]
    skipped = [row for row in tests_rows if str(row.get("test_status")).startswith("skipped")]

    lines = [
        "# FF1 Statistics Summary",
        "",
        f"- Valid FF1 runs: {n}",
        f"- Successful within 3 iterations: {successes}/{n} ({successes / n:.1%})",
        (
            "- H1 exact binomial test against p0=0.8: "
            f"p={md_number(h1_row['p_value'])}, "
            f"95% Clopper-Pearson CI=[{md_number(h1_row['ci_lower'])}, {md_number(h1_row['ci_upper'])}]"
        ),
        (
            "- Overall indicators: "
            f"recovery {all_row['recovery_count']}/{n} ({md_number(all_row['recovery_rate'])}), "
            f"debugging {all_row['debugging_count']}/{n} ({md_number(all_row['debugging_rate'])}), "
            f"config changed {all_row['config_changed_count']}/{n} ({md_number(all_row['config_changed_rate'])})"
        ),
        "",
        "## By Target",
        "",
        "| Target | n | Success <=3 | Median T_first | Median N_fail | Median N_rec_total | Median D_debug_total | Median C_max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in by_target:
        lines.append(
            f"| {row['group']} | {row['n']} | {md_number(row['success_within_3_iterations_rate'])} | "
            f"{format_value(row['median_T_first'])} | {format_value(row['median_N_fail'])} | "
            f"{format_value(row['median_N_rec_total'])} | {format_value(row['median_D_debug_total'])} | "
            f"{format_value(row['median_C_max'])} |"
        )

    lines.extend(
        [
            "",
            "## By Condition",
            "",
            "| Condition | n | Success <=3 | Recovery | Debugging | Config Changed |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in by_condition:
        lines.append(
            f"| {row['group']} | {row['n']} | {md_number(row['success_within_3_iterations_rate'])} | "
            f"{md_number(row['recovery_rate'])} | {md_number(row['debugging_rate'])} | "
            f"{md_number(row['config_changed_rate'])} |"
        )

    lines.extend(["", "## Skipped Tests", ""])
    if skipped:
        for row in skipped:
            lines.append(f"- {row['metric']} ({row['scope']}): {row['test_status']} - {row['notes']}")
    else:
        lines.append("- None.")

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Partial runs with valid_for_ff1=true remain included for FF1.",
            "- Metrics without variance are reported descriptively only.",
            "- Non-significant or skipped tests are not interpreted as evidence of no effect.",
            "",
        ]
    )
    return "\n".join(lines)


def run_ff1_statistics(
    input_path: Path,
    tests_output_path: Path,
    descriptive_output_path: Path | None = None,
    summary_output_path: Path | None = None,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    if descriptive_output_path is None:
        descriptive_output_path = tests_output_path.parent / "statistics_ff1_descriptive.csv"
    if summary_output_path is None:
        summary_output_path = tests_output_path.parent / "statistics_ff1_summary.md"
    if manifest_path is None:
        manifest_path = tests_output_path.parent / "statistics_ff1_manifest.json"

    rows, _fieldnames, validation_warnings = load_input(input_path)
    valid_rows = [row for row in rows if safe_bool(row.get("valid_for_ff1")) is True]

    h1_row = h1_binomial_test(valid_rows)
    performed_effort_rows: list[dict[str, Any]] = []
    performed_fisher_rows: list[dict[str, Any]] = []
    skipped_rows: list[dict[str, Any]] = []

    for metric in EFFORT_METRICS:
        performed, skipped = effort_metric_rows(valid_rows, metric)
        performed_effort_rows.extend(performed)
        skipped_rows.extend(skipped)

    for metric in BINARY_METRICS:
        performed, skipped = fisher_metric_row(valid_rows, metric)
        performed_fisher_rows.extend(performed)
        skipped_rows.extend(skipped)

    tests_rows = [h1_row] + performed_effort_rows + performed_fisher_rows + skipped_rows
    write_csv(tests_output_path, tests_rows, TESTS_COLUMNS)

    description_rows = descriptive_rows(valid_rows)
    write_csv(descriptive_output_path, description_rows, DESCRIPTIVE_COLUMNS)

    write_markdown(
        summary_output_path,
        summary_markdown(valid_rows, h1_row, tests_rows, description_rows),
    )

    successes = int(h1_row["statistic"])
    performed_tests = sum(1 for row in tests_rows if row.get("test_status") == "performed")
    skipped_tests = sum(1 for row in tests_rows if str(row.get("test_status")).startswith("skipped"))
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_path": str(input_path),
        "tests_output_path": str(tests_output_path),
        "descriptive_output_path": str(descriptive_output_path),
        "summary_output_path": str(summary_output_path),
        "total_rows": len(rows),
        "valid_for_ff1_rows": len(valid_rows),
        "success_within_3_iterations_successes": successes,
        "success_within_3_iterations_rate": successes / len(valid_rows),
        "tests_rows": len(tests_rows),
        "performed_tests": performed_tests,
        "skipped_tests": skipped_tests,
        "descriptive_rows": len(description_rows),
        "methods_used": [
            "exact binomial test",
            "Clopper-Pearson confidence interval",
            "exact permutation test",
            "Cliff's Delta",
            "Fisher exact test",
            "descriptive statistics",
        ],
        "libraries_used": [
            "scipy.stats.binomtest",
            "scipy.stats.fisher_exact",
            "scipy.stats.permutation_test",
            "statsmodels.stats.proportion.proportion_confint",
        ],
        "validation_warnings": validation_warnings,
    }
    write_json(manifest_path, manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run compact FF1 statistics.")
    parser.add_argument("--input", type=Path, required=True, help="Path to statistical_input.csv")
    parser.add_argument("--tests-output", type=Path, help="Path to statistics_ff1_tests.csv")
    parser.add_argument(
        "--descriptive-output", type=Path, help="Path to statistics_ff1_descriptive.csv"
    )
    parser.add_argument("--summary-output", type=Path, help="Path to statistics_ff1_summary.md")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to manifest JSON")
    parser.add_argument("--output", type=Path, help="Backward-compatible alias for tests output")
    args = parser.parse_args()

    tests_output_path = args.tests_output or args.output
    if tests_output_path is None:
        print("Error: --tests-output is required unless --output is provided", file=sys.stderr)
        return 1

    try:
        manifest = run_ff1_statistics(
            input_path=args.input,
            tests_output_path=tests_output_path,
            descriptive_output_path=args.descriptive_output,
            summary_output_path=args.summary_output,
            manifest_path=args.manifest,
        )
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Input rows: {manifest['total_rows']}")
    print(f"Valid FF1 rows: {manifest['valid_for_ff1_rows']}")
    print(
        "Successes within 3 iterations: "
        f"{manifest['success_within_3_iterations_successes']}"
    )
    print(f"Observed success rate: {manifest['success_within_3_iterations_rate']:.4f}")
    print(
        f"Test rows: {manifest['tests_rows']} "
        f"({manifest['performed_tests']} performed, {manifest['skipped_tests']} skipped)"
    )
    print(f"Descriptive rows: {manifest['descriptive_rows']}")
    print(f"Tests output: {manifest['tests_output_path']}")
    print(f"Descriptive output: {manifest['descriptive_output_path']}")
    print(f"Summary output: {manifest['summary_output_path']}")
    print(f"Manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
