#!/usr/bin/env python3
"""
Build run-level metrics from iteration-level data.

This module aggregates iteration-level metrics from iterations.csv
into run-level metrics for thesis chapter 5.2:
- FF1: correction effort until first executable configuration
- FF2/FF3: final/best run performance and adaptivity

Usage:
    python -m evaluation.build_run_metrics \
        --iterations evaluation/out/iterations.csv \
        --output evaluation/out/run_metrics.csv \
        --tau 0.95
"""

import argparse
import csv
import json
import logging
import statistics
from pathlib import Path
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# Output CSV columns in order
CSV_COLUMNS = [
    # Identifiers
    "run_id",
    "run_dir",
    "target",
    "load_scenario",
    "condition",
    "run_index",
    "primary_metric_name",
    # Basic run metrics
    "total_iterations",
    "successful_iterations",
    "failed_iterations_total",
    # FF1 metrics
    "T_first",
    "success_within_3_iterations",
    "N_fail",
    "N_rec_until_first_success",
    "N_rec_total",
    "D_debug_total",
    "C_max",
    # FF2/FF3 shared metrics
    "Y_initial",
    "Y_final",
    "best_iteration",
    "final_iteration",
    "final_iteration_metric",
    "converged",
    "T_tau_95",
    # FF3 adaptivity metrics
    "mean_delta",
    "median_delta",
    "positive_delta_share",
    "negative_delta_share",
    "zero_delta_share",
    "best_delta",
    "worst_delta",
    # System load
    "mean_system_load_cpu_percent",
    "mean_system_load_memory_percent",
    "mean_system_load_load_1min",
    # Parameter changes
    "changed_parameters_count_total",
    "changed_parameters_unique",
    "changed_parameters_unique_count",
]


def safe_float(value: Any) -> float | None:
    """Safely parse a value as float."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def safe_int(value: Any) -> int | None:
    """Safely parse a value as int."""
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (ValueError, TypeError):
        return None


def parse_json_list(value: str) -> list[str]:
    """Parse changed parameter names from legacy lists or value maps."""
    if not value or value == "":
        return []
    try:
        result = json.loads(value)
        if isinstance(result, list):
            return [str(x) for x in result]
        if isinstance(result, dict):
            return [str(key) for key in result.keys()]
        return []
    except (json.JSONDecodeError, TypeError):
        return []


def compute_deltas(successful_metrics: list[tuple[int, float]]) -> dict[str, Any]:
    """
    Compute relative deltas between consecutive successful iterations.

    Args:
        successful_metrics: List of (iteration, metric_value) tuples, sorted by iteration

    Returns:
        Dictionary with delta metrics
    """
    result = {
        "mean_delta": "",
        "median_delta": "",
        "positive_delta_share": "",
        "negative_delta_share": "",
        "zero_delta_share": "",
        "best_delta": "",
        "worst_delta": "",
    }

    if len(successful_metrics) < 2:
        return result

    deltas = []
    for i in range(1, len(successful_metrics)):
        _, y_prev = successful_metrics[i - 1]
        _, y_current = successful_metrics[i]

        if y_prev == 0 or y_prev is None:
            continue

        delta = (y_current - y_prev) / abs(y_prev)
        deltas.append(delta)

    if not deltas:
        return result

    positive = sum(1 for d in deltas if d > 0)
    negative = sum(1 for d in deltas if d < 0)
    zero = sum(1 for d in deltas if d == 0)
    total = len(deltas)

    result["mean_delta"] = statistics.mean(deltas)
    result["median_delta"] = statistics.median(deltas)
    result["positive_delta_share"] = positive / total
    result["negative_delta_share"] = negative / total
    result["zero_delta_share"] = zero / total
    result["best_delta"] = max(deltas)
    result["worst_delta"] = min(deltas)

    return result


def compute_run_metrics(rows: list[dict[str, Any]], tau: float) -> dict[str, Any]:
    """
    Compute run-level metrics from iteration rows.

    Args:
        rows: List of iteration rows for one run
        tau: Threshold for T_tau computation (e.g., 0.95)

    Returns:
        Dictionary with all run-level metrics
    """
    if not rows:
        raise ValueError("Cannot compute metrics for empty row list")

    # Get run identifiers from first row
    first_row = rows[0]
    run_id = first_row["run_id"]
    run_dir = first_row["run_dir"]
    target = first_row["target"]
    load_scenario = first_row["load_scenario"]
    condition = first_row["condition"]
    run_index = first_row["run_index"]

    # Get primary metric name from first successful row
    primary_metric_name = ""
    for row in rows:
        if row.get("primary_metric_name"):
            primary_metric_name = row["primary_metric_name"]
            break

    # Basic counts
    total_iterations = len(rows)
    successful_iterations = sum(1 for r in rows if str(r.get("z_success", "0")) == "1")
    failed_iterations_total = total_iterations - successful_iterations

    # Parse iterations with metrics
    iterations_data = []
    for row in rows:
        iteration = safe_int(row.get("iteration"))
        z_success = str(row.get("z_success", "0")) == "1"
        metric = safe_float(row.get("aggregated_score_y_tilde"))

        if iteration is not None:
            iterations_data.append({
                "iteration": iteration,
                "z_success": z_success,
                "metric": metric,
                "row": row,
            })

    # Sort by iteration number
    iterations_data.sort(key=lambda x: x["iteration"])

    # Successful iterations with valid metrics
    successful_with_metrics = [
        (d["iteration"], d["metric"])
        for d in iterations_data
        if d["z_success"] and d["metric"] is not None
    ]

    # T_first: smallest iteration with z_success == 1
    T_first = ""
    for d in iterations_data:
        if d["z_success"]:
            T_first = d["iteration"]
            break

    # success_within_3_iterations
    success_within_3 = ""
    if T_first != "":
        success_within_3 = T_first <= 3
    else:
        success_within_3 = False

    # N_fail: failed iterations before T_first
    N_fail = 0
    if T_first != "":
        for d in iterations_data:
            if d["iteration"] < T_first and not d["z_success"]:
                N_fail += 1
    else:
        # Count all failed iterations if no success
        N_fail = failed_iterations_total

    # Recovery/debug/config metrics from execution data
    N_rec_until_first_success = 0
    N_rec_total = 0
    D_debug_total = 0  # Sum of errors_count
    C_max = 0

    for d in iterations_data:
        row = d["row"]
        recovery = safe_int(row.get("recovery_attempts"))
        errors = safe_int(row.get("errors_count"))
        config_ver = safe_int(row.get("config_versions"))

        if recovery is not None:
            N_rec_total += recovery
            if T_first != "" and d["iteration"] < T_first:
                N_rec_until_first_success += recovery
            elif T_first != "" and d["iteration"] == T_first:
                N_rec_until_first_success += recovery

        if errors is not None:
            D_debug_total += errors

        if config_ver is not None and config_ver > C_max:
            C_max = config_ver

    # Y_initial: iteration 0 if successful, else first successful
    Y_initial = ""
    iter_0_data = next((d for d in iterations_data if d["iteration"] == 0), None)
    if iter_0_data and iter_0_data["z_success"] and iter_0_data["metric"] is not None:
        Y_initial = iter_0_data["metric"]
    elif successful_with_metrics:
        Y_initial = successful_with_metrics[0][1]

    # Y_final: maximum successful metric
    Y_final = ""
    if successful_with_metrics:
        Y_final = max(m for _, m in successful_with_metrics)

    # best_iteration: first iteration reaching Y_final
    best_iteration = ""
    if Y_final != "":
        for iteration, metric in successful_with_metrics:
            if metric == Y_final:
                best_iteration = iteration
                break

    # final_iteration: largest iteration number
    final_iteration = ""
    if iterations_data:
        final_iteration = max(d["iteration"] for d in iterations_data)

    # final_iteration_metric: metric of last successful iteration
    final_iteration_metric = ""
    if successful_with_metrics:
        final_iteration_metric = successful_with_metrics[-1][1]

    # converged: check if no improvement after best_iteration
    converged = ""
    if best_iteration != "" and Y_final != "":
        # Find successful iterations after best_iteration
        after_best = [
            (i, m) for i, m in successful_with_metrics
            if i > best_iteration
        ]
        if after_best:
            # Check if any later iteration improves Y_final
            improves = any(m > Y_final for _, m in after_best)
            converged = not improves
        else:
            converged = False

    # T_tau_95: smallest successful iteration >= tau * Y_final
    T_tau = ""
    if Y_final != "" and successful_with_metrics:
        threshold = tau * Y_final
        for iteration, metric in successful_with_metrics:
            if metric >= threshold:
                T_tau = iteration
                break

    # Delta metrics
    delta_metrics = compute_deltas(successful_with_metrics)

    # System load means
    cpu_values = []
    mem_values = []
    load_values = []
    for row in rows:
        cpu = safe_float(row.get("system_load_cpu_percent"))
        mem = safe_float(row.get("system_load_memory_percent"))
        load1 = safe_float(row.get("system_load_load_1min"))
        if cpu is not None:
            cpu_values.append(cpu)
        if mem is not None:
            mem_values.append(mem)
        if load1 is not None:
            load_values.append(load1)

    mean_cpu = statistics.mean(cpu_values) if cpu_values else ""
    mean_mem = statistics.mean(mem_values) if mem_values else ""
    mean_load = statistics.mean(load_values) if load_values else ""

    # Parameter changes
    all_params = []
    unique_params = set()
    for row in rows:
        params = parse_json_list(row.get("parameters_changed", ""))
        all_params.extend(params)
        unique_params.update(params)

    changed_params_total = len(all_params)
    changed_params_unique = json.dumps(sorted(unique_params))
    changed_params_unique_count = len(unique_params)

    return {
        "run_id": run_id,
        "run_dir": run_dir,
        "target": target,
        "load_scenario": load_scenario,
        "condition": condition,
        "run_index": run_index,
        "primary_metric_name": primary_metric_name,
        # Basic
        "total_iterations": total_iterations,
        "successful_iterations": successful_iterations,
        "failed_iterations_total": failed_iterations_total,
        # FF1
        "T_first": T_first,
        "success_within_3_iterations": success_within_3,
        "N_fail": N_fail,
        "N_rec_until_first_success": N_rec_until_first_success,
        "N_rec_total": N_rec_total,
        "D_debug_total": D_debug_total,
        "C_max": C_max,
        # FF2/FF3
        "Y_initial": Y_initial,
        "Y_final": Y_final,
        "best_iteration": best_iteration,
        "final_iteration": final_iteration,
        "final_iteration_metric": final_iteration_metric,
        "converged": converged,
        "T_tau_95": T_tau,
        # Deltas
        **delta_metrics,
        # System load
        "mean_system_load_cpu_percent": mean_cpu,
        "mean_system_load_memory_percent": mean_mem,
        "mean_system_load_load_1min": mean_load,
        # Parameters
        "changed_parameters_count_total": changed_params_total,
        "changed_parameters_unique": changed_params_unique,
        "changed_parameters_unique_count": changed_params_unique_count,
    }


def validate_run_consistency(
    run_id: str, rows: list[dict[str, Any]]
) -> None:
    """
    Validate that all rows for a run_id have consistent metadata.

    Raises ValueError if inconsistency is found.
    """
    if not rows:
        return

    first = rows[0]
    expected = (
        first["target"],
        first["load_scenario"],
        first["condition"],
        first["run_index"],
    )

    for row in rows[1:]:
        actual = (
            row["target"],
            row["load_scenario"],
            row["condition"],
            row["run_index"],
        )
        if actual != expected:
            raise ValueError(
                f"run_id '{run_id}' maps to multiple combinations:\n"
                f"  Expected: {expected}\n"
                f"  Got: {actual}"
            )


def load_iterations(path: Path) -> list[dict[str, Any]]:
    """Load iterations from CSV file."""
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def group_by_run_id(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group iteration rows by run_id."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        run_id = row["run_id"]
        if run_id not in groups:
            groups[run_id] = []
        groups[run_id].append(row)
    return groups


def build_run_metrics(
    iterations_path: Path,
    output_path: Path,
    tau: float = 0.95,
) -> None:
    """
    Build run-level metrics from iteration-level data.

    Args:
        iterations_path: Path to iterations.csv
        output_path: Path to output run_metrics.csv
        tau: Threshold for T_tau computation
    """
    logger.info(f"Loading iterations from {iterations_path}")
    rows = load_iterations(iterations_path)
    logger.info(f"Loaded {len(rows)} iteration rows")

    # Group by run_id
    run_groups = group_by_run_id(rows)
    logger.info(f"Found {len(run_groups)} run groups")

    # Validate consistency and compute metrics
    run_metrics = []
    runs_without_success = 0

    for run_id, run_rows in run_groups.items():
        # Validate consistency
        validate_run_consistency(run_id, run_rows)

        # Compute metrics
        metrics = compute_run_metrics(run_rows, tau)
        run_metrics.append(metrics)

        if metrics["successful_iterations"] == 0:
            runs_without_success += 1

    # Sort by target, load_scenario, condition, run_index
    def sort_key(m):
        run_idx = m["run_index"]
        try:
            run_idx_int = int(run_idx) if run_idx else 0
        except ValueError:
            run_idx_int = 0
        return (m["target"], m["load_scenario"], m["condition"], run_idx_int)

    run_metrics.sort(key=sort_key)

    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write output
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(run_metrics)

    logger.info(f"Wrote {len(run_metrics)} run metrics to {output_path}")

    # Print summary
    targets = set(m["target"] for m in run_metrics)
    scenarios = set(m["load_scenario"] for m in run_metrics)
    conditions = set(m["condition"] for m in run_metrics)

    print("\n=== Run Metrics Summary ===")
    print(f"Input rows: {len(rows)}")
    print(f"Run groups: {len(run_groups)}")
    print(f"Targets: {len(targets)} ({', '.join(sorted(targets))})")
    print(f"Load scenarios: {len(scenarios)} ({', '.join(sorted(scenarios))})")
    print(f"Conditions: {len(conditions)} ({', '.join(sorted(conditions))})")
    print(f"Runs without success: {runs_without_success}")
    print(f"Output: {output_path}")

    # Matrix validation warnings
    if len(run_metrics) != 90:
        logger.warning(
            f"Expected 90 runs, got {len(run_metrics)}. "
            "Dataset may be incomplete."
        )

    if len(targets) != 3:
        logger.warning(f"Expected 3 targets, got {len(targets)}")

    if len(scenarios) != 3:
        logger.warning(f"Expected 3 load scenarios, got {len(scenarios)}")

    if len(conditions) != 2:
        logger.warning(f"Expected 2 conditions, got {len(conditions)}")

    # Check runs per combination
    from collections import Counter
    combo_counts = Counter(
        (m["target"], m["load_scenario"], m["condition"])
        for m in run_metrics
    )
    for combo, count in combo_counts.items():
        if count != 5:
            logger.warning(
                f"Expected 5 runs for {combo}, got {count}"
            )


def main():
    parser = argparse.ArgumentParser(
        description="Build run-level metrics from iteration-level data"
    )
    parser.add_argument(
        "--iterations",
        type=str,
        default="evaluation/out/iterations.csv",
        help="Path to iterations CSV",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evaluation/out/run_metrics.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=0.95,
        help="Threshold for T_tau computation (default: 0.95)",
    )

    args = parser.parse_args()

    iterations_path = Path(args.iterations)
    output_path = Path(args.output)

    if not iterations_path.exists():
        logger.error(f"Iterations file not found: {iterations_path}")
        return 1

    build_run_metrics(iterations_path, output_path, args.tau)
    return 0


if __name__ == "__main__":
    exit(main())
