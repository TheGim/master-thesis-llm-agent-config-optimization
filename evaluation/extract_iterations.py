#!/usr/bin/env python3
"""
Extract iteration-level metrics from optimization run outputs.

This module scans optimization result directories and extracts normalized
iteration-level data for the final thesis evaluation (Chapter 5.2.4).

Usage:
    python -m evaluation.extract_iterations \
        --results-root results_final \
        --output evaluation/out/iterations.csv
"""

import argparse
import csv
import json
import logging
import re
import statistics
from pathlib import Path
from typing import Any, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# Primary metric priority by target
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
    "mb_per_second",
    "bandwidth",
]

# CSV columns in order
CSV_COLUMNS = [
    "run_id",
    "run_dir",
    "target",
    "load_scenario",
    "condition",
    "run_index",
    "iteration",
    "z_success",
    "primary_metric_name",
    "raw_metric_m",
    "score_y",
    "aggregated_score_y_tilde",
    "benchmark_repetitions",
    "is_baseline",
    "is_best_so_far",
    "parameters_changed",
    # Execution/recovery fields for FF1
    "execution_success",
    "execution_attempts",
    "recovery_attempts",
    "config_versions",
    "errors_count",
    # System load
    "system_load_cpu_percent",
    "system_load_memory_percent",
    "system_load_load_1min",
]


def select_primary_metric(
    metrics: dict[str, Any], target: str
) -> tuple[str, float] | None:
    """
    Select the primary benchmark metric from a metrics dictionary.

    Priority:
    1. Target-specific metrics (PostgreSQL: tps, Nginx: rps, LibVPX: fps)
    2. Generic fallback priority list
    3. First numeric metric found
    4. None if no numeric metric exists

    Args:
        metrics: Dictionary of metric name to value
        target: Target software name (postgresql, nginx, libvpx)

    Returns:
        Tuple of (metric_name, metric_value) or None
    """
    if not metrics:
        return None

    target_lower = target.lower() if target else ""

    # Build priority list: target-specific first, then generic
    priority_list = []
    if target_lower in PRIMARY_METRIC_PRIORITY:
        priority_list.extend(PRIMARY_METRIC_PRIORITY[target_lower])
    priority_list.extend(GENERIC_METRIC_PRIORITY)

    # Check priority metrics (case-insensitive, partial match)
    for priority_metric in priority_list:
        for metric_name, value in metrics.items():
            metric_lower = metric_name.lower()
            # Match if priority metric is substring or exact match
            if priority_metric in metric_lower or metric_lower == priority_metric:
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    return (metric_name, float(value))

    # Fallback: first numeric metric
    for metric_name, value in metrics.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return (metric_name, float(value))

    return None


def extract_run_id(
    history_data: dict[str, Any],
    run_dir: Path,
    target: str,
    load_scenario: str
) -> str:
    """Extract or derive a unique run ID.

    Format: {target}_{scenario}_{run_name}
    Example: nginx_moderate_run_01_full_no_pm
    """
    # Try meta.run_id first (if already unique)
    if "meta" in history_data and "run_id" in history_data["meta"]:
        meta_id = str(history_data["meta"]["run_id"])
        # Check if meta_id already contains target info
        if target.lower() in meta_id.lower():
            return meta_id

    # Build unique ID from target, scenario, and run name
    run_name = run_dir.name
    return f"{target}_{load_scenario}_{run_name}"


def extract_target(history_data: dict[str, Any], run_dir: Path) -> str:
    """Extract target software name."""
    # Direct target field
    if "target" in history_data:
        return str(history_data["target"])

    # meta.target
    if "meta" in history_data and "target" in history_data["meta"]:
        return str(history_data["meta"]["target"])

    # Infer from path
    path_str = str(run_dir).lower()
    for target in ["postgresql", "nginx", "libvpx"]:
        if target in path_str:
            return target

    return "unknown"


def extract_load_scenario(history_data: dict[str, Any], run_dir: Path) -> str:
    """Extract load scenario (idle, moderate, high)."""
    # Check metadata
    for key in ["load_scenario", "scenario"]:
        if key in history_data:
            return str(history_data[key])
        if "meta" in history_data and key in history_data["meta"]:
            return str(history_data["meta"][key])

    # Infer from path
    path_str = str(run_dir).lower()
    if "s1_idle" in path_str or "idle" in path_str:
        return "idle"
    elif "s2_moderate" in path_str or "moderate" in path_str:
        return "moderate"
    elif "s3_high" in path_str or "high" in path_str:
        return "high"

    return "unknown"


def extract_condition(history_data: dict[str, Any], run_dir: Path) -> str:
    """Extract condition (pm or no_pm)."""
    # Check metadata
    for key in ["condition", "pm_enabled", "use_pm"]:
        if key in history_data:
            val = history_data[key]
            if isinstance(val, bool):
                return "pm" if val else "no_pm"
            return str(val)
        if "meta" in history_data and key in history_data["meta"]:
            val = history_data["meta"][key]
            if isinstance(val, bool):
                return "pm" if val else "no_pm"
            return str(val)

    # Infer from directory name
    dir_name = run_dir.name.lower()
    if "with_pm" in dir_name:
        return "pm"
    elif "no_pm" in dir_name:
        return "no_pm"

    return "unknown"


def extract_run_index(run_dir: Path) -> str:
    """Extract numeric run index from directory name."""
    dir_name = run_dir.name
    # Match patterns like run_01, run_10, etc.
    match = re.search(r"run[_-]?(\d+)", dir_name, re.IGNORECASE)
    if match:
        return str(int(match.group(1)))
    return ""


def get_iteration_history(history_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Get iteration history from various possible JSON shapes."""
    # Shape A/B: history array
    if "history" in history_data:
        return history_data["history"]

    # Shape C: iterations array
    if "iterations" in history_data:
        return history_data["iterations"]

    return []


def load_iteration_files(run_dir: Path) -> dict[int, dict[str, Any]]:
    """Load individual iteration files and return by iteration number."""
    iterations_dir = run_dir / "optimization_iterations"
    result = {}

    if not iterations_dir.exists():
        return result

    for iter_file in iterations_dir.glob("iteration_*.json"):
        try:
            with open(iter_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if "iteration" in data:
                    result[data["iteration"]] = data
        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Failed to load {iter_file}: {e}")

    return result


def merge_iteration_data(
    history_iter: dict[str, Any], file_iter: dict[str, Any] | None
) -> dict[str, Any]:
    """Merge iteration data from history and individual file."""
    if not file_iter:
        return history_iter

    # Start with history data, overlay with file data for richer fields
    merged = dict(history_iter)

    # Prefer file data for these fields if present and richer
    for key in ["system_load", "execution", "metrics", "parameters"]:
        if key in file_iter:
            if key not in merged:
                merged[key] = file_iter[key]
            elif isinstance(file_iter[key], dict) and isinstance(merged[key], dict):
                # Merge dicts, file takes precedence
                merged_dict = dict(merged[key])
                merged_dict.update(file_iter[key])
                merged[key] = merged_dict

    return merged


def compute_parameters_changed(
    current_params: dict[str, Any] | None,
    previous_params: dict[str, Any] | None
) -> dict[str, Any]:
    """Compute which parameters changed between iterations.

    Returns:
        Dict mapping parameter names to their new values.
    """
    if not current_params:
        return {}
    if not previous_params:
        return dict(current_params)

    changed = {}
    for key, value in current_params.items():
        if key not in previous_params or previous_params[key] != value:
            changed[key] = value

    return changed


def extract_system_load(
    iteration_data: dict[str, Any]
) -> tuple[str, str, str]:
    """Extract system load metrics."""
    cpu_percent = ""
    memory_percent = ""
    load_1min = ""

    sys_load = iteration_data.get("system_load", {})
    if sys_load:
        # CPU
        cpu_data = sys_load.get("cpu", {})
        if "user_percent" in cpu_data and "system_percent" in cpu_data:
            total_cpu = cpu_data["user_percent"] + cpu_data["system_percent"]
            cpu_percent = str(total_cpu)

        # Memory
        mem_data = sys_load.get("memory", {})
        if "used_percent" in mem_data:
            memory_percent = str(mem_data["used_percent"])

        # Load average
        load_avg = sys_load.get("load_average", {})
        if "1min" in load_avg:
            load_1min = str(load_avg["1min"])

    return cpu_percent, memory_percent, load_1min


def compute_aggregated_score(
    metrics: dict[str, Any], primary_metric_name: str | None
) -> tuple[float | None, int]:
    """
    Compute aggregated score from metrics.

    If multiple repetition values are available, use median.

    Returns:
        Tuple of (aggregated_score, repetition_count)
    """
    if not primary_metric_name or not metrics:
        return None, 1

    # Check for explicit repetition data (e.g., iterations_completed)
    repetitions = 1
    for key in ["iterations_completed", "repetitions", "samples"]:
        for metric_key in metrics:
            if key in metric_key.lower():
                val = metrics[metric_key]
                if isinstance(val, int) and val > 0:
                    repetitions = val
                    break

    # Get the primary metric value
    if primary_metric_name in metrics:
        value = metrics[primary_metric_name]
        if isinstance(value, (int, float)):
            return float(value), repetitions

    return None, repetitions


def extract_iterations_from_run(
    run_dir: Path, results_root: Path
) -> list[dict[str, Any]]:
    """Extract all iteration rows from a single run directory."""
    history_file = run_dir / "optimization_history.json"
    rows = []

    try:
        with open(history_file, "r", encoding="utf-8") as f:
            history_data = json.load(f)
    except json.JSONDecodeError as e:
        logger.warning(f"Invalid JSON in {history_file}: {e}")
        return []
    except IOError as e:
        logger.warning(f"Failed to read {history_file}: {e}")
        return []

    # Extract run-level metadata
    run_dir_rel = str(run_dir.relative_to(results_root))
    target = extract_target(history_data, run_dir)
    load_scenario = extract_load_scenario(history_data, run_dir)
    condition = extract_condition(history_data, run_dir)
    run_index = extract_run_index(run_dir)
    run_id = extract_run_id(history_data, run_dir, target, load_scenario)

    # Load individual iteration files for merging
    iteration_files = load_iteration_files(run_dir)

    # Get iteration history
    history = get_iteration_history(history_data)
    if not history:
        logger.warning(f"No iteration history in {history_file}")
        return []

    # Track best score so far for is_best_so_far computation
    best_score_so_far = None
    previous_params = None

    for hist_iter in history:
        iteration_num = hist_iter.get("iteration", 0)

        # Merge with individual iteration file if available
        iter_data = merge_iteration_data(hist_iter, iteration_files.get(iteration_num))

        # Get metrics
        metrics = iter_data.get("metrics", {})

        # Select primary metric
        metric_result = select_primary_metric(metrics, target)

        if metric_result:
            primary_metric_name, raw_metric = metric_result
            z_success = 1
            score_y = raw_metric  # Higher is better assumption
        else:
            # Check if primary_metric field exists directly
            if "primary_metric" in iter_data and iter_data["primary_metric"] is not None:
                raw_metric = float(iter_data["primary_metric"])
                primary_metric_name = "primary_metric"
                z_success = 1
                score_y = raw_metric
            else:
                primary_metric_name = ""
                raw_metric = None
                z_success = 0
                score_y = None

        # Aggregated score
        if z_success and metrics:
            agg_score, reps = compute_aggregated_score(metrics, primary_metric_name)
        else:
            agg_score = None
            reps = 1

        # Is baseline (iteration 0)
        is_baseline = iteration_num == 0

        # Is best so far
        explicit_best = iter_data.get("best_so_far", None)
        if explicit_best is not None:
            is_best_so_far = bool(explicit_best)
        else:
            # Compute based on score
            if score_y is not None:
                if best_score_so_far is None or score_y > best_score_so_far:
                    is_best_so_far = True
                else:
                    is_best_so_far = False
            else:
                is_best_so_far = False

        # Update best score tracker
        if score_y is not None:
            if best_score_so_far is None or score_y > best_score_so_far:
                best_score_so_far = score_y

        # Parameters changed
        current_params = iter_data.get("parameters", {})
        params_changed = compute_parameters_changed(current_params, previous_params)
        previous_params = current_params

        # System load
        cpu, mem, load1 = extract_system_load(iter_data)

        # Extract execution/recovery data
        execution = iter_data.get("execution", {})
        exec_success = execution.get("success", None)
        exec_attempts = execution.get("attempts", None)
        recovery_attempts = execution.get("recovery_attempts", None)
        config_versions = execution.get("config_versions", None)
        errors = execution.get("errors", [])
        errors_count = len(errors) if isinstance(errors, list) else 0

        row = {
            "run_id": run_id,
            "run_dir": run_dir_rel,
            "target": target,
            "load_scenario": load_scenario,
            "condition": condition,
            "run_index": run_index,
            "iteration": iteration_num,
            "z_success": z_success,
            "primary_metric_name": primary_metric_name,
            "raw_metric_m": raw_metric if raw_metric is not None else "",
            "score_y": score_y if score_y is not None else "",
            "aggregated_score_y_tilde": agg_score if agg_score is not None else "",
            "benchmark_repetitions": reps,
            "is_baseline": is_baseline,
            "is_best_so_far": is_best_so_far,
            "parameters_changed": json.dumps(params_changed),
            # Execution/recovery fields
            "execution_success": exec_success if exec_success is not None else "",
            "execution_attempts": exec_attempts if exec_attempts is not None else "",
            "recovery_attempts": recovery_attempts if recovery_attempts is not None else "",
            "config_versions": config_versions if config_versions is not None else "",
            "errors_count": errors_count,
            # System load
            "system_load_cpu_percent": cpu,
            "system_load_memory_percent": mem,
            "system_load_load_1min": load1,
        }
        rows.append(row)

    return rows


def find_run_directories(results_root: Path) -> list[Path]:
    """Find all directories containing optimization_history.json."""
    run_dirs = []

    for history_file in results_root.rglob("optimization_history.json"):
        run_dirs.append(history_file.parent)

    return run_dirs


def extract_all_iterations(
    results_root: Path, output_path: Path
) -> None:
    """
    Extract iterations from all runs and write to CSV.

    Args:
        results_root: Root directory containing run results
        output_path: Path to output CSV file
    """
    logger.info(f"Scanning {results_root} for optimization runs...")

    run_dirs = find_run_directories(results_root)
    logger.info(f"Found {len(run_dirs)} run directories")

    all_rows = []

    for run_dir in run_dirs:
        try:
            rows = extract_iterations_from_run(run_dir, results_root)
            all_rows.extend(rows)
        except Exception as e:
            logger.error(f"Error processing {run_dir}: {e}")

    logger.info(f"Extracted {len(all_rows)} iteration rows")

    # Sort by target, load_scenario, condition, run_index, iteration
    def sort_key(row):
        run_idx = row["run_index"]
        try:
            run_idx_int = int(run_idx) if run_idx else 0
        except ValueError:
            run_idx_int = 0

        return (
            row["target"],
            row["load_scenario"],
            row["condition"],
            run_idx_int,
            row["iteration"],
        )

    all_rows.sort(key=sort_key)

    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write CSV
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)

    logger.info(f"Wrote {len(all_rows)} rows to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract iteration-level metrics from optimization runs"
    )
    parser.add_argument(
        "--results-root",
        type=str,
        default="results_final",
        help="Root directory containing run results",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evaluation/out/iterations.csv",
        help="Output CSV file path",
    )

    args = parser.parse_args()

    results_root = Path(args.results_root)
    output_path = Path(args.output)

    if not results_root.exists():
        logger.error(f"Results root does not exist: {results_root}")
        return 1

    extract_all_iterations(results_root, output_path)
    return 0


if __name__ == "__main__":
    exit(main())
