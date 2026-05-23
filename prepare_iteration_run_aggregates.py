#!/usr/bin/env python3
"""
Aggregate iteration-level data to run-level for FF3 analysis.

Creates one row per run_id with aggregated metrics from iteration_level.csv,
enabling proper statistical tests that treat runs as independent units.
"""

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


EXPECTED_RUN_COLUMNS = [
    "target", "scenario", "run_id", "run_number", "run_type", "condition", "with_pm",
    "success", "T_first", "T_tau", "best_iteration", "total_iterations", "convergence_reached",
    "Y_initial", "Y_first_success", "Y_final", "improvement_total", "delta_rel_base", "delta_rel_samp"
]

METRIC_PRIORITY = ["agg_metric", "primary_metric", "best_so_far_metric"]

SYSTEM_LOAD_COLUMNS = [
    "load_1min", "load_5min", "load_15min", "cpu_idle_percent",
    "cpu_used_percent", "memory_used_percent", "iowait_percent"
]

RECOVERY_COLUMNS = ["attempts", "recovery_attempts", "config_versions"]


def select_primary_metric(df: pd.DataFrame, override: Optional[str] = None) -> Optional[str]:
    """Select primary metric column from dataframe based on priority or override."""
    if override:
        if override in df.columns:
            return override
        warnings.warn(f"Specified primary metric '{override}' not found in data.")
        return None

    for col in METRIC_PRIORITY:
        if col in df.columns:
            return col
    return None


def compute_iteration_aggregates(group: pd.DataFrame, metric_col: Optional[str]) -> dict:
    """Compute all aggregations for a single run's iterations."""
    result = {}

    group_sorted = group.sort_values("iteration")

    # A. Basic counts
    result["iter_rows"] = len(group_sorted)
    result["iter_min"] = group_sorted["iteration"].min()
    result["iter_max"] = group_sorted["iteration"].max()
    result["iter_span"] = result["iter_max"] - result["iter_min"]

    # Iteration gap analysis
    recorded_iters = sorted(group_sorted["iteration"].unique())
    result["n_recorded_iterations"] = len(recorded_iters)
    result["expected_iteration_count_from_min_to_max"] = result["iter_max"] - result["iter_min"] + 1

    expected_iters = set(range(result["iter_min"], result["iter_max"] + 1))
    actual_iters = set(recorded_iters)
    missing_iters = sorted(expected_iters - actual_iters)

    result["n_missing_iteration_indices"] = len(missing_iters)
    result["missing_iteration_indices"] = str(missing_iters) if missing_iters else ""
    result["has_iteration_gaps"] = len(missing_iters) > 0

    if len(recorded_iters) > 1:
        gaps = [recorded_iters[i+1] - recorded_iters[i] for i in range(len(recorded_iters)-1)]
        result["largest_iteration_gap"] = max(gaps)
    else:
        result["largest_iteration_gap"] = 0

    iters_after_start = [i for i in recorded_iters if i > result["iter_min"]]
    result["first_valid_iteration_after_start"] = min(iters_after_start) if iters_after_start else np.nan
    result["n_skipped_or_failed_iterations_estimated"] = len(missing_iters)

    if metric_col and metric_col in group_sorted.columns:
        metric_series = group_sorted[metric_col]
        valid_mask = metric_series.notna()
        valid_metric = metric_series[valid_mask]
        valid_iters = group_sorted.loc[valid_mask, "iteration"]

        result["n_valid_metric"] = valid_mask.sum()
        result["n_missing_metric"] = (~valid_mask).sum()

        if len(valid_metric) > 0:
            # B. Primary metric stats
            result["iter_metric_first"] = valid_metric.iloc[0]
            result["iter_metric_last"] = valid_metric.iloc[-1]
            result["iter_metric_min"] = valid_metric.min()
            result["iter_metric_max"] = valid_metric.max()
            result["iter_metric_mean"] = valid_metric.mean()
            result["iter_metric_median"] = valid_metric.median()
            result["iter_metric_std"] = valid_metric.std() if len(valid_metric) > 1 else np.nan
            result["iter_metric_range"] = result["iter_metric_max"] - result["iter_metric_min"]

            # Higher is better -> max is best
            result["iter_metric_best"] = result["iter_metric_max"]
            best_idx = valid_metric.idxmax()
            result["iter_metric_best_iteration"] = group_sorted.loc[best_idx, "iteration"]
            result["iter_metric_final_equals_best"] = np.isclose(
                result["iter_metric_last"], result["iter_metric_best"], rtol=1e-9
            )

            # C. Improvement from first iteration
            first_val = result["iter_metric_first"]
            if pd.notna(first_val) and first_val != 0:
                result["iter_abs_improvement_first_to_best"] = result["iter_metric_best"] - first_val
                result["iter_rel_improvement_first_to_best"] = (result["iter_metric_best"] - first_val) / first_val
                result["iter_abs_improvement_first_to_last"] = result["iter_metric_last"] - first_val
                result["iter_rel_improvement_first_to_last"] = (result["iter_metric_last"] - first_val) / first_val
            else:
                result["iter_abs_improvement_first_to_best"] = np.nan
                result["iter_rel_improvement_first_to_best"] = np.nan
                result["iter_abs_improvement_first_to_last"] = np.nan
                result["iter_rel_improvement_first_to_last"] = np.nan

            # D. Step-wise changes
            if "delta_prev_abs" in group_sorted.columns and group_sorted["delta_prev_abs"].notna().any():
                delta_abs = group_sorted["delta_prev_abs"]
            else:
                delta_abs = metric_series.diff()

            if "delta_prev_rel" in group_sorted.columns and group_sorted["delta_prev_rel"].notna().any():
                delta_rel = group_sorted["delta_prev_rel"]
            else:
                shifted = metric_series.shift(1)
                delta_rel = (metric_series - shifted) / shifted.replace(0, np.nan)

            valid_delta_abs = delta_abs.dropna()
            valid_delta_rel = delta_rel.dropna()

            result["n_steps_with_delta"] = len(valid_delta_abs)
            result["n_positive_delta"] = (valid_delta_abs > 0).sum()
            result["n_negative_delta"] = (valid_delta_abs < 0).sum()
            result["n_zero_delta"] = (valid_delta_abs == 0).sum()

            if len(valid_delta_abs) > 0:
                result["share_positive_delta"] = result["n_positive_delta"] / len(valid_delta_abs)
                result["share_negative_delta"] = result["n_negative_delta"] / len(valid_delta_abs)
                result["delta_abs_sum"] = valid_delta_abs.sum()
                result["delta_abs_mean"] = valid_delta_abs.mean()
                result["delta_abs_median"] = valid_delta_abs.median()
                result["delta_abs_min"] = valid_delta_abs.min()
                result["delta_abs_max"] = valid_delta_abs.max()
            else:
                result["share_positive_delta"] = np.nan
                result["share_negative_delta"] = np.nan
                result["delta_abs_sum"] = np.nan
                result["delta_abs_mean"] = np.nan
                result["delta_abs_median"] = np.nan
                result["delta_abs_min"] = np.nan
                result["delta_abs_max"] = np.nan

            if len(valid_delta_rel) > 0:
                result["delta_rel_sum"] = valid_delta_rel.sum()
                result["delta_rel_mean"] = valid_delta_rel.mean()
                result["delta_rel_median"] = valid_delta_rel.median()
                result["delta_rel_min"] = valid_delta_rel.min()
                result["delta_rel_max"] = valid_delta_rel.max()
            else:
                result["delta_rel_sum"] = np.nan
                result["delta_rel_mean"] = np.nan
                result["delta_rel_median"] = np.nan
                result["delta_rel_min"] = np.nan
                result["delta_rel_max"] = np.nan

            # E. Stability metrics
            result["monotonic_non_decreasing"] = (valid_delta_abs >= 0).all() if len(valid_delta_abs) > 0 else True
            result["n_regressions"] = result["n_negative_delta"]

            negative_deltas = valid_delta_abs[valid_delta_abs < 0]
            if len(negative_deltas) > 0:
                result["max_regression_abs"] = abs(negative_deltas.min())
            else:
                result["max_regression_abs"] = 0.0

            negative_delta_rel = valid_delta_rel[valid_delta_rel < 0]
            if len(negative_delta_rel) > 0:
                result["max_regression_rel"] = abs(negative_delta_rel.min())
            else:
                result["max_regression_rel"] = 0.0

            # New best events
            running_best = valid_metric.cummax()
            is_new_best = (valid_metric == running_best) & (valid_metric.diff().fillna(1) > 0)
            is_new_best.iloc[0] = True  # First valid is always "new best"

            new_best_iters = valid_iters[is_new_best]
            result["n_new_best_events"] = len(new_best_iters)
            result["share_new_best_events"] = len(new_best_iters) / len(valid_metric) if len(valid_metric) > 0 else np.nan

            if len(new_best_iters) > 1:
                result["first_new_best_after_start"] = new_best_iters.iloc[1]
            else:
                result["first_new_best_after_start"] = np.nan

            result["last_new_best_iteration"] = new_best_iters.iloc[-1] if len(new_best_iters) > 0 else np.nan
            result["stagnation_steps_after_best"] = result["iter_max"] - result["iter_metric_best_iteration"]

            # F. Convergence proximity
            threshold_95 = 0.95 * result["iter_metric_best"]
            reaches_95 = valid_metric >= threshold_95
            result["reaches_95_percent_of_best"] = reaches_95.any()

            if reaches_95.any():
                first_95_idx = reaches_95.idxmax()
                result["first_iter_reaching_95_percent"] = group_sorted.loc[first_95_idx, "iteration"]
                result["steps_to_95_percent_of_best"] = result["first_iter_reaching_95_percent"] - result["iter_min"]
            else:
                result["first_iter_reaching_95_percent"] = np.nan
                result["steps_to_95_percent_of_best"] = np.nan
        else:
            _set_metric_nans(result)
    else:
        result["n_valid_metric"] = 0
        result["n_missing_metric"] = len(group_sorted)
        _set_metric_nans(result)

    # G. Recovery/debugging metrics
    for col in RECOVERY_COLUMNS:
        if col in group_sorted.columns:
            col_data = group_sorted[col].dropna()
            result[f"sum_{col}"] = col_data.sum() if len(col_data) > 0 else np.nan
            result[f"mean_{col}"] = col_data.mean() if len(col_data) > 0 else np.nan
            result[f"max_{col}"] = col_data.max() if len(col_data) > 0 else np.nan
        else:
            result[f"sum_{col}"] = np.nan
            result[f"mean_{col}"] = np.nan
            result[f"max_{col}"] = np.nan

    # H. System load metrics
    for col in SYSTEM_LOAD_COLUMNS:
        if col in group_sorted.columns:
            col_data = group_sorted[col].dropna()
            result[f"mean_{col}"] = col_data.mean() if len(col_data) > 0 else np.nan
            result[f"max_{col}"] = col_data.max() if len(col_data) > 0 else np.nan
        else:
            result[f"mean_{col}"] = np.nan
            result[f"max_{col}"] = np.nan

    return result


def _set_metric_nans(result: dict) -> None:
    """Set all metric-dependent fields to NaN."""
    metric_fields = [
        "iter_metric_first", "iter_metric_last", "iter_metric_min", "iter_metric_max",
        "iter_metric_mean", "iter_metric_median", "iter_metric_std", "iter_metric_range",
        "iter_metric_best", "iter_metric_best_iteration", "iter_metric_final_equals_best",
        "iter_abs_improvement_first_to_best", "iter_rel_improvement_first_to_best",
        "iter_abs_improvement_first_to_last", "iter_rel_improvement_first_to_last",
        "n_steps_with_delta", "n_positive_delta", "n_negative_delta", "n_zero_delta",
        "share_positive_delta", "share_negative_delta",
        "delta_abs_sum", "delta_abs_mean", "delta_abs_median", "delta_abs_min", "delta_abs_max",
        "delta_rel_sum", "delta_rel_mean", "delta_rel_median", "delta_rel_min", "delta_rel_max",
        "monotonic_non_decreasing", "n_regressions", "max_regression_abs", "max_regression_rel",
        "n_new_best_events", "share_new_best_events", "first_new_best_after_start",
        "last_new_best_iteration", "stagnation_steps_after_best",
        "reaches_95_percent_of_best", "first_iter_reaching_95_percent", "steps_to_95_percent_of_best"
    ]
    for field in metric_fields:
        result[field] = np.nan


def create_group_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Create grouped summary by target, scenario, condition."""
    group_cols = ["target", "scenario", "condition", "with_pm"]

    agg_dict = {
        "run_id": "count",
    }

    numeric_cols = [
        ("iter_rel_improvement_first_to_best", ["median", "mean", "std"]),
        ("steps_to_95_percent_of_best", ["median", "mean"]),
        ("share_positive_delta", ["median", "mean"]),
        ("n_regressions", ["median", "mean"]),
        ("sum_recovery_attempts", ["median", "mean"]),
        ("max_config_versions", ["median", "mean"]),
    ]

    for col, funcs in numeric_cols:
        if col in df.columns:
            for func in funcs:
                agg_dict[col] = funcs
                break

    summary = df.groupby(group_cols, as_index=False).agg(
        n_runs=("run_id", "count"),
        median_iter_rel_improvement_first_to_best=("iter_rel_improvement_first_to_best", "median"),
        mean_iter_rel_improvement_first_to_best=("iter_rel_improvement_first_to_best", "mean"),
        std_iter_rel_improvement_first_to_best=("iter_rel_improvement_first_to_best", "std"),
        median_steps_to_95_percent_of_best=("steps_to_95_percent_of_best", "median"),
        mean_steps_to_95_percent_of_best=("steps_to_95_percent_of_best", "mean"),
        median_share_positive_delta=("share_positive_delta", "median"),
        mean_share_positive_delta=("share_positive_delta", "mean"),
        median_n_regressions=("n_regressions", "median"),
        mean_n_regressions=("n_regressions", "mean"),
        median_sum_recovery_attempts=("sum_recovery_attempts", "median"),
        mean_sum_recovery_attempts=("sum_recovery_attempts", "mean"),
        median_max_config_versions=("max_config_versions", "median"),
        mean_max_config_versions=("max_config_versions", "mean"),
    )

    return summary.sort_values(group_cols).reset_index(drop=True)


def create_readme(metric_col: str, out_dir: Path) -> None:
    """Create README documentation for the output files."""
    readme_content = f"""# Iteration Run Aggregates

This directory contains aggregated iteration data at the run level, prepared for FF3 statistical analysis.

## Files

- `iteration_run_aggregates.csv`: One row per run_id with aggregated iteration metrics
- `iteration_group_summary.csv`: Grouped summary by target, scenario, and condition
- `iteration_run_aggregates_quality_report.json`: Quality checks and warnings

## Primary Metric

The primary iteration metric used for aggregation: **{metric_col}**

Selection priority: agg_metric > primary_metric > best_so_far_metric

## Column Descriptions (iteration_run_aggregates.csv)

### Metadata (from run_level.csv)
- `target`: Target system (e.g., nginx, postgresql, libvpx)
- `scenario`: Load scenario (e.g., S1_idle, S2_moderate, S3_high)
- `run_id`: Unique run identifier
- `run_number`: Run number within the experiment
- `run_type`: Type of run (full, modified)
- `condition`: Experimental condition (llm_no_pm, llm_with_pm)
- `with_pm`: Boolean indicating performance model usage
- `success`: Whether the run was successful
- `T_first`: Time to first success
- `T_tau`: Time parameter tau
- `best_iteration`: Best iteration number
- `total_iterations`: Total number of iterations
- `convergence_reached`: Whether convergence was reached
- `Y_initial`, `Y_first_success`, `Y_final`: Performance values
- `improvement_total`: Total improvement achieved
- `delta_rel_base`, `delta_rel_samp`: Relative deltas vs. baseline/sample

### A. Basic Counts
- `iter_rows`: Number of iteration rows per run
- `iter_min`: Smallest iteration number
- `iter_max`: Largest iteration number
- `iter_span`: iter_max - iter_min
- `n_valid_metric`: Number of non-missing primary metric values
- `n_missing_metric`: Number of missing primary metric values

### A2. Iteration Gap Analysis
Iteration numbers may have gaps when intermediate iterations failed or produced invalid configurations.

- `n_recorded_iterations`: Number of actually recorded iteration rows
- `expected_iteration_count_from_min_to_max`: Expected count if no gaps (iter_max - iter_min + 1)
- `n_missing_iteration_indices`: Number of missing iteration indices
- `missing_iteration_indices`: List of missing iteration numbers (as string)
- `has_iteration_gaps`: True if any iteration indices are missing
- `largest_iteration_gap`: Largest gap between consecutive recorded iterations
- `first_valid_iteration_after_start`: First recorded iteration after iter_min
- `n_skipped_or_failed_iterations_estimated`: Estimated skipped/failed iterations (= n_missing_iteration_indices)

**Note**: Missing iterations represent optimization attempts that did not produce valid benchmark results. They should be considered as consumed optimization budget without successful evaluation.

### B. Primary Metric Statistics
- `iter_metric_first`: First valid metric value (by iteration order)
- `iter_metric_last`: Last valid metric value (by iteration order)
- `iter_metric_min`: Minimum value
- `iter_metric_max`: Maximum value
- `iter_metric_mean`: Mean value
- `iter_metric_median`: Median value
- `iter_metric_std`: Standard deviation
- `iter_metric_range`: iter_metric_max - iter_metric_min
- `iter_metric_best`: Best observed value (= max, since higher is better)
- `iter_metric_best_iteration`: Iteration where best was first achieved
- `iter_metric_final_equals_best`: True if last value equals best value

### C. Improvement from First Iteration
- `iter_abs_improvement_first_to_best`: iter_metric_best - iter_metric_first
- `iter_rel_improvement_first_to_best`: (iter_metric_best - iter_metric_first) / iter_metric_first
- `iter_abs_improvement_first_to_last`: iter_metric_last - iter_metric_first
- `iter_rel_improvement_first_to_last`: (iter_metric_last - iter_metric_first) / iter_metric_first

### D. Step-wise Changes
- `n_steps_with_delta`: Number of valid step changes
- `n_positive_delta`: Number of positive steps
- `n_negative_delta`: Number of negative steps
- `n_zero_delta`: Number of zero-change steps
- `share_positive_delta`: n_positive_delta / n_steps_with_delta
- `share_negative_delta`: n_negative_delta / n_steps_with_delta
- `delta_abs_sum`, `delta_abs_mean`, `delta_abs_median`: Absolute delta stats
- `delta_abs_min`, `delta_abs_max`: Absolute delta extremes
- `delta_rel_sum`, `delta_rel_mean`, `delta_rel_median`: Relative delta stats
- `delta_rel_min`, `delta_rel_max`: Relative delta extremes

### E. Stability and Trajectory
- `monotonic_non_decreasing`: True if metric never decreased
- `n_regressions`: Number of negative steps
- `max_regression_abs`: Largest absolute regression
- `max_regression_rel`: Largest relative regression
- `n_new_best_events`: Number of iterations achieving new best
- `share_new_best_events`: n_new_best_events / n_valid_metric
- `first_new_best_after_start`: First iteration after start achieving new best
- `last_new_best_iteration`: Last iteration achieving new best
- `stagnation_steps_after_best`: iter_max - iter_metric_best_iteration

### F. Convergence Proximity
- `reaches_95_percent_of_best`: True if any iteration reached 95% of best
- `first_iter_reaching_95_percent`: First iteration reaching 95% of best
- `steps_to_95_percent_of_best`: first_iter_reaching_95_percent - iter_min

### G. Recovery/Debugging Metrics
- `sum_attempts`, `mean_attempts`, `max_attempts`: Attempt aggregations
- `sum_recovery_attempts`, `mean_recovery_attempts`, `max_recovery_attempts`: Recovery stats
- `sum_config_versions`, `mean_config_versions`, `max_config_versions`: Config version stats

### H. System Load Metrics (if available)
- `mean_load_1min`, `max_load_1min`: 1-minute load average
- `mean_load_5min`, `max_load_5min`: 5-minute load average
- `mean_load_15min`, `max_load_15min`: 15-minute load average
- `mean_cpu_used_percent`, `max_cpu_used_percent`: CPU usage
- `mean_memory_used_percent`, `max_memory_used_percent`: Memory usage
- `mean_iowait_percent`, `max_iowait_percent`: I/O wait percentage

## Key Columns for FF3 Statistical Tests

For PM vs. NoPM comparisons, focus on:
- `iter_rel_improvement_first_to_best`: Relative improvement achieved
- `iter_rel_improvement_first_to_last`: Final relative improvement
- `steps_to_95_percent_of_best`: Speed to near-optimal
- `iter_metric_best_iteration`: When best was achieved
- `share_positive_delta`: Optimization efficiency
- `n_regressions`: Optimization stability
- `sum_recovery_attempts`: Recovery effort
- `max_config_versions`: Configuration exploration
- `monotonic_non_decreasing`: Perfect optimization trajectory

## Usage

Each row represents one independent run. Use `run_id` as the unit of analysis.
Group by `condition` or `with_pm` for PM vs. NoPM comparisons.
"""

    readme_path = out_dir / "iteration_run_aggregates_README.md"
    readme_path.write_text(readme_content)


RUN_KEY_COLS = ["target", "scenario", "run_id"]


def make_run_key(row) -> str:
    """Create unique run key from target, scenario, run_id."""
    return f"{row['target']}_{row['scenario']}_{row['run_id']}"


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate iteration-level data to run-level for FF3 analysis."
    )
    parser.add_argument(
        "--run-level", required=True, type=Path,
        help="Path to run_level.csv"
    )
    parser.add_argument(
        "--iteration-level", required=True, type=Path,
        help="Path to iteration_level.csv"
    )
    parser.add_argument(
        "--out-dir", required=True, type=Path,
        help="Output directory for generated files"
    )
    parser.add_argument(
        "--primary-metric", type=str, default=None,
        help="Override primary metric selection (default: auto-select)"
    )
    parser.add_argument(
        "--strict", action="store_true",
        help="Abort on missing core columns"
    )

    args = parser.parse_args()

    # Setup
    args.out_dir.mkdir(parents=True, exist_ok=True)
    quality_report = {
        "warnings": [],
        "missing_expected_columns": []
    }

    # Load data
    print(f"Loading run_level.csv from {args.run_level}...")
    run_df = pd.read_csv(args.run_level)
    print(f"  -> {len(run_df)} runs loaded")

    print(f"Loading iteration_level.csv from {args.iteration_level}...")
    iter_df = pd.read_csv(args.iteration_level)
    print(f"  -> {len(iter_df)} iteration rows loaded")

    # Create unique run key (target + scenario + run_id)
    run_df["_run_key"] = run_df.apply(make_run_key, axis=1)
    iter_df["_run_key"] = iter_df.apply(make_run_key, axis=1)

    # Quality checks using unique run keys
    run_keys_run = set(run_df["_run_key"].unique())
    run_keys_iter = set(iter_df["_run_key"].unique())

    quality_report["number_of_runs_in_run_level"] = len(run_keys_run)
    quality_report["number_of_runs_in_iteration_level"] = len(run_keys_iter)
    quality_report["run_ids_missing_in_iteration_level"] = sorted(run_keys_run - run_keys_iter)
    quality_report["run_ids_missing_in_run_level"] = sorted(run_keys_iter - run_keys_run)

    if quality_report["run_ids_missing_in_iteration_level"]:
        msg = f"Warning: {len(quality_report['run_ids_missing_in_iteration_level'])} runs missing in iteration_level"
        quality_report["warnings"].append(msg)
        print(f"  {msg}")

    if quality_report["run_ids_missing_in_run_level"]:
        msg = f"Warning: {len(quality_report['run_ids_missing_in_run_level'])} runs in iteration_level but not in run_level"
        quality_report["warnings"].append(msg)
        print(f"  {msg}")

    # Select primary metric
    metric_col = select_primary_metric(iter_df, args.primary_metric)
    quality_report["columns_used_for_primary_metric"] = metric_col

    if metric_col is None:
        msg = "No primary metric column found in iteration_level.csv"
        quality_report["warnings"].append(msg)
        if args.strict:
            print(f"ERROR: {msg}")
            sys.exit(1)
        print(f"  Warning: {msg}")
    else:
        print(f"  Primary metric: {metric_col}")

    # Check expected columns in run_level
    for col in EXPECTED_RUN_COLUMNS:
        if col not in run_df.columns:
            quality_report["missing_expected_columns"].append(col)

    if quality_report["missing_expected_columns"] and args.strict:
        print(f"ERROR: Missing columns in run_level.csv: {quality_report['missing_expected_columns']}")
        sys.exit(1)

    # Aggregate iterations by unique run key (target + scenario + run_id)
    print("Aggregating iterations by run key...")
    agg_results = []

    for run_key, group in iter_df.groupby("_run_key"):
        agg = compute_iteration_aggregates(group, metric_col)
        agg["_run_key"] = run_key
        agg_results.append(agg)

    agg_df = pd.DataFrame(agg_results)

    # Merge with run_level metadata
    print("Merging with run_level metadata...")

    run_cols_to_keep = ["_run_key"]
    for col in EXPECTED_RUN_COLUMNS:
        if col in run_df.columns:
            run_cols_to_keep.append(col)

    run_meta = run_df[run_cols_to_keep].copy()

    # Add missing expected columns as NaN
    for col in EXPECTED_RUN_COLUMNS:
        if col not in run_meta.columns:
            run_meta[col] = np.nan

    # Merge using unique run key
    output_df = run_meta.merge(agg_df, on="_run_key", how="left")

    # Remove internal key column
    output_df = output_df.drop(columns=["_run_key"])

    # For runs without iteration data, fill aggregation columns with NaN
    # (this happens automatically due to left merge)

    # Sort by standard order
    sort_cols = ["target", "scenario", "condition", "with_pm", "run_number", "run_id"]
    available_sort_cols = [c for c in sort_cols if c in output_df.columns]
    output_df = output_df.sort_values(available_sort_cols).reset_index(drop=True)

    # Reorder columns: metadata first, then aggregations
    metadata_cols = [c for c in EXPECTED_RUN_COLUMNS if c in output_df.columns]
    agg_cols = [c for c in output_df.columns if c not in metadata_cols]
    ordered_cols = metadata_cols + agg_cols
    output_df = output_df[ordered_cols]

    # Final validation: check for duplicates using full key columns
    quality_report["number_of_rows_in_output"] = len(output_df)

    key_cols_available = [c for c in RUN_KEY_COLS if c in output_df.columns]
    if key_cols_available:
        duplicated_mask = output_df.duplicated(subset=key_cols_available, keep=False)
        if duplicated_mask.any():
            duplicate_rows = output_df[duplicated_mask][key_cols_available].drop_duplicates().to_dict("records")
            quality_report["duplicate_output_run_ids"] = duplicate_rows
            msg = f"ERROR: Duplicate runs in output: {len(duplicate_rows)} unique duplicated keys"
            quality_report["warnings"].append(msg)
            print(msg)
            sys.exit(1)
        else:
            quality_report["duplicate_output_run_ids"] = []
    else:
        quality_report["duplicate_output_run_ids"] = []

    if len(output_df) != len(run_keys_run):
        msg = f"Warning: Output has {len(output_df)} rows, expected {len(run_keys_run)} from run_level"
        quality_report["warnings"].append(msg)
        print(f"  {msg}")

    # Save main output
    out_path = args.out_dir / "iteration_run_aggregates.csv"
    output_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")

    # Create group summary
    print("Creating group summary...")
    summary_df = create_group_summary(output_df)
    summary_path = args.out_dir / "iteration_group_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved: {summary_path}")

    # Save quality report
    report_path = args.out_dir / "iteration_run_aggregates_quality_report.json"
    with open(report_path, "w") as f:
        json.dump(quality_report, f, indent=2)
    print(f"Saved: {report_path}")

    # Create README
    create_readme(metric_col or "N/A", args.out_dir)
    readme_path = args.out_dir / "iteration_run_aggregates_README.md"
    print(f"Saved: {readme_path}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Runs in run_level.csv:        {quality_report['number_of_runs_in_run_level']}")
    print(f"Runs in iteration_level.csv:  {quality_report['number_of_runs_in_iteration_level']}")
    print(f"Rows in output CSV:           {quality_report['number_of_rows_in_output']}")
    print(f"Primary metric used:          {metric_col or 'N/A'}")
    print(f"Warnings:                     {len(quality_report['warnings'])}")

    if quality_report["warnings"]:
        print("\nWarnings:")
        for w in quality_report["warnings"]:
            print(f"  - {w}")

    print("\nOutput files:")
    print(f"  - {out_path}")
    print(f"  - {summary_path}")
    print(f"  - {report_path}")
    print(f"  - {readme_path}")


if __name__ == "__main__":
    main()
