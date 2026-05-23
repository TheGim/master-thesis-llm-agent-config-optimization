#!/usr/bin/env python3
"""
Generate iteration-level data for convergence curve plotting.

Creates one row per run per iteration, suitable for visualizing
optimization trajectories and convergence behavior.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


METRIC_PRIORITY = ["primary_metric", "agg_metric", "best_primary_metric", "best_so_far_metric"]

REQUIRED_OUTPUT_COLUMNS = [
    "target", "scenario", "condition", "with_pm", "run_id", "run_number",
    "actual_iteration", "valid_evaluation_index", "primary_metric",
    "best_so_far_metric", "is_best_so_far",
    "delta_prev_abs", "delta_prev_rel", "improvement_percent",
    "total_iterations", "best_iteration", "convergence_reached",
    "has_iteration_gaps", "n_missing_before_this"
]

OPTIONAL_OUTPUT_COLUMNS = [
    "attempts", "recovery_attempts", "config_versions",
    "load_1min", "load_5min", "load_15min",
    "cpu_used_percent", "memory_used_percent", "iowait_percent"
]

RUN_KEY_COLS = ["target", "scenario", "run_id"]


def make_run_key(row) -> str:
    """Create unique run key from target, scenario, run_id."""
    return f"{row['target']}_{row['scenario']}_{row['run_id']}"


def select_primary_metric(df: pd.DataFrame) -> Optional[str]:
    """Select primary metric column from dataframe based on priority."""
    for col in METRIC_PRIORITY:
        if col in df.columns and df[col].notna().any():
            return col
    return None


def compute_best_so_far(group: pd.DataFrame, metric_col: str) -> pd.Series:
    """Compute running maximum (best so far) for a metric column."""
    return group[metric_col].cummax()


def compute_deltas(group: pd.DataFrame, metric_col: str) -> pd.DataFrame:
    """Compute delta_prev_abs and delta_prev_rel for a group."""
    group = group.copy()
    group["_delta_abs"] = group[metric_col].diff()
    shifted = group[metric_col].shift(1)
    group["_delta_rel"] = group["_delta_abs"] / shifted.replace(0, np.nan)
    return group[["_delta_abs", "_delta_rel"]]


def main():
    parser = argparse.ArgumentParser(
        description="Generate iteration-level data for convergence curve plotting."
    )
    parser.add_argument(
        "--run-level", required=True, type=Path,
        help="Path to run_level.csv"
    )
    parser.add_argument(
        "--iteration-level", type=Path, default=None,
        help="Path to existing iteration_level.csv (if available)"
    )
    parser.add_argument(
        "--out-dir", required=True, type=Path,
        help="Output directory for generated files"
    )

    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    quality_report = {
        "warnings": [],
        "missing_run_ids": [],
        "duplicate_run_iteration_pairs": []
    }

    # Load run_level.csv
    print(f"Loading run_level.csv from {args.run_level}...")
    run_df = pd.read_csv(args.run_level)
    run_df["_run_key"] = run_df.apply(make_run_key, axis=1)
    print(f"  -> {len(run_df)} runs loaded")

    quality_report["number_of_runs_in_run_level"] = len(run_df)

    # Load iteration_level.csv
    iter_path = args.iteration_level
    if iter_path is None:
        default_path = args.run_level.parent / "iteration_level.csv"
        if default_path.exists():
            iter_path = default_path

    if iter_path is None or not iter_path.exists():
        print("ERROR: No iteration_level.csv found")
        sys.exit(1)

    print(f"Loading iteration_level.csv from {iter_path}...")
    iter_df = pd.read_csv(iter_path)
    iter_df["_run_key"] = iter_df.apply(make_run_key, axis=1)
    print(f"  -> {len(iter_df)} iteration rows loaded")

    # Select primary metric
    metric_col = select_primary_metric(iter_df)
    if metric_col is None:
        print("ERROR: No valid metric column found in iteration_level.csv")
        sys.exit(1)

    print(f"  Primary metric column: {metric_col}")
    quality_report["used_metric_column"] = metric_col

    # Check for missing runs
    run_keys_run = set(run_df["_run_key"].unique())
    run_keys_iter = set(iter_df["_run_key"].unique())
    missing_runs = run_keys_run - run_keys_iter
    quality_report["missing_run_ids"] = sorted(missing_runs)
    quality_report["number_of_runs_with_iteration_history"] = len(run_keys_iter)

    if missing_runs:
        msg = f"Warning: {len(missing_runs)} runs missing in iteration_level.csv"
        quality_report["warnings"].append(msg)
        print(f"  {msg}")

    # Build output dataframe
    print("Building iteration curve data...")

    output_rows = []
    iter_df_sorted = iter_df.sort_values(["_run_key", "iteration"]).reset_index(drop=True)

    # Track runs with gaps for quality report
    runs_with_gaps = []

    for run_key, group in iter_df_sorted.groupby("_run_key"):
        group = group.sort_values("iteration").reset_index(drop=True)

        # Get run metadata
        run_meta = run_df[run_df["_run_key"] == run_key].iloc[0] if run_key in run_keys_run else None

        # Analyze iteration gaps for this run
        recorded_iters = sorted(group["iteration"].unique())
        iter_min = min(recorded_iters)
        iter_max = max(recorded_iters)
        expected_iters = set(range(iter_min, iter_max + 1))
        actual_iters = set(recorded_iters)
        missing_iters = sorted(expected_iters - actual_iters)
        has_gaps = len(missing_iters) > 0

        if has_gaps:
            runs_with_gaps.append({
                "run_key": run_key,
                "n_missing": len(missing_iters),
                "missing": missing_iters
            })

        for eval_idx, (_, row) in enumerate(group.iterrows()):
            actual_iter = row["iteration"]

            # Count how many iterations are missing before this one
            n_missing_before = sum(1 for m in missing_iters if m < actual_iter)

            out_row = {
                "target": row["target"],
                "scenario": row["scenario"],
                "condition": row["condition"],
                "with_pm": row["with_pm"],
                "run_id": row["run_id"],
                "run_number": row["run_number"],
                "actual_iteration": actual_iter,
                "valid_evaluation_index": eval_idx,
                "has_iteration_gaps": has_gaps,
                "n_missing_before_this": n_missing_before,
            }

            # Primary metric
            out_row["primary_metric"] = row.get(metric_col, np.nan)

            # Best so far metric
            if "best_so_far_metric" in row.index:
                out_row["best_so_far_metric"] = row["best_so_far_metric"]
            else:
                out_row["best_so_far_metric"] = np.nan

            # Is best so far
            if "best_so_far" in row.index:
                out_row["is_best_so_far"] = row["best_so_far"]
            else:
                out_row["is_best_so_far"] = np.nan

            # Delta values
            out_row["delta_prev_abs"] = row.get("delta_prev_abs", np.nan)
            out_row["delta_prev_rel"] = row.get("delta_prev_rel", np.nan)

            # Improvement percent
            out_row["improvement_percent"] = row.get("improvement_percent", np.nan)

            # Run-level metadata
            if run_meta is not None:
                out_row["total_iterations"] = run_meta.get("total_iterations", np.nan)
                out_row["best_iteration"] = run_meta.get("best_iteration", np.nan)
                out_row["convergence_reached"] = run_meta.get("convergence_reached", np.nan)
            else:
                out_row["total_iterations"] = np.nan
                out_row["best_iteration"] = np.nan
                out_row["convergence_reached"] = np.nan

            # Optional columns
            for col in ["attempts", "recovery_attempts", "config_versions"]:
                out_row[col] = row.get(col, np.nan)

            # System load columns (not present in current data)
            for col in ["load_1min", "load_5min", "load_15min",
                        "cpu_used_percent", "memory_used_percent", "iowait_percent"]:
                out_row[col] = row.get(col, np.nan)

            output_rows.append(out_row)

    output_df = pd.DataFrame(output_rows)

    # Recompute best_so_far_metric to ensure correctness (running max)
    print("Recomputing best_so_far_metric as running maximum...")
    output_df = output_df.sort_values(["target", "scenario", "condition", "run_number", "actual_iteration"])
    output_df["_run_key"] = output_df.apply(make_run_key, axis=1)

    for run_key in output_df["_run_key"].unique():
        mask = output_df["_run_key"] == run_key
        run_data = output_df.loc[mask, "primary_metric"]
        output_df.loc[mask, "best_so_far_metric"] = run_data.cummax()

    # Recompute is_best_so_far
    output_df["is_best_so_far"] = (
        output_df["primary_metric"] == output_df["best_so_far_metric"]
    ) & (
        output_df.groupby("_run_key")["primary_metric"].diff().fillna(1) >= 0
    )

    # For first iteration of each run, mark as best_so_far if it's the max so far (which it always is)
    first_iter_mask = output_df.groupby("_run_key").cumcount() == 0
    output_df.loc[first_iter_mask, "is_best_so_far"] = True

    # Recalculate delta values to ensure consistency
    print("Recalculating delta values...")
    output_df["delta_prev_abs"] = output_df.groupby("_run_key")["primary_metric"].diff()
    shifted = output_df.groupby("_run_key")["primary_metric"].shift(1)
    output_df["delta_prev_rel"] = output_df["delta_prev_abs"] / shifted.replace(0, np.nan)

    # Drop internal key column
    output_df = output_df.drop(columns=["_run_key"])

    # Sort by standard order
    sort_cols = ["target", "scenario", "condition", "with_pm", "run_number", "actual_iteration"]
    output_df = output_df.sort_values(sort_cols).reset_index(drop=True)

    # Reorder columns
    all_cols = REQUIRED_OUTPUT_COLUMNS + [c for c in OPTIONAL_OUTPUT_COLUMNS if c in output_df.columns]
    output_df = output_df[[c for c in all_cols if c in output_df.columns]]

    # Quality checks
    quality_report["number_of_rows_in_iteration_curve_level"] = len(output_df)
    quality_report["min_iteration"] = int(output_df["actual_iteration"].min())
    quality_report["max_iteration"] = int(output_df["actual_iteration"].max())
    quality_report["runs_with_iteration_gaps"] = len(runs_with_gaps)
    quality_report["total_missing_iterations"] = sum(r["n_missing"] for r in runs_with_gaps)

    # Check for duplicates
    dup_check_cols = ["target", "scenario", "run_id", "actual_iteration"]
    duplicates = output_df[output_df.duplicated(subset=dup_check_cols, keep=False)]
    if len(duplicates) > 0:
        dup_pairs = duplicates[dup_check_cols].drop_duplicates().to_dict("records")
        quality_report["duplicate_run_iteration_pairs"] = dup_pairs
        msg = f"Warning: {len(dup_pairs)} duplicate run-iteration pairs found"
        quality_report["warnings"].append(msg)
        print(f"  {msg}")

    # Save main output
    out_path = args.out_dir / "iteration_curve_level.csv"
    output_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")

    # Create group summary for convergence curves
    # Use actual_iteration for budget-based curves
    print("Creating group summary for convergence curves...")

    group_cols = ["target", "scenario", "condition", "with_pm", "actual_iteration"]

    summary_df = output_df.groupby(group_cols, as_index=False).agg(
        n_runs=("run_id", "nunique"),
        median_primary_metric=("primary_metric", "median"),
        q25_primary_metric=("primary_metric", lambda x: x.quantile(0.25)),
        q75_primary_metric=("primary_metric", lambda x: x.quantile(0.75)),
        mean_primary_metric=("primary_metric", "mean"),
        std_primary_metric=("primary_metric", "std"),
        median_best_so_far_metric=("best_so_far_metric", "median"),
        q25_best_so_far_metric=("best_so_far_metric", lambda x: x.quantile(0.25)),
        q75_best_so_far_metric=("best_so_far_metric", lambda x: x.quantile(0.75)),
        mean_best_so_far_metric=("best_so_far_metric", "mean"),
        std_best_so_far_metric=("best_so_far_metric", "std"),
        median_delta_prev_rel=("delta_prev_rel", "median"),
        share_positive_delta=("delta_prev_abs", lambda x: (x > 0).sum() / x.notna().sum() if x.notna().sum() > 0 else np.nan),
    )

    summary_df = summary_df.sort_values(group_cols).reset_index(drop=True)

    summary_path = args.out_dir / "iteration_curve_group_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved: {summary_path}")

    # Save quality report
    report_path = args.out_dir / "iteration_curve_quality_report.json"
    with open(report_path, "w") as f:
        json.dump(quality_report, f, indent=2)
    print(f"Saved: {report_path}")

    # Create README
    create_readme(metric_col, args.out_dir)
    readme_path = args.out_dir / "iteration_curve_README.md"
    print(f"Saved: {readme_path}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Runs in run_level.csv:            {quality_report['number_of_runs_in_run_level']}")
    print(f"Runs with iteration history:      {quality_report['number_of_runs_with_iteration_history']}")
    print(f"Rows in iteration_curve_level:    {quality_report['number_of_rows_in_iteration_curve_level']}")
    print(f"Iteration range:                  {quality_report['min_iteration']} - {quality_report['max_iteration']}")
    print(f"Runs with iteration gaps:         {quality_report['runs_with_iteration_gaps']}")
    print(f"Total missing iterations:         {quality_report['total_missing_iterations']}")
    print(f"Primary metric used:              {metric_col}")
    print(f"Warnings:                         {len(quality_report['warnings'])}")

    if quality_report["warnings"]:
        print("\nWarnings:")
        for w in quality_report["warnings"]:
            print(f"  - {w}")

    print("\nOutput files:")
    print(f"  - {out_path}")
    print(f"  - {summary_path}")
    print(f"  - {report_path}")
    print(f"  - {readme_path}")


def create_readme(metric_col: str, out_dir: Path) -> None:
    """Create README documentation for the output files."""
    readme_content = f"""# Iteration Curve Level Data

This directory contains iteration-level data for plotting convergence curves.

## Files

- `iteration_curve_level.csv`: One row per run per iteration
- `iteration_curve_group_summary.csv`: Aggregated by target, scenario, condition, iteration
- `iteration_curve_quality_report.json`: Quality checks and warnings

## Primary Metric

The primary iteration metric: **{metric_col}**

Higher values are better. `best_so_far_metric` is the running maximum.

## Important: Iteration Gaps

Some runs have gaps in their iteration numbers. For example, a run might have
iterations 0, 6, 7, 8 but be missing iterations 1-5. These gaps occur when
intermediate iterations failed to produce valid configurations or benchmark results.

**Missing iterations represent consumed optimization budget without successful evaluation.**

Two iteration axes are provided:
- `actual_iteration`: The real iteration number from the optimization process (may have gaps)
- `valid_evaluation_index`: Sequential index over only the recorded valid evaluations (0, 1, 2, ...)

Use `actual_iteration` when you want to show consumed optimization budget and gaps.
Use `valid_evaluation_index` when you want to compare progress over valid evaluations.

## Column Descriptions (iteration_curve_level.csv)

### Identification
- `target`: Target system (nginx, postgresql, libvpx)
- `scenario`: Load scenario (S1_idle, S2_moderate, S3_high)
- `condition`: Experimental condition (llm_no_pm, llm_with_pm)
- `with_pm`: Boolean indicating performance model usage
- `run_id`: Run identifier
- `run_number`: Run number within experiment

### Dual Iteration Axes
- `actual_iteration`: Original iteration number (may have gaps for failed iterations)
- `valid_evaluation_index`: Sequential index over valid evaluations only (0, 1, 2, ...)

### Iteration Gap Information
- `has_iteration_gaps`: True if this run has missing iteration numbers
- `n_missing_before_this`: Count of missing iterations before this evaluation

### Metrics
- `primary_metric`: Main performance metric value at this iteration
- `best_so_far_metric`: Running maximum of primary_metric up to this iteration
- `is_best_so_far`: True if this iteration achieved a new best value
- `delta_prev_abs`: Absolute change from previous valid iteration
- `delta_prev_rel`: Relative change from previous valid iteration
- `improvement_percent`: Improvement percentage from initial value

### Run-Level Context
- `total_iterations`: Total iterations in this run
- `best_iteration`: Iteration where best value was achieved
- `convergence_reached`: Whether convergence criterion was met

### Optional Columns
- `attempts`: Number of attempts in this iteration
- `recovery_attempts`: Number of recovery attempts
- `config_versions`: Number of configuration versions tested

## Column Descriptions (iteration_curve_group_summary.csv)

Aggregated statistics per actual_iteration across runs:

- `n_runs`: Number of runs with data at this iteration
- `median_primary_metric`: Median of primary_metric
- `q25_primary_metric`: 25th percentile
- `q75_primary_metric`: 75th percentile
- `mean_primary_metric`: Mean value
- `std_primary_metric`: Standard deviation
- `median_best_so_far_metric`: Median of best_so_far_metric
- `q25_best_so_far_metric`: 25th percentile
- `q75_best_so_far_metric`: 75th percentile
- `mean_best_so_far_metric`: Mean value
- `std_best_so_far_metric`: Standard deviation
- `median_delta_prev_rel`: Median relative change
- `share_positive_delta`: Share of positive changes

## Usage for Convergence Plots

### Per-Run Convergence Curves (Budget-Based)
```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('iteration_curve_level.csv')

# Filter by target/scenario/condition
subset = df[(df['target'] == 'nginx') &
            (df['scenario'] == 'S2_moderate') &
            (df['condition'] == 'llm_with_pm')]

# Plot each run using actual_iteration (shows gaps/budget usage)
for run_id in subset['run_id'].unique():
    run_data = subset[subset['run_id'] == run_id]
    plt.plot(run_data['actual_iteration'], run_data['best_so_far_metric'], alpha=0.5)
plt.xlabel('Iteration (optimization budget)')
```

### Per-Run Convergence Curves (Valid Evaluations Only)
```python
# Plot using valid_evaluation_index (no gaps)
for run_id in subset['run_id'].unique():
    run_data = subset[subset['run_id'] == run_id]
    plt.plot(run_data['valid_evaluation_index'], run_data['best_so_far_metric'], alpha=0.5)
plt.xlabel('Valid evaluation index')
```

### Aggregated Convergence Curves with Confidence Bands
```python
summary = pd.read_csv('iteration_curve_group_summary.csv')

subset = summary[(summary['target'] == 'nginx') &
                 (summary['scenario'] == 'S2_moderate')]

for condition in ['llm_no_pm', 'llm_with_pm']:
    cond_data = subset[subset['condition'] == condition]
    plt.fill_between(cond_data['actual_iteration'],
                     cond_data['q25_best_so_far_metric'],
                     cond_data['q75_best_so_far_metric'],
                     alpha=0.3)
    plt.plot(cond_data['actual_iteration'],
             cond_data['median_best_so_far_metric'],
             label=condition)
```

## Notes

- Iteration 0 represents the initial/baseline configuration
- Not all runs have the same number of iterations
- Some runs have iteration gaps (missing intermediate iterations)
- Missing iterations = failed optimization attempts (consumed budget, no valid result)
- Use `iteration_curve_group_summary.csv` for aggregate plots
- Use `iteration_curve_level.csv` for individual run analysis
"""

    readme_path = out_dir / "iteration_curve_README.md"
    readme_path.write_text(readme_content)


if __name__ == "__main__":
    main()
