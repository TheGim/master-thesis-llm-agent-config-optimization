#!/usr/bin/env python3
"""
Comprehensive CSV Extraction & Analysis Script for Master's Thesis.

Extracts all experiment data from results_final/ into structured CSV files,
calculates metrics, performs statistical tests, and generates visualizations.

Output Structure (Scientific Best Practice - Minimal Files, Maximum Structure):
- run_level.csv: Primary dataset with all runs and metrics
- iteration_level.csv: Per-iteration data for convergence analysis
- execution_level.csv: Step-by-step debugger/execution tracking
- reference_level.csv: Baseline and sampling reference data
- stats_summary.json: Statistical test results
- figures/: Visualizations (PNG + SVG)
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import warnings

import pandas as pd
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, kruskal



# =============================================================================
# CONFIGURATION
# =============================================================================

TARGETS = ["nginx", "postgresql", "libvpx"]
SCENARIOS = ["S1_idle", "S2_moderate", "S3_high"]
RESULTS_DIR = Path(__file__).parent.parent / "results_final"
OUTPUT_DIR = Path(__file__).parent.parent / "analysis_output"

# Primary metric mapping per target
PRIMARY_METRICS = {
    "nginx": "http_throughput_requests_per_second",
    "postgresql": "tpcb_like_transactions_per_second",
    "libvpx": "encoding_encoding_fps",
}

BASELINE_SCHEMA_KEYS = {
    "benchmark_results.json": {
        "nginx": {
            "primary": "requests_per_second",
            "max": "requests_per_second_max",
            "min": "requests_per_second_min",
            "iterations_completed": "iterations_completed",
            "iterations_failed": "iterations_failed",
        },
        "postgresql": {
            "primary": "transactions_per_second",
            "max": "transactions_per_second_max",
            "min": "transactions_per_second_min",
            "iterations_completed": "iterations_completed",
            "iterations_failed": "iterations_failed",
        },
        "libvpx": {
            "primary": "encoding_fps",
            "max": "encoding_fps_max",
            "min": "encoding_fps_min",
            "iterations_completed": "iterations_completed",
            "iterations_failed": "iterations_failed",
        },
    },
    "default_baseline_results.json": {
        "nginx": {
            "primary": "http_throughput_requests_per_second",
            "max": "http_throughput_requests_per_second_max",
            "min": "http_throughput_requests_per_second_min",
            "iterations_completed": "http_throughput_iterations_completed",
            "iterations_failed": "http_throughput_iterations_failed",
        },
        "postgresql": {
            "primary": "tpcb_like_transactions_per_second",
            "max": "tpcb_like_transactions_per_second_max",
            "min": "tpcb_like_transactions_per_second_min",
            "iterations_completed": "tpcb_like_iterations_completed",
            "iterations_failed": "tpcb_like_iterations_failed",
        },
        "libvpx": {
            "primary": "encoding_encoding_fps",
            "max": "encoding_encoding_fps_max",
            "min": "encoding_encoding_fps_min",
            "iterations_completed": "encoding_iterations_completed",
            "iterations_failed": "encoding_iterations_failed",
        },
    },
}

# Error classification patterns
ERROR_PATTERNS = {
    "validation": ["validation", "invalid", "schema", "constraint", "verify", "check"],
    "apply": ["deploy", "apply", "container", "docker", "restart", "start", "stop", "permission", "injection", "parameter_injection"],
    "benchmark": ["benchmark", "timeout", "connection", "wrk", "pgbench", "vpxenc", "encoding"],
    "parsing_format": ["parse", "json", "yaml", "format", "syntax", "decode"],
}


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class IterationData:
    """Single optimization iteration data."""
    iteration: int
    timestamp: str
    z_success: int  # 1 = success, 0 = failure
    agg_metric: Optional[float]
    agg_metric_max: Optional[float]
    agg_metric_min: Optional[float]
    best_so_far: bool
    best_so_far_metric: Optional[float]
    improvement_percent: float
    attempts: int
    recovery_attempts: int
    config_versions: int
    error_type: Optional[str]
    error_message: Optional[str]
    parameters: Dict[str, Any]


@dataclass
class ExecutionStepData:
    """Single execution step from agent_execution.json."""
    step_id: str
    status: str
    duration_seconds: float
    exit_code: Optional[int]
    error_message: Optional[str]
    retry_count: int
    fixed_by_debugging: bool


@dataclass
class ExecutionData:
    """Execution tracking data from agent_execution.json."""
    config_version: int
    recovery_attempts: int
    total_steps: int
    completed_steps: int
    failed_steps: int
    skipped_steps: int
    success: bool
    steps: List[ExecutionStepData]
    total_retries: int = 0
    steps_fixed_by_debugging: int = 0


@dataclass
class PipelineTimingData:
    """Pipeline phase timing from pipeline_timing.json."""
    discovery_seconds: float = 0.0
    planning_seconds: float = 0.0
    retrieval_seconds: float = 0.0
    configuration_execution_seconds: float = 0.0
    benchmarking_seconds: float = 0.0
    optimization_seconds: float = 0.0
    total_seconds: float = 0.0


@dataclass
class RunData:
    """Single LLM optimization run data."""
    target: str
    scenario: str
    run_id: str
    run_number: int
    run_type: str  # "full" or "modified"
    with_pm: bool
    success: bool
    duration_seconds: float
    started_at: str
    iterations: List[IterationData]
    execution: Optional[ExecutionData] = None
    timing: Optional[PipelineTimingData] = None
    # Calculated metrics
    T_first: Optional[int] = None
    N_fail: int = 0
    N_rec: int = 0
    N_rec_total: int = 0  # Total recovery attempts across ALL iterations
    P_le_3: int = 0
    Y_final: Optional[float] = None
    Y_initial: Optional[float] = None
    Y_first_success: Optional[float] = None
    best_iteration: Optional[int] = None
    improvement_total: Optional[float] = None
    T_tau: Optional[int] = None
    tau: Optional[float] = None
    convergence_reached: bool = False
    error_counts: Dict[str, int] = field(default_factory=dict)


@dataclass
class ReferenceData:
    """Baseline or sampling reference data."""
    target: str
    scenario: str
    reference_type: str  # "baseline" or "sampling"
    Y_value: Optional[float]
    Y_max: Optional[float]
    Y_min: Optional[float]
    iterations_total: int
    iterations_successful: int
    duration_seconds: float
    seed: Optional[int]
    best_iteration: Optional[int]
    parameters: Dict[str, Any]


# =============================================================================
# DATA LOADING MODULE
# =============================================================================

def load_json(path: Path) -> Optional[Dict]:
    """Load JSON file, return None if not found or invalid."""
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def classify_error(error_messages: List[Any]) -> Tuple[Optional[str], Optional[str]]:
    """Classify error type based on error messages or structured error objects."""
    if not error_messages:
        return None, None

    normalized_messages: List[str] = []
    for error in error_messages:
        if isinstance(error, str):
            normalized_messages.append(error)
            continue
        if isinstance(error, dict):
            phase = str(error.get("phase", "")).strip()
            message = str(error.get("error", "")).strip()
            attempt = error.get("attempt")
            parts = [part for part in (phase, message) if part]
            if attempt is not None:
                parts.append(f"attempt={attempt}")
            if parts:
                normalized_messages.append(": ".join(parts[:2]) if len(parts) >= 2 else parts[0])
            continue
        if error is not None:
            normalized_messages.append(str(error))

    if not normalized_messages:
        return None, None

    combined = " ".join(normalized_messages).lower()

    for error_type, patterns in ERROR_PATTERNS.items():
        for pattern in patterns:
            if pattern in combined:
                return error_type, "; ".join(normalized_messages[:2])

    return "other", "; ".join(normalized_messages[:2])


def find_baseline_dir(baseline_results_dir: Path) -> Optional[Path]:
    """Find the baseline directory across legacy and current naming schemes."""
    if not baseline_results_dir.exists():
        return None

    candidate_dirs: List[Path] = []
    for fixed_name in ("default_deploy", "baseline_deploy"):
        fixed_dir = baseline_results_dir / fixed_name
        if fixed_dir.is_dir():
            candidate_dirs.append(fixed_dir)

    candidate_dirs.extend(sorted(
        [
            path
            for path in baseline_results_dir.glob("default_*")
            if path.is_dir() and path.name not in {"default_deploy", "baseline_deploy"}
        ],
        reverse=True,
    ))

    for candidate_dir in candidate_dirs:
        if (candidate_dir / "benchmark_results.json").exists():
            return candidate_dir
        if (candidate_dir / "default_baseline_results.json").exists():
            return candidate_dir

    return None


def load_baseline_payload(baseline_dir: Path) -> Optional[Tuple[str, Dict[str, Any], float]]:
    """Load baseline metrics from a known baseline file format."""
    for filename in ("benchmark_results.json", "default_baseline_results.json"):
        data = load_json(baseline_dir / filename)
        if not data:
            continue

        if "results" in data:
            results = data.get("results", [])
            if not results:
                continue

            result = results[0]
            return filename, result.get("metrics", {}), result.get("duration_seconds", 0.0)

        if "metrics" in data:
            return filename, data.get("metrics", {}), data.get("duration_seconds", 0.0)

    return None


def load_execution_data(run_dir: Path) -> Optional[ExecutionData]:
    """Load agent_execution.json for step-by-step tracking."""
    data = load_json(run_dir / "agent_execution.json")
    if not data:
        return None

    meta = data.get("meta", {})
    summary = data.get("summary", {})
    steps_data = data.get("steps", [])

    steps = []
    total_retries = 0
    steps_fixed = 0

    for step in steps_data:
        retry_count = step.get("retry_count", 0)
        total_retries += retry_count

        error_msg = step.get("error_message")
        fixed_by_debugging = error_msg and "fixed by iterative debugging" in error_msg.lower()
        if fixed_by_debugging:
            steps_fixed += 1

        steps.append(ExecutionStepData(
            step_id=step.get("step_id", ""),
            status=step.get("status", ""),
            duration_seconds=step.get("duration_seconds", 0.0),
            exit_code=step.get("exit_code"),
            error_message=error_msg,
            retry_count=retry_count,
            fixed_by_debugging=fixed_by_debugging,
        ))

    return ExecutionData(
        config_version=meta.get("config_version", 1),
        recovery_attempts=meta.get("recovery_attempts", 0),
        total_steps=summary.get("total_steps", len(steps)),
        completed_steps=summary.get("completed", 0),
        failed_steps=summary.get("failed", 0),
        skipped_steps=summary.get("skipped", 0),
        success=summary.get("success", False),
        steps=steps,
        total_retries=total_retries,
        steps_fixed_by_debugging=steps_fixed,
    )


def load_pipeline_timing(run_dir: Path) -> Optional[PipelineTimingData]:
    """Load pipeline_timing.json for phase durations."""
    data = load_json(run_dir / "pipeline_timing.json")
    if not data:
        # Fallback to run_meta.json timing
        run_meta = load_json(run_dir / "run_meta.json")
        if run_meta and "timing" in run_meta:
            timing = run_meta["timing"]
            return PipelineTimingData(
                discovery_seconds=timing.get("discovery", {}).get("duration_seconds", 0.0),
                planning_seconds=timing.get("planning", {}).get("duration_seconds", 0.0),
                retrieval_seconds=timing.get("retrieval", {}).get("duration_seconds", 0.0),
                configuration_execution_seconds=timing.get("configuration_execution", {}).get("duration_seconds", 0.0),
                benchmarking_seconds=timing.get("benchmarking", {}).get("duration_seconds", 0.0),
                optimization_seconds=timing.get("optimization", {}).get("duration_seconds", 0.0),
                total_seconds=run_meta.get("duration_seconds", 0.0),
            )
        return None

    phases = data.get("phases", {})
    return PipelineTimingData(
        discovery_seconds=phases.get("discovery", {}).get("duration_seconds", 0.0),
        planning_seconds=phases.get("planning", {}).get("duration_seconds", 0.0),
        retrieval_seconds=phases.get("retrieval", {}).get("duration_seconds", 0.0),
        configuration_execution_seconds=phases.get("configuration_execution", {}).get("duration_seconds", 0.0),
        benchmarking_seconds=phases.get("benchmarking", {}).get("duration_seconds", 0.0),
        optimization_seconds=phases.get("optimization", {}).get("duration_seconds", 0.0),
        total_seconds=data.get("total_duration_seconds", 0.0),
    )


def load_iteration_files(run_dir: Path, target: str) -> List[IterationData]:
    """Load all iteration files from optimization_iterations/ directory."""
    iterations_dir = run_dir / "optimization_iterations"
    iterations = []

    if not iterations_dir.exists():
        return iterations

    iteration_files = sorted(iterations_dir.glob("iteration_*.json"))
    best_so_far_metric = None
    primary_key = PRIMARY_METRICS.get(target, "")

    for iter_file in iteration_files:
        data = load_json(iter_file)
        if not data:
            continue

        execution = data.get("execution", {})
        success = execution.get("success", False) and execution.get("benchmark_success", False)

        metrics = data.get("metrics", {})
        primary_metric = data.get("primary_metric")

        # Get max/min values
        agg_max = metrics.get(f"{primary_key}_max")
        agg_min = metrics.get(f"{primary_key}_min")

        # Update best_so_far tracking
        if success and primary_metric is not None:
            if best_so_far_metric is None or primary_metric > best_so_far_metric:
                best_so_far_metric = primary_metric

        error_type, error_msg = classify_error(execution.get("errors", []))

        iterations.append(IterationData(
            iteration=data.get("iteration", 0),
            timestamp=data.get("timestamp", ""),
            z_success=1 if success else 0,
            agg_metric=primary_metric if success else None,
            agg_metric_max=agg_max,
            agg_metric_min=agg_min,
            best_so_far=data.get("best_so_far", False),
            best_so_far_metric=best_so_far_metric,
            improvement_percent=data.get("improvement_percent", 0.0),
            attempts=execution.get("attempts", 1),
            recovery_attempts=execution.get("recovery_attempts", 0),
            config_versions=execution.get("config_versions", 1),
            # Capture errors even if iteration eventually succeeded (after recovery)
            error_type=error_type,
            error_message=error_msg,
            parameters=data.get("parameters", {}),
        ))

    return iterations


def load_run(run_dir: Path, target: str, scenario: str) -> Optional[RunData]:
    """Load a single LLM run from its directory."""
    run_meta = load_json(run_dir / "run_meta.json")
    if not run_meta:
        return None

    iterations = load_iteration_files(run_dir, target)
    execution = load_execution_data(run_dir)
    timing = load_pipeline_timing(run_dir)

    run_id = run_dir.name
    with_pm = run_meta.get("with_pm", "with_pm" in run_id)

    # Get initial benchmark value
    initial_benchmark = load_json(run_dir / "benchmark_initial.json")
    Y_initial = None
    if initial_benchmark:
        primary_key = PRIMARY_METRICS.get(target, "")
        # Try new format first (direct metrics)
        if "metrics" in initial_benchmark and "results" not in initial_benchmark:
            Y_initial = initial_benchmark.get("metrics", {}).get(primary_key)
        # Legacy format with results array
        else:
            results = initial_benchmark.get("results", [])
            if results:
                metrics = results[0].get("metrics", {})
                Y_initial = metrics.get(primary_key)

    # Fallback: use baseline_metrics from run_meta.json
    if Y_initial is None and run_meta.get("baseline_metrics"):
        primary_key = PRIMARY_METRICS.get(target, "")
        Y_initial = run_meta.get("baseline_metrics", {}).get(primary_key)

    return RunData(
        target=target,
        scenario=scenario,
        run_id=run_id,
        run_number=run_meta.get("run_number", 0),
        run_type=run_meta.get("run_type", "unknown"),
        with_pm=with_pm,
        success=run_meta.get("success", False),
        duration_seconds=run_meta.get("duration_seconds", 0.0),
        started_at=run_meta.get("started_at", ""),
        iterations=iterations,
        execution=execution,
        timing=timing,
        convergence_reached=run_meta.get("optimization", {}).get("convergence_reached", False),
        Y_initial=Y_initial,
    )


def load_baseline(baseline_dir: Path, target: str, scenario: str) -> Optional[ReferenceData]:
    """Load baseline (default_deploy) data."""
    payload = load_baseline_payload(baseline_dir)
    if not payload:
        return None

    source_name, metrics, duration_seconds = payload
    schema = BASELINE_SCHEMA_KEYS.get(source_name, {}).get(target)
    if not schema:
        return None

    primary_value = metrics.get(schema["primary"])
    iterations_completed = metrics.get(schema["iterations_completed"])
    iterations_failed = metrics.get(schema["iterations_failed"])

    if primary_value is None or iterations_completed is None or iterations_failed is None:
        return None

    return ReferenceData(
        target=target,
        scenario=scenario,
        reference_type="baseline",
        Y_value=primary_value,
        Y_max=metrics.get(schema["max"]),
        Y_min=metrics.get(schema["min"]),
        iterations_total=iterations_completed + iterations_failed,
        iterations_successful=iterations_completed,
        duration_seconds=duration_seconds,
        seed=None,
        best_iteration=0,
        parameters={},
    )


def load_sampling(sampling_dir: Path, target: str, scenario: str) -> Optional[ReferenceData]:
    """Load sampling results."""
    sampling_file = sampling_dir / "sampling_results.json"
    data = load_json(sampling_file)

    if not data:
        return None

    primary_key = PRIMARY_METRICS.get(target, "")
    best_iteration = data.get("best_iteration")
    successful_iterations = data.get("successful_iterations", 0)

    best_iteration_record = None
    for iteration in data.get("iterations", []):
        if (
            iteration.get("success")
            and best_iteration is not None
            and iteration.get("iteration") == best_iteration
        ):
            best_iteration_record = iteration
            break

    best_metrics = best_iteration_record.get("metrics", {}) if best_iteration_record else {}

    primary_value = best_metrics.get(primary_key)
    if primary_value is None:
        primary_value = data.get("best_primary_metric")

    if primary_value is not None:
        try:
            if not np.isfinite(float(primary_value)):
                primary_value = None
        except (TypeError, ValueError):
            primary_value = None

    metric_max = best_metrics.get(f"{primary_key}_max") if primary_key else None
    metric_min = best_metrics.get(f"{primary_key}_min") if primary_key else None
    if successful_iterations == 0:
        best_iteration = None

    return ReferenceData(
        target=target,
        scenario=scenario,
        reference_type="sampling",
        Y_value=primary_value,
        Y_max=metric_max,
        Y_min=metric_min,
        iterations_total=data.get("total_iterations", 0),
        iterations_successful=successful_iterations,
        duration_seconds=data.get("total_duration_seconds", 0.0),
        seed=data.get("seed"),
        best_iteration=best_iteration,
        parameters=data.get("best_parameters", {}),
    )


def load_all_data() -> Tuple[List[RunData], List[ReferenceData]]:
    """Load all experiment data from results_final/."""
    all_runs: List[RunData] = []
    all_references: List[ReferenceData] = []

    for target in TARGETS:
        target_dir = RESULTS_DIR / target / "final"

        if not target_dir.exists():
            print(f"Warning: Target directory not found: {target_dir}")
            continue

        for scenario in SCENARIOS:
            scenario_dir = target_dir / scenario

            if not scenario_dir.exists():
                print(f"Warning: Scenario directory not found: {scenario_dir}")
                continue

            runs_dir = scenario_dir / "runs"

            # Load LLM runs
            test_results_dir = runs_dir / "test_results" / target
            if test_results_dir.exists():
                for run_dir in sorted(test_results_dir.glob("run_*")):
                    if run_dir.is_dir():
                        run_data = load_run(run_dir, target, scenario)
                        if run_data:
                            all_runs.append(run_data)

            # Load baseline
            baseline_results_dir = runs_dir / "baseline_results" / target
            baseline_dir = find_baseline_dir(baseline_results_dir)
            if baseline_dir:
                baseline_data = load_baseline(baseline_dir, target, scenario)
                if baseline_data:
                    all_references.append(baseline_data)

            # Load sampling
            if baseline_results_dir.exists():
                for sampling_dir in sorted(baseline_results_dir.glob("sampling_*"), reverse=True):
                    if sampling_dir.is_dir():
                        sampling_data = load_sampling(sampling_dir, target, scenario)
                        if sampling_data:
                            all_references.append(sampling_data)
                        break

    print(f"Loaded {len(all_runs)} LLM runs and {len(all_references)} reference results")
    return all_runs, all_references


# =============================================================================
# METRIC CALCULATION MODULE
# =============================================================================

def calculate_run_metrics(run: RunData, references: List[ReferenceData]) -> RunData:
    """Calculate all derived metrics for a run."""
    if not run.iterations:
        return run

    # T_first: First successful iteration (1-indexed)
    success_indices = [i for i, it in enumerate(run.iterations) if it.z_success == 1]
    if success_indices:
        run.T_first = success_indices[0] + 1
    else:
        run.T_first = None

    # N_fail: Failed iterations before first success
    if run.T_first:
        run.N_fail = sum(1 for it in run.iterations[:run.T_first - 1] if it.z_success == 0)
    else:
        run.N_fail = len(run.iterations)

    # N_rec: Recovery attempts before first success
    if run.T_first:
        run.N_rec = sum(it.recovery_attempts for it in run.iterations[:run.T_first])
    else:
        run.N_rec = sum(it.recovery_attempts for it in run.iterations)

    # N_rec_total: Total recovery attempts across ALL iterations
    run.N_rec_total = sum(it.recovery_attempts for it in run.iterations)

    # P_le_3: Success within first 3 iterations
    run.P_le_3 = 1 if run.T_first and run.T_first <= 3 else 0

    # Y_final: Best metric achieved across successful iterations
    successful_iterations = [(i, it.agg_metric) for i, it in enumerate(run.iterations)
                             if it.z_success == 1 and it.agg_metric is not None]
    if successful_iterations:
        run.Y_final = max(m for _, m in successful_iterations)
        run.Y_first_success = successful_iterations[0][1]
        run.best_iteration = max(successful_iterations, key=lambda x: x[1])[0] + 1  # 1-indexed

        # Improvement from first success to final
        if run.Y_first_success and run.Y_first_success != 0:
            run.improvement_total = (run.Y_final - run.Y_first_success) / abs(run.Y_first_success)
    else:
        run.Y_final = None
        run.Y_first_success = None
        run.best_iteration = None
        run.improvement_total = None

    # tau and T_tau
    if run.Y_final:
        run.tau = 0.95 * run.Y_final

        best_so_far = None
        for i, it in enumerate(run.iterations):
            if it.z_success == 1 and it.agg_metric is not None:
                if best_so_far is None or it.agg_metric > best_so_far:
                    best_so_far = it.agg_metric
                if best_so_far >= run.tau:
                    run.T_tau = i + 1
                    break

    # Error classification counts
    error_counts = {"validation": 0, "apply": 0, "benchmark": 0, "parsing_format": 0, "other": 0}
    for it in run.iterations:
        if it.error_type:
            error_counts[it.error_type] = error_counts.get(it.error_type, 0) + 1
    run.error_counts = error_counts

    return run


# =============================================================================
# CSV EXPORT MODULE
# =============================================================================

def export_run_level_csv(runs: List[RunData], references: List[ReferenceData], output_path: Path) -> pd.DataFrame:
    """Export run_level.csv - the primary analysis dataset."""
    rows = []

    # Build reference lookup
    ref_lookup = {}
    for ref in references:
        key = (ref.target, ref.scenario, ref.reference_type)
        ref_lookup[key] = ref

    for run in runs:
        # Get reference values
        baseline_ref = ref_lookup.get((run.target, run.scenario, "baseline"))
        sampling_ref = ref_lookup.get((run.target, run.scenario, "sampling"))

        Y_base = baseline_ref.Y_value if baseline_ref else None
        Y_samp = sampling_ref.Y_value if sampling_ref else None

        # Calculate deltas
        delta_abs_base = delta_rel_base = delta_abs_samp = delta_rel_samp = None
        if run.Y_final is not None:
            if Y_base is not None and Y_base != 0:
                delta_abs_base = run.Y_final - Y_base
                delta_rel_base = (run.Y_final - Y_base) / abs(Y_base)
            if Y_samp is not None and Y_samp != 0:
                delta_abs_samp = run.Y_final - Y_samp
                delta_rel_samp = (run.Y_final - Y_samp) / abs(Y_samp)

        # Execution metrics
        exec_data = run.execution
        total_retries = exec_data.total_retries if exec_data else 0
        steps_fixed = exec_data.steps_fixed_by_debugging if exec_data else 0
        total_steps = exec_data.total_steps if exec_data else 0
        failed_steps = exec_data.failed_steps if exec_data else 0
        config_versions = exec_data.config_version if exec_data else 1

        # Timing metrics
        timing = run.timing
        discovery_s = timing.discovery_seconds if timing else 0.0
        planning_s = timing.planning_seconds if timing else 0.0
        retrieval_s = timing.retrieval_seconds if timing else 0.0
        config_exec_s = timing.configuration_execution_seconds if timing else 0.0
        benchmark_s = timing.benchmarking_seconds if timing else 0.0
        optimization_s = timing.optimization_seconds if timing else 0.0

        row = {
            # Identifiers
            "target": run.target,
            "scenario": run.scenario,
            "run_id": run.run_id,
            "run_number": run.run_number,
            "run_type": run.run_type,
            "condition": "llm_with_pm" if run.with_pm else "llm_no_pm",
            "with_pm": run.with_pm,
            "success": run.success,

            # Convergence metrics
            "T_first": run.T_first,
            "N_fail": run.N_fail,
            "N_rec": run.N_rec,
            "N_rec_total": run.N_rec_total,
            "P_le_3": run.P_le_3,
            "T_tau": run.T_tau,
            "tau": run.tau,
            "convergence_reached": run.convergence_reached,
            "total_iterations": len(run.iterations),

            # Performance metrics
            "Y_initial": run.Y_initial,
            "Y_first_success": run.Y_first_success,
            "Y_final": run.Y_final,
            "best_iteration": run.best_iteration,
            "improvement_total": run.improvement_total,
            "Y_base": Y_base,
            "Y_samp": Y_samp,
            "delta_abs_base": delta_abs_base,
            "delta_rel_base": delta_rel_base,
            "delta_abs_samp": delta_abs_samp,
            "delta_rel_samp": delta_rel_samp,

            # Execution/Debugger metrics
            "total_retries": total_retries,
            "steps_fixed_by_debugging": steps_fixed,
            "total_steps": total_steps,
            "failed_steps": failed_steps,
            "config_versions": config_versions,

            # Timing metrics (seconds)
            "duration_total_s": run.duration_seconds,
            "duration_discovery_s": discovery_s,
            "duration_planning_s": planning_s,
            "duration_retrieval_s": retrieval_s,
            "duration_config_exec_s": config_exec_s,
            "duration_benchmark_s": benchmark_s,
            "duration_optimization_s": optimization_s,

            # Error counts
            "error_count_validation": run.error_counts.get("validation", 0),
            "error_count_apply": run.error_counts.get("apply", 0),
            "error_count_benchmark": run.error_counts.get("benchmark", 0),
            "error_count_parsing": run.error_counts.get("parsing_format", 0),
            "error_count_other": run.error_counts.get("other", 0),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Exported {len(rows)} rows to {output_path}")
    return df


def export_iteration_level_csv(runs: List[RunData], output_path: Path) -> pd.DataFrame:
    """Export iteration_level.csv with all iteration-level data."""
    rows = []

    for run in runs:
        best_so_far_metric = None
        prev_metric = None

        for it in run.iterations:
            # Track best so far
            if it.z_success == 1 and it.agg_metric is not None:
                if best_so_far_metric is None or it.agg_metric > best_so_far_metric:
                    best_so_far_metric = it.agg_metric

            # Calculate delta from previous
            delta_prev_abs = delta_prev_rel = None
            if it.agg_metric is not None and prev_metric is not None and prev_metric != 0:
                delta_prev_abs = it.agg_metric - prev_metric
                delta_prev_rel = (it.agg_metric - prev_metric) / abs(prev_metric)

            if it.agg_metric is not None:
                prev_metric = it.agg_metric

            rows.append({
                "target": run.target,
                "scenario": run.scenario,
                "run_id": run.run_id,
                "run_number": run.run_number,
                "condition": "llm_with_pm" if run.with_pm else "llm_no_pm",
                "with_pm": run.with_pm,
                "iteration": it.iteration,
                "timestamp": it.timestamp,
                "z_success": it.z_success,
                "agg_metric": it.agg_metric,
                "agg_metric_max": it.agg_metric_max,
                "agg_metric_min": it.agg_metric_min,
                "best_so_far": it.best_so_far,
                "best_so_far_metric": best_so_far_metric,
                "improvement_percent": it.improvement_percent,
                "delta_prev_abs": delta_prev_abs,
                "delta_prev_rel": delta_prev_rel,
                "attempts": it.attempts,
                "recovery_attempts": it.recovery_attempts,
                "config_versions": it.config_versions,
                "error_type": it.error_type,
                "error_message": it.error_message,
                "parameters_json": json.dumps(it.parameters) if it.parameters else None,
            })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Exported {len(rows)} rows to {output_path}")
    return df


def export_execution_level_csv(runs: List[RunData], output_path: Path) -> pd.DataFrame:
    """Export execution_level.csv with step-by-step debugger details."""
    rows = []

    for run in runs:
        if not run.execution:
            continue

        for step in run.execution.steps:
            rows.append({
                "target": run.target,
                "scenario": run.scenario,
                "run_id": run.run_id,
                "run_number": run.run_number,
                "condition": "llm_with_pm" if run.with_pm else "llm_no_pm",
                "with_pm": run.with_pm,
                "step_id": step.step_id,
                "status": step.status,
                "duration_seconds": step.duration_seconds,
                "exit_code": step.exit_code,
                "retry_count": step.retry_count,
                "fixed_by_debugging": step.fixed_by_debugging,
                "error_message": step.error_message,
            })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Exported {len(rows)} rows to {output_path}")
    return df


def export_reference_level_csv(references: List[ReferenceData], output_path: Path) -> pd.DataFrame:
    """Export reference_level.csv with baseline and sampling data."""
    rows = []

    for ref in references:
        rows.append({
            "target": ref.target,
            "scenario": ref.scenario,
            "condition": ref.reference_type,
            "Y_value": ref.Y_value,
            "Y_max": ref.Y_max,
            "Y_min": ref.Y_min,
            "iterations_total": ref.iterations_total,
            "iterations_successful": ref.iterations_successful,
            "duration_seconds": ref.duration_seconds,
            "seed": ref.seed,
            "best_iteration": ref.best_iteration,
            "parameters_json": json.dumps(ref.parameters) if ref.parameters else None,
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Exported {len(rows)} rows to {output_path}")
    return df


# =============================================================================
# STATISTICS MODULE
# =============================================================================

def cliffs_delta(group1: List[float], group2: List[float]) -> float:
    """Calculate Cliff's Delta effect size."""
    n1, n2 = len(group1), len(group2)
    if n1 == 0 or n2 == 0:
        return 0.0

    more = sum(1 for a in group1 for b in group2 if a > b)
    less = sum(1 for a in group1 for b in group2 if a < b)

    return (more - less) / (n1 * n2)


def run_statistical_tests(run_level_df: pd.DataFrame) -> Dict[str, Any]:
    """Run all statistical tests and return results."""
    results = {
        "pm_vs_no_pm": {},
        "scenario_comparisons": {},
        "overall_summary": {},
    }

    # PM vs NoPM comparisons per target × scenario
    for target in TARGETS:
        for scenario in SCENARIOS:
            subset = run_level_df[(run_level_df["target"] == target) & (run_level_df["scenario"] == scenario)]

            pm_data = subset[subset["with_pm"] == True]
            no_pm_data = subset[subset["with_pm"] == False]

            if len(pm_data) < 2 or len(no_pm_data) < 2:
                continue

            key = f"{target}_{scenario}"
            results["pm_vs_no_pm"][key] = {}

            # Y_final comparison
            pm_Y = pm_data["Y_final"].dropna().tolist()
            no_pm_Y = no_pm_data["Y_final"].dropna().tolist()

            if pm_Y and no_pm_Y:
                try:
                    stat, p_value = mannwhitneyu(pm_Y, no_pm_Y, alternative="two-sided")
                    results["pm_vs_no_pm"][key]["Y_final"] = {
                        "test": "Mann-Whitney U",
                        "statistic": float(stat),
                        "p_value": float(p_value),
                        "effect_size": cliffs_delta(pm_Y, no_pm_Y),
                        "effect_size_type": "Cliff's Delta",
                        "mean_pm": float(np.mean(pm_Y)),
                        "mean_no_pm": float(np.mean(no_pm_Y)),
                        "n_pm": len(pm_Y),
                        "n_no_pm": len(no_pm_Y),
                    }
                except Exception as e:
                    results["pm_vs_no_pm"][key]["Y_final"] = {"error": str(e)}

            # T_first comparison
            pm_T = pm_data["T_first"].dropna().tolist()
            no_pm_T = no_pm_data["T_first"].dropna().tolist()

            if pm_T and no_pm_T:
                try:
                    stat, p_value = mannwhitneyu(pm_T, no_pm_T, alternative="two-sided")
                    results["pm_vs_no_pm"][key]["T_first"] = {
                        "test": "Mann-Whitney U",
                        "statistic": float(stat),
                        "p_value": float(p_value),
                        "effect_size": cliffs_delta(pm_T, no_pm_T),
                        "effect_size_type": "Cliff's Delta",
                        "mean_pm": float(np.mean(pm_T)),
                        "mean_no_pm": float(np.mean(no_pm_T)),
                        "n_pm": len(pm_T),
                        "n_no_pm": len(no_pm_T),
                    }
                except Exception as e:
                    results["pm_vs_no_pm"][key]["T_first"] = {"error": str(e)}

            # P_le_3 comparison (Fisher's exact)
            pm_success_3 = int(pm_data["P_le_3"].sum())
            pm_fail_3 = len(pm_data) - pm_success_3
            no_pm_success_3 = int(no_pm_data["P_le_3"].sum())
            no_pm_fail_3 = len(no_pm_data) - no_pm_success_3

            contingency = [[pm_success_3, pm_fail_3], [no_pm_success_3, no_pm_fail_3]]
            try:
                odds_ratio, p_value = fisher_exact(contingency)
                results["pm_vs_no_pm"][key]["P_le_3"] = {
                    "test": "Fisher's exact",
                    "odds_ratio": float(odds_ratio) if not np.isinf(odds_ratio) else "inf",
                    "p_value": float(p_value),
                    "contingency_table": contingency,
                }
            except Exception as e:
                results["pm_vs_no_pm"][key]["P_le_3"] = {"error": str(e)}

    # Scenario comparisons per target
    for target in TARGETS:
        target_data = run_level_df[run_level_df["target"] == target]

        groups = []
        for scenario in SCENARIOS:
            scenario_Y = target_data[target_data["scenario"] == scenario]["Y_final"].dropna().tolist()
            if scenario_Y:
                groups.append(scenario_Y)

        if len(groups) >= 2:
            try:
                stat, p_value = kruskal(*groups)
                results["scenario_comparisons"][target] = {
                    "test": "Kruskal-Wallis",
                    "statistic": float(stat),
                    "p_value": float(p_value),
                    "n_per_group": [len(g) for g in groups],
                }
            except Exception as e:
                results["scenario_comparisons"][target] = {"error": str(e)}

    # Overall summary
    results["overall_summary"] = {
        "total_runs": len(run_level_df),
        "runs_with_pm": len(run_level_df[run_level_df["with_pm"] == True]),
        "runs_without_pm": len(run_level_df[run_level_df["with_pm"] == False]),
        "overall_success_rate": float(run_level_df["success"].mean()),
        "mean_Y_final": float(run_level_df["Y_final"].mean()) if run_level_df["Y_final"].notna().any() else None,
    }

    return results


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main entry point."""
    print("=" * 60)
    print("Comprehensive CSV Extraction & Analysis Script")
    print("=" * 60)

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Load data
    print("\n[1/5] Loading data...")
    runs, references = load_all_data()

    if not runs:
        print("ERROR: No run data found!")
        sys.exit(1)

    # Calculate metrics
    print("\n[2/5] Calculating metrics...")
    for run in runs:
        run = calculate_run_metrics(run, references)

    # Export CSVs
    print("\n[3/5] Exporting CSVs...")
    run_level_df = export_run_level_csv(runs, references, OUTPUT_DIR / "run_level.csv")
    iteration_level_df = export_iteration_level_csv(runs, OUTPUT_DIR / "iteration_level.csv")
    export_execution_level_csv(runs, OUTPUT_DIR / "execution_level.csv")
    export_reference_level_csv(references, OUTPUT_DIR / "reference_level.csv")

    # Statistical tests
    print("\n[4/4] Running statistical tests...")
    stats_results = run_statistical_tests(run_level_df)

    with open(OUTPUT_DIR / "stats_summary.json", "w") as f:
        json.dump(stats_results, f, indent=2)
    print("Exported stats_summary.json")

    print("\n" + "=" * 60)
    print("DONE! Output written to:", OUTPUT_DIR)
    print("=" * 60)

    print("\nOutput files:")
    print("  - run_level.csv (primary analysis dataset)")
    print("  - iteration_level.csv (iteration-level data)")
    print("  - execution_level.csv (debugger step details)")
    print("  - reference_level.csv (baseline & sampling)")
    print("  - stats_summary.json (statistical tests)")

    print(f"\nSummary:")
    print(f"  - Total LLM runs: {len(runs)}")
    print(f"  - Total references: {len(references)}")
    print(f"  - Targets: {', '.join(TARGETS)}")
    print(f"  - Scenarios: {', '.join(SCENARIOS)}")


if __name__ == "__main__":
    main()
