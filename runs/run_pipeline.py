import json
import os
import sys
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agent_discovery import write_audit_file


def load_json(path: str) -> Dict[str, Any]:
    """Load JSON file."""
    with open(path) as f:
        return json.load(f)


def save_json(path: str, data: Dict[str, Any]) -> None:
    """Save JSON file."""
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def extract_parameters_from_config(config_path: str) -> Dict[str, Any]:
    """Extract parameter values from configuration JSON."""
    config = load_json(config_path)
    params = {}
    for param in config.get("parameters", []):
        name = param.get("name")
        value = param.get("value")
        if name:
            params[name] = value
    return params


def run_benchmark(target: str, out_dir: str) -> Dict[str, float]:
    """
    Run benchmarks for target and return metrics.

    Returns dict of metric_name -> value (higher is better).
    """
    # Import the appropriate benchmark module
    try:
        if target == "nginx":
            from benchmarks.benchmark_nginx import NginxBenchmark
            benchmark = NginxBenchmark(Path(out_dir))
        elif target == "7z":
            from benchmarks.benchmark_7z import SevenZipBenchmark
            benchmark = SevenZipBenchmark(Path(out_dir))
        elif target == "apache":
            from benchmarks.benchmark_apache import ApacheBenchmark
            benchmark = ApacheBenchmark(Path(out_dir))
        elif target == "mysql-mariadb":
            from benchmarks.benchmark_mysql import MySQLBenchmark
            benchmark = MySQLBenchmark(Path(out_dir))
        elif target == "postgresql":
            from benchmarks.benchmark_postgresql import PostgreSQLBenchmark
            benchmark = PostgreSQLBenchmark(Path(out_dir))
        elif target == "x264":
            from benchmarks.benchmark_x264 import X264Benchmark
            benchmark = X264Benchmark(Path(out_dir))
        elif target == "libvpx":
            from benchmarks.benchmark_libvpx import LibvpxBenchmark
            benchmark = LibvpxBenchmark(Path(out_dir))
        elif target == "lrzip":
            from benchmarks.benchmark_lrzip import LrzipBenchmark
            benchmark = LrzipBenchmark(Path(out_dir))
        else:
            print(f"[pipeline] No benchmark available for target '{target}'", flush=True)
            return {}

        results = benchmark.execute()

        # Aggregate metrics from results
        metrics = {}
        for result in results:
            if result.success:
                for key, value in result.metrics.items():
                    if isinstance(value, (int, float)):
                        metrics[f"{result.name}_{key}"] = value

        return metrics

    except Exception as e:
        print(f"[pipeline] Benchmark error: {e}", flush=True)
        return {}


def run_pipeline(
    target: str,
    goal_profile: str = "high-performance",
    performance_model_path: str | None = None,
    use_performance_model: bool = False,
    model: str | None = None,
    temperature: float = 0.0,
    reflect_discovery: bool = False,
    reflect_planning: bool = False,
    out_dir: str = "out",
    run_retrieval: bool = True,
    # Benchmark parameters
    run_benchmarks: bool = False,
    # Optimization parameters (requires run_benchmarks=True)
    enable_optimization: bool = False,
    max_optimization_iterations: int = 10,
    convergence_threshold: float = 0.01,
    convergence_patience: int = 3,
    # Iterative debugging parameters
    enable_iterative_debug: bool = True,
    max_debug_iterations: int = 10,
    # Phase skipping (for debugging - saves tokens!)
    start_from: str = "discovery",  # discovery, planning, retrieval, configuration, execution
    # Parameter limit
    max_parameters: int | None = None,
) -> None:
    """
    Run the full configuration pipeline.

    The pipeline consists of:
    1. Discovery - gather system information
    2. Planning - determine configuration parameters
    3. Retrieval - fetch relevant documentation
    4. Configuration - generate config files and steps
    5. Execution - apply configuration (with recovery loop)
    6. Optimization loop (optional):
       - Benchmark performance
       - Bayesian optimization suggests improvements
       - Re-configure and re-execute
       - Repeat until convergence

    Use start_from to skip earlier phases (useful for debugging):
      - "discovery" (default) - run all phases
      - "planning" - skip discovery (uses existing audit file)
      - "retrieval" - skip discovery + planning
      - "configuration" - skip discovery + planning + retrieval
      - "execution" - skip all, just run execution (uses existing config)
    """
    PHASES = ["discovery", "planning", "retrieval", "configuration", "execution"]
    if start_from not in PHASES:
        print(f"[pipeline] Invalid start_from value: {start_from}. Valid options: {PHASES}", flush=True)
        sys.exit(1)

    start_index = PHASES.index(start_from)
    if start_index > 0:
        print(f"[pipeline] Skipping phases before '{start_from}': {PHASES[:start_index]}", flush=True)
    # Request sudo access upfront to cache credentials for the entire pipeline
    print("[pipeline] Requesting sudo access for pipeline execution...", flush=True)
    try:
        subprocess.run(["sudo", "-v"], check=True)
        print("[pipeline] Sudo access granted. Credentials cached for pipeline.", flush=True)
    except subprocess.CalledProcessError:
        print("[pipeline] Warning: Could not obtain sudo access. Some operations may fail.", flush=True)

    os.environ["MA_OUT_DIR"] = out_dir
    os.makedirs(out_dir, exist_ok=True)

    env = os.environ.copy()
    env["MA_OUT_DIR"] = out_dir

    # Timing tracking
    pipeline_start = time.time()
    timing = {
        "started_at": datetime.now().isoformat(),
        "target": target,
        "phases": {},
    }

    def measure_phase(phase_name: str):
        """Context manager-like helper to measure phase duration."""
        return {"name": phase_name, "start": time.time()}

    def end_phase(phase_info: dict, skipped: bool = False):
        """Record phase timing."""
        duration = time.time() - phase_info["start"]
        timing["phases"][phase_info["name"]] = {
            "duration_seconds": round(duration, 2),
            "skipped": skipped,
        }
        if not skipped:
            print(f"[pipeline] {phase_info['name']} took {duration:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # Phase 1: Discovery
    # -------------------------------------------------------------------------
    phase = measure_phase("discovery")
    if start_index <= PHASES.index("discovery"):
        print(f"[pipeline] Starting discovery for target '{target}' in '{out_dir}'...", flush=True)
        audit_path = write_audit_file(target_software_name=target, reflect=reflect_discovery)
        print(f"[pipeline] Discovery finished, wrote audit to '{audit_path}'.", flush=True)
        end_phase(phase)
    else:
        print(f"[pipeline] Skipping discovery (start_from='{start_from}')", flush=True)
        end_phase(phase, skipped=True)

    # -------------------------------------------------------------------------
    # Phase 2: Initial Planning
    # -------------------------------------------------------------------------
    phase = measure_phase("planning")
    if start_index <= PHASES.index("planning"):
        planning_script = os.path.join(PROJECT_ROOT, "agent_planning.py")
        planning_cmd = [
            sys.executable,
            planning_script,
            "--target",
            target,
            "--goal-profile",
            goal_profile,
            "--temperature",
            str(temperature),
        ]

        if performance_model_path and use_performance_model:
            planning_cmd += [
                "--performance-model",
                performance_model_path,
                "--use-performance-model",
            ]

        if model:
            planning_cmd += ["--model", model]

        if reflect_planning:
            planning_cmd.append("--reflect")

        if max_parameters is not None:
            planning_cmd += ["--max-parameters", str(max_parameters)]

        print(f"[pipeline] Starting planning for target '{target}'...", flush=True)
        subprocess.run(planning_cmd, check=True, env=env)
        print(f"[pipeline] Planning finished. Results written to '{out_dir}'.", flush=True)
        end_phase(phase)
    else:
        print(f"[pipeline] Skipping planning (start_from='{start_from}')", flush=True)
        end_phase(phase, skipped=True)

    # -------------------------------------------------------------------------
    # Phase 3: Retrieval (optional)
    # -------------------------------------------------------------------------
    phase = measure_phase("retrieval")
    if start_index <= PHASES.index("retrieval"):
        if run_retrieval:
            retrieval_script = os.path.join(PROJECT_ROOT, "agent_retrival.py")
            retrieval_cmd = [
                sys.executable,
                retrieval_script,
                "--target",
                target,
                "--goal-profile",
                goal_profile,
                "--temperature",
                str(temperature),
            ]

            print(f"[pipeline] Starting retrieval for target '{target}'...", flush=True)
            subprocess.run(retrieval_cmd, check=True, env=env)
            print(f"[pipeline] Retrieval finished. Results written to '{out_dir}'.", flush=True)
            end_phase(phase)
        else:
            print(f"[pipeline] Skipping retrieval (run_retrieval=False)", flush=True)
            end_phase(phase, skipped=True)
    else:
        print(f"[pipeline] Skipping retrieval (start_from='{start_from}')", flush=True)
        end_phase(phase, skipped=True)

    # -------------------------------------------------------------------------
    # Phase 4 & 5: Configuration + Execution (with Recovery Loop)
    # -------------------------------------------------------------------------
    phase = measure_phase("configuration_execution")
    def run_configuration_and_execution(
        optimization_context: Optional[Dict[str, Any]] = None,
        skip_configuration: bool = False,
    ) -> bool:
        """Run configuration and execution. Returns True if successful."""
        # Configuration agent (skip if start_from=execution)
        if not skip_configuration:
            configuration_script = os.path.join(PROJECT_ROOT, "agent_configuration.py")
            configuration_cmd = [
                sys.executable,
                configuration_script,
                "--temperature",
                str(temperature),
            ]

            if model:
                configuration_cmd += ["--model", model]

            if reflect_planning:
                configuration_cmd.append("--reflect")

            # Pass optimization context if available
            config_env = env.copy()
            if optimization_context:
                config_env["MA_OPTIMIZATION_CONTEXT"] = json.dumps(optimization_context)

            print(f"[pipeline] Starting configuration for target '{target}'...", flush=True)
            subprocess.run(configuration_cmd, check=True, env=config_env)
            print(f"[pipeline] Configuration finished. Results written to '{out_dir}'.", flush=True)
        else:
            print(f"[pipeline] Skipping configuration (start_from='execution')", flush=True)

        # Execution agent (includes recovery loop)
        execution_script = os.path.join(PROJECT_ROOT, "agent_execution.py")
        execution_cmd = [
            sys.executable,
            execution_script,
            "--temperature",
            str(temperature),
            "--max-debug-iterations",
            str(max_debug_iterations),
        ]

        if model:
            execution_cmd += ["--model", model]

        if not enable_iterative_debug:
            execution_cmd += ["--no-iterative-debug"]

        print(f"[pipeline] Starting execution for target '{target}'...", flush=True)
        try:
            subprocess.run(execution_cmd, check=True, env=env)
            print(f"[pipeline] Execution completed successfully.", flush=True)
            return True
        except subprocess.CalledProcessError as e:
            print(f"[pipeline] Execution failed with exit code {e.returncode}.", flush=True)
            return False

    # Initial run (skip configuration if start_from=execution)
    skip_config = start_index > PHASES.index("configuration")
    success = run_configuration_and_execution(skip_configuration=skip_config)
    end_phase(phase)

    if not success:
        print(f"[pipeline] Initial execution failed. Aborting.", flush=True)
        # Save timing before exit
        timing["total_duration_seconds"] = round(time.time() - pipeline_start, 2)
        timing["finished_at"] = datetime.now().isoformat()
        timing["success"] = False
        save_json(os.path.join(out_dir, "pipeline_timing.json"), timing)
        sys.exit(1)

    # -------------------------------------------------------------------------
    # Phase 6: Benchmarking (optional)
    # -------------------------------------------------------------------------
    if not run_benchmarks:
        print(f"[pipeline] Benchmarks disabled. Pipeline complete.", flush=True)
        # Save timing
        timing["total_duration_seconds"] = round(time.time() - pipeline_start, 2)
        timing["finished_at"] = datetime.now().isoformat()
        timing["success"] = True
        save_json(os.path.join(out_dir, "pipeline_timing.json"), timing)
        return

    phase = measure_phase("benchmarking")

    # Run initial benchmark after successful execution
    print(f"[pipeline] Running initial benchmarks...", flush=True)
    initial_metrics = run_benchmark(target, out_dir)

    if initial_metrics:
        print(f"[pipeline] Initial benchmark metrics: {initial_metrics}", flush=True)
        # Save initial benchmark results
        initial_benchmark_path = os.path.join(out_dir, "benchmark_initial.json")
        save_json(initial_benchmark_path, {
            "target": target,
            "metrics": initial_metrics,
            "iteration": 0,
        })
        print(f"[pipeline] Initial benchmark saved to '{initial_benchmark_path}'", flush=True)
    else:
        print(f"[pipeline] ERROR: No benchmark metrics collected.", flush=True)
        end_phase(phase)
        timing["total_duration_seconds"] = round(time.time() - pipeline_start, 2)
        timing["finished_at"] = datetime.now().isoformat()
        timing["success"] = False
        save_json(os.path.join(out_dir, "pipeline_timing.json"), timing)
        sys.exit(1)

    end_phase(phase)  # End benchmarking phase

    # -------------------------------------------------------------------------
    # Phase 7: Optimization Loop (optional)
    # -------------------------------------------------------------------------
    if not enable_optimization:
        print(f"[pipeline] Optimization disabled. Pipeline complete.", flush=True)
        # Save timing
        timing["total_duration_seconds"] = round(time.time() - pipeline_start, 2)
        timing["finished_at"] = datetime.now().isoformat()
        timing["success"] = True
        save_json(os.path.join(out_dir, "pipeline_timing.json"), timing)
        return

    phase = measure_phase("optimization")
    print(f"[pipeline] Starting lightweight optimization (max {max_optimization_iterations} iterations)...", flush=True)

    # Use the optimization agent
    optimization_script = os.path.join(PROJECT_ROOT, "agent_optimization.py")
    optimization_cmd = [
        sys.executable,
        optimization_script,
        "--max-iterations", str(max_optimization_iterations),
        "--convergence-threshold", str(convergence_threshold),
        "--convergence-patience", str(convergence_patience),
        "--temperature", str(temperature),
    ]

    if model:
        optimization_cmd += ["--model", model]

    subprocess.run(optimization_cmd, check=True, env=env)

    end_phase(phase)  # End optimization phase

    print(f"\n[pipeline] Optimization complete.", flush=True)

    # Save final timing
    timing["total_duration_seconds"] = round(time.time() - pipeline_start, 2)
    timing["finished_at"] = datetime.now().isoformat()
    timing["success"] = True
    save_json(os.path.join(out_dir, "pipeline_timing.json"), timing)
