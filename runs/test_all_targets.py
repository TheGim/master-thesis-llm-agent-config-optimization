#!/usr/bin/env python3
"""
Test script that runs all target software benchmarks sequentially.

Features:
- Stops on first error
- Saves progress to JSON (survives restarts)
- Skips already successful runs on restart
- Tracks: success/failure, last error, debug iterations needed
"""

import json
import subprocess
import sys
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

# All target software (non-performance variants)
# Format: (display_name, script_name, results_dir_name)
TARGETS = [
    ("nginx", "run_nginx.py", "nginx"),
    ("apache", "run_apache.py", "apache"),
    ("mysql-mariadb", "run_mysql.py", "mysql-mariadb"),
    ("postgresql", "run_postgresql.py", "postgresql"),
    ("7z", "run_7z.py", "7z"),
    ("lrzip", "run_lrzip.py", "lrzip"),
    ("x264", "run_x264.py", "x264"),
    ("libvpx", "run_libvpx.py", "libvpx"),
]

SCRIPT_DIR = Path(__file__).parent
STATE_FILE = SCRIPT_DIR / "test_all_state.json"


def load_state() -> Dict[str, Any]:
    """Load test state from JSON file."""
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    return {
        "runs": {},
        "started_at": None,
        "last_updated": None,
    }


def save_state(state: Dict[str, Any]) -> None:
    """Save test state to JSON file."""
    state["last_updated"] = datetime.now().isoformat()
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)
    print(f"[state] Saved to {STATE_FILE}")


def get_debug_iterations(results_dir: str) -> Optional[int]:
    """Extract debug iterations from execution result file."""
    result_file = SCRIPT_DIR / "results" / results_dir / "execution_result.json"
    if result_file.exists():
        try:
            with open(result_file) as f:
                data = json.load(f)
                return data.get("debug_iterations", data.get("iteration", None))
        except (json.JSONDecodeError, KeyError):
            pass
    return None


def run_target(target: str, script: str, results_dir: str) -> Dict[str, Any]:
    """
    Run a single target benchmark.

    Returns dict with: success, error, debug_iterations, duration_seconds
    """
    script_path = SCRIPT_DIR / script
    if not script_path.exists():
        return {
            "success": False,
            "error": f"Script not found: {script_path}",
            "debug_iterations": None,
            "duration_seconds": 0,
        }

    print(f"\n{'='*60}")
    print(f"[RUN] Starting target: {target}")
    print(f"[RUN] Script: {script_path}")
    print(f"{'='*60}\n")

    start_time = datetime.now()

    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(SCRIPT_DIR),
            capture_output=False,  # Show output in terminal
            text=True,
        )

        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        debug_iterations = get_debug_iterations(results_dir)

        if result.returncode == 0:
            return {
                "success": True,
                "error": None,
                "debug_iterations": debug_iterations,
                "duration_seconds": duration,
                "completed_at": end_time.isoformat(),
            }
        else:
            return {
                "success": False,
                "error": f"Exit code: {result.returncode}",
                "debug_iterations": debug_iterations,
                "duration_seconds": duration,
                "failed_at": end_time.isoformat(),
            }

    except Exception as e:
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        return {
            "success": False,
            "error": str(e),
            "debug_iterations": None,
            "duration_seconds": duration,
            "failed_at": end_time.isoformat(),
        }


def print_summary(state: Dict[str, Any]) -> None:
    """Print summary of all runs."""
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")

    runs = state.get("runs", {})
    successful = sum(1 for r in runs.values() if r.get("success"))
    failed = sum(1 for r in runs.values() if not r.get("success"))
    pending = len(TARGETS) - len(runs)

    print(f"Total targets: {len(TARGETS)}")
    print(f"Successful:    {successful}")
    print(f"Failed:        {failed}")
    print(f"Pending:       {pending}")
    print()

    for target, _, _ in TARGETS:
        run = runs.get(target)
        if run is None:
            status = "PENDING"
        elif run.get("success"):
            status = f"SUCCESS (debug_iter={run.get('debug_iterations', '?')}, {run.get('duration_seconds', 0):.1f}s)"
        else:
            status = f"FAILED: {run.get('error', 'Unknown error')}"
        print(f"  {target:15} {status}")

    print(f"{'='*60}\n")


def main():
    print(f"\n{'#'*60}")
    print("# TEST ALL TARGETS")
    print(f"# State file: {STATE_FILE}")
    print(f"{'#'*60}\n")

    state = load_state()

    if state.get("started_at") is None:
        state["started_at"] = datetime.now().isoformat()

    # Print current state
    print_summary(state)

    # Run each target
    for target, script, results_dir in TARGETS:
        # Skip already successful
        existing_run = state.get("runs", {}).get(target)
        if existing_run and existing_run.get("success"):
            print(f"[SKIP] {target} - already successful")
            continue

        # Run the target
        result = run_target(target, script, results_dir)

        # Save result immediately
        if "runs" not in state:
            state["runs"] = {}
        state["runs"][target] = result
        save_state(state)

        if result["success"]:
            print(f"\n[SUCCESS] {target} completed successfully")
            print(f"  Debug iterations: {result.get('debug_iterations', 'N/A')}")
            print(f"  Duration: {result.get('duration_seconds', 0):.1f}s")
        else:
            print(f"\n[FAILED] {target} failed!")
            print(f"  Error: {result.get('error')}")
            print(f"  Debug iterations: {result.get('debug_iterations', 'N/A')}")
            print(f"\n[STOP] Stopping on first error. Fix the issue and re-run.")
            print_summary(state)
            sys.exit(1)

    # All done
    print("\n[DONE] All targets completed successfully!")
    print_summary(state)


if __name__ == "__main__":
    main()
