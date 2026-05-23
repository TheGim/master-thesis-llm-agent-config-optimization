#!/usr/bin/env python3
"""
Baseline Tests Runner
=====================

Runs traditional random sampling for all target software to create baseline
reference values for comparison with agent-based optimization.

This script:
1. Uses existing deployments from full runs (or creates them)
2. Runs random sampling for a specified time
3. Saves all results for later analysis

Usage:
    # Run baseline for all targets with 60 minute time limit each
    python runs/run_baseline_tests.py --time-limit 60

    # Run baseline for specific target
    python runs/run_baseline_tests.py --target nginx --time-limit 30

    # Use existing deployment from a previous run
    python runs/run_baseline_tests.py --target nginx --time-limit 30 \
        --source-dir runs/test_results/nginx/run_01_full_no_pm
"""

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.absolute()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run_random_sampling import run_random_sampling, PERFORMANCE_MODEL_PATHS

# =============================================================================
# Configuration
# =============================================================================

# Default targets for baseline testing
DEFAULT_TARGETS = ["nginx", "postgresql", "mysql-mariadb"]

# Alternative target set (for video encoding)
VIDEO_TARGETS = ["libvpx", "x264"]

# Where to find existing full runs
TEST_RESULTS_DIR = PROJECT_ROOT / "runs" / "test_results"

# Where to save baseline results
BASELINE_RESULTS_DIR = PROJECT_ROOT / "runs" / "baseline_results"


# =============================================================================
# Deployment Management
# =============================================================================

def find_existing_deployment(target: str) -> Optional[Path]:
    """Find an existing deployment for the target from test results."""
    target_dir = TEST_RESULTS_DIR / target

    if not target_dir.exists():
        return None

    # Look for full runs first, then modified runs
    for pattern in ["run_*_full_*", "run_*_mod_*"]:
        runs = sorted(target_dir.glob(pattern))
        for run_dir in runs:
            # Check if deployment exists and has necessary files
            deploy_dir = run_dir / "deploy"
            config_file = run_dir / "agent_configuration.json"

            if deploy_dir.exists() and config_file.exists():
                compose_file = deploy_dir / "docker-compose.yml"
                if compose_file.exists():
                    print(f"[baseline] Found existing deployment: {run_dir}")
                    return run_dir

    return None


def copy_deployment(source_dir: Path, target_dir: Path) -> bool:
    """Copy deployment files from source to target directory."""
    try:
        # Create target directory
        target_dir.mkdir(parents=True, exist_ok=True)

        # Copy agent_configuration.json
        config_src = source_dir / "agent_configuration.json"
        if config_src.exists():
            shutil.copy(config_src, target_dir / "agent_configuration.json")

        # Copy deploy directory
        deploy_src = source_dir / "deploy"
        if deploy_src.exists():
            deploy_dst = target_dir / "deploy"
            if deploy_dst.exists():
                shutil.rmtree(deploy_dst)
            shutil.copytree(deploy_src, deploy_dst)

        # Copy agent_discovery_audit.json if exists
        audit_src = source_dir / "agent_discovery_audit.json"
        if audit_src.exists():
            shutil.copy(audit_src, target_dir / "agent_discovery_audit.json")

        print(f"[baseline] Copied deployment from {source_dir}")
        return True

    except Exception as e:
        print(f"[baseline] Error copying deployment: {e}")
        return False


# =============================================================================
# Baseline Test Runner
# =============================================================================

def run_baseline_test(
    target: str,
    time_limit_minutes: int,
    source_dir: Optional[Path] = None,
    numeric_strategy: str = "random",
    seed: Optional[int] = None,
) -> Dict:
    """
    Run baseline random sampling test for a target.

    Args:
        target: Target software (nginx, postgresql, etc.)
        time_limit_minutes: Maximum runtime in minutes
        source_dir: Optional source directory with existing deployment
        numeric_strategy: Strategy for numeric parameters
        seed: Random seed for reproducibility

    Returns:
        Dict with test results and metadata
    """
    print(f"\n{'#'*60}")
    print(f"# BASELINE TEST: {target.upper()}")
    print(f"# Time limit: {time_limit_minutes} minutes")
    print(f"{'#'*60}\n")

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = BASELINE_RESULTS_DIR / target / f"baseline_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Find or use existing deployment
    deployment_source = source_dir
    if not deployment_source:
        deployment_source = find_existing_deployment(target)

    if not deployment_source:
        print(f"[baseline] ERROR: No existing deployment found for {target}")
        print(f"[baseline] Please run a full test first or specify --source-dir")
        return {
            "target": target,
            "success": False,
            "error": "No deployment found",
        }

    # Copy deployment
    if not copy_deployment(deployment_source, out_dir):
        return {
            "target": target,
            "success": False,
            "error": "Failed to copy deployment",
        }

    # Save test metadata
    test_meta = {
        "target": target,
        "time_limit_minutes": time_limit_minutes,
        "numeric_strategy": numeric_strategy,
        "seed": seed,
        "deployment_source": str(deployment_source),
        "output_dir": str(out_dir),
        "started_at": datetime.now().isoformat(),
    }
    with open(out_dir / "test_meta.json", "w") as f:
        json.dump(test_meta, f, indent=2)

    # Run random sampling
    try:
        result = run_random_sampling(
            target=target,
            time_limit_minutes=time_limit_minutes,
            out_dir=out_dir,
            numeric_strategy=numeric_strategy,
            seed=seed,
        )

        test_meta["success"] = True
        test_meta["completed_at"] = datetime.now().isoformat()
        test_meta["total_iterations"] = result.total_iterations
        test_meta["successful_iterations"] = result.successful_iterations
        test_meta["best_iteration"] = result.best_iteration
        test_meta["best_primary_metric"] = result.best_primary_metric

    except Exception as e:
        print(f"[baseline] Error running sampling: {e}")
        import traceback
        traceback.print_exc()

        test_meta["success"] = False
        test_meta["error"] = str(e)
        test_meta["completed_at"] = datetime.now().isoformat()

    # Update metadata
    with open(out_dir / "test_meta.json", "w") as f:
        json.dump(test_meta, f, indent=2)

    return test_meta


def run_all_baseline_tests(
    targets: List[str],
    time_limit_minutes: int,
    numeric_strategy: str = "random",
    seed: Optional[int] = None,
) -> List[Dict]:
    """Run baseline tests for all targets."""
    results = []

    total_start = time.time()

    for i, target in enumerate(targets):
        print(f"\n[baseline] Running test {i+1}/{len(targets)}: {target}")

        result = run_baseline_test(
            target=target,
            time_limit_minutes=time_limit_minutes,
            numeric_strategy=numeric_strategy,
            seed=seed,
        )
        results.append(result)

    total_duration = time.time() - total_start

    # Print summary
    print(f"\n{'='*60}")
    print(f"BASELINE TESTS COMPLETE")
    print(f"{'='*60}")
    print(f"Total duration: {total_duration/60:.1f} minutes")
    print()

    for result in results:
        target = result.get("target", "unknown")
        success = result.get("success", False)
        status = "PASS" if success else "FAIL"

        if success:
            iterations = result.get("successful_iterations", 0)
            best_metric = result.get("best_primary_metric", 0)
            print(f"  {target}: {status} - {iterations} iterations, best={best_metric:.2f}")
        else:
            error = result.get("error", "Unknown error")
            print(f"  {target}: {status} - {error}")

    print()

    # Save summary
    summary_path = BASELINE_RESULTS_DIR / f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(summary_path, "w") as f:
        json.dump({
            "targets": targets,
            "time_limit_minutes": time_limit_minutes,
            "numeric_strategy": numeric_strategy,
            "seed": seed,
            "total_duration_seconds": total_duration,
            "results": results,
        }, f, indent=2)

    print(f"Summary saved to: {summary_path}")

    return results


# =============================================================================
# Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Run baseline random sampling tests for comparison with agent-based optimization"
    )
    parser.add_argument(
        "--target",
        type=str,
        choices=["nginx", "postgresql", "mysql-mariadb", "libvpx"],
        help="Target software (or use --all for all targets)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run baseline for all default targets (nginx, postgresql, mysql-mariadb)",
    )
    parser.add_argument(
        "--time-limit",
        type=int,
        required=True,
        help="Time limit in minutes per target",
    )
    parser.add_argument(
        "--numeric-strategy",
        type=str,
        choices=["random", "boundary", "values"],
        default="random",
        help="Sampling strategy for numeric parameters (default: random)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--source-dir",
        type=str,
        default=None,
        help="Source directory with existing deployment (for single target)",
    )

    args = parser.parse_args()

    if not args.target and not args.all:
        parser.error("Either --target or --all must be specified")

    if args.all:
        targets = DEFAULT_TARGETS
        run_all_baseline_tests(
            targets=targets,
            time_limit_minutes=args.time_limit,
            numeric_strategy=args.numeric_strategy,
            seed=args.seed,
        )
    else:
        source_dir = Path(args.source_dir) if args.source_dir else None
        run_baseline_test(
            target=args.target,
            time_limit_minutes=args.time_limit,
            source_dir=source_dir,
            numeric_strategy=args.numeric_strategy,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
