#!/usr/bin/env python3
"""
Default Configuration Baseline Runner
======================================

This script benchmarks the default (unmodified) configuration of target software,
serving as the "base baseline" to compare against:
1. Default config (this script) - no optimization
2. Random sampling baseline - uninformed search
3. LLM agent - informed optimization

Usage:
    python runs/run_default_baseline.py --target nginx
    python runs/run_default_baseline.py --target postgresql
    python runs/run_default_baseline.py --target libvpx
    python runs/run_default_baseline.py --all
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.absolute()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =============================================================================
# Configuration
# =============================================================================

# Default deployment directories (with unmodified configs)
DEFAULT_DEPLOY_PATHS = {
    "nginx": PROJECT_ROOT / "runs" / "baseline_results" / "nginx" / "default_deploy",
    "postgresql": PROJECT_ROOT / "runs" / "baseline_results" / "postgresql" / "default_deploy",
    "libvpx": PROJECT_ROOT / "runs" / "baseline_results" / "libvpx" / "default_deploy",
}

# Metric patterns (higher is better)
METRIC_PRIORITY = [
    "throughput",
    "transactions_per_second",
    "requests_per_second",
    "fps",
    "encoding_fps",
    "score",
    "mb_per_second",
]


# =============================================================================
# Default Config Templates
# =============================================================================

NGINX_DEFAULT_CONFIG = """# nginx DEFAULT configuration (unmodified baseline)
# All parameters at their default values

user nginx;
worker_processes auto;

error_log /var/log/nginx/error.log notice;
pid /run/nginx.pid;

events {
    worker_connections 1024;
    multi_accept off;
}

http {
    include /etc/nginx/mime.types;
    default_type application/octet-stream;

    access_log /var/log/nginx/access.log;

    # Default values (nginx defaults)
    sendfile off;
    tcp_nopush off;
    tcp_nodelay on;

    # Default keepalive
    keepalive_timeout 65;

    # Default: no compression
    gzip off;

    include /etc/nginx/conf.d/*.conf;
}
"""

NGINX_DEFAULT_CONF = """server {
    listen 80;
    server_name localhost;

    location / {
        root /usr/share/nginx/html;
        index index.html index.htm;
    }

    error_page 500 502 503 504 /50x.html;
    location = /50x.html {
        root /usr/share/nginx/html;
    }
}
"""

NGINX_DOCKER_COMPOSE = """version: '3.8'

services:
  nginx:
    image: nginx:latest
    container_name: nginx_default_baseline
    ports:
      - "8081:80"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf:ro
      - ./default.conf:/etc/nginx/conf.d/default.conf:ro
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:80/"]
      interval: 5s
      timeout: 5s
      retries: 3
"""

POSTGRESQL_DEFAULT_CONFIG = """# PostgreSQL DEFAULT configuration (unmodified baseline)
# All parameters at their default values

# Connection settings
listen_addresses = '*'
port = 5432
max_connections = 100

# Default values (PostgreSQL defaults)
fsync = on
synchronous_commit = on
full_page_writes = on
track_activities = on
track_counts = on

# Default memory settings
shared_buffers = 128MB
temp_buffers = 8MB
work_mem = 4MB

# Required settings
logging_collector = off
log_destination = 'stderr'
"""

POSTGRESQL_DOCKER_COMPOSE = """version: '3.8'

services:
  postgres:
    image: postgres:16
    container_name: postgres_default_baseline
    ports:
      - "5432:5432"
    environment:
      POSTGRES_USER: benchmark
      POSTGRES_PASSWORD: benchmark
      POSTGRES_DB: benchdb
    volumes:
      - ./postgresql.conf:/etc/postgresql/postgresql.conf:ro
    command: postgres -c config_file=/etc/postgresql/postgresql.conf
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U benchmark -d benchdb"]
      interval: 5s
      timeout: 5s
      retries: 5
"""

LIBVPX_AGENT_CONFIG = {
    "meta": {
        "target": "libvpx",
        "mode": "default_baseline"
    },
    "deployment": {
        "mode": "local",
        "tool_type": "cli"
    },
    "parameters": [
        {"name": "--codec", "value": "vp9"},
        {"name": "--threads", "value": 0},  # auto
        {"name": "--cpu-used", "value": 0},  # best quality (default)
        {"name": "--end-usage", "value": "q"},  # constant quality
        {"name": "--cq-level", "value": 31},  # default CQ
    ],
    "config_files": []
}


# =============================================================================
# Setup Functions
# =============================================================================

def setup_nginx_default(deploy_dir: Path) -> bool:
    """Create default nginx deployment."""
    deploy_dir.mkdir(parents=True, exist_ok=True)
    deploy_subdir = deploy_dir / "deploy"
    deploy_subdir.mkdir(exist_ok=True)

    # Write config files
    (deploy_subdir / "nginx.conf").write_text(NGINX_DEFAULT_CONFIG)
    (deploy_subdir / "default.conf").write_text(NGINX_DEFAULT_CONF)
    (deploy_subdir / "docker-compose.yml").write_text(NGINX_DOCKER_COMPOSE)

    # Write agent_configuration.json
    agent_config = {
        "meta": {"target": "nginx", "mode": "default_baseline"},
        "deployment": {"mode": "docker-compose", "tool_type": "service"},
        "parameters": [],
        "config_files": [
            {"path": "nginx.conf", "type": "nginx", "content": NGINX_DEFAULT_CONFIG}
        ]
    }
    (deploy_dir / "agent_configuration.json").write_text(json.dumps(agent_config, indent=2))

    print(f"[default] Created nginx default deployment at {deploy_dir}")
    return True


def setup_postgresql_default(deploy_dir: Path) -> bool:
    """Create default PostgreSQL deployment."""
    deploy_dir.mkdir(parents=True, exist_ok=True)
    deploy_subdir = deploy_dir / "deploy"
    deploy_subdir.mkdir(exist_ok=True)

    # Write config files
    (deploy_subdir / "postgresql.conf").write_text(POSTGRESQL_DEFAULT_CONFIG)
    (deploy_subdir / "docker-compose.yml").write_text(POSTGRESQL_DOCKER_COMPOSE)

    # Write agent_configuration.json
    agent_config = {
        "meta": {"target": "postgresql", "mode": "default_baseline"},
        "deployment": {"mode": "docker-compose", "tool_type": "service"},
        "parameters": [],
        "config_files": [
            {"path": "postgresql.conf", "type": "postgresql", "content": POSTGRESQL_DEFAULT_CONFIG}
        ]
    }
    (deploy_dir / "agent_configuration.json").write_text(json.dumps(agent_config, indent=2))

    print(f"[default] Created PostgreSQL default deployment at {deploy_dir}")
    return True


def setup_libvpx_default(deploy_dir: Path) -> bool:
    """Create default libvpx deployment."""
    deploy_dir.mkdir(parents=True, exist_ok=True)

    # Write agent_configuration.json
    (deploy_dir / "agent_configuration.json").write_text(json.dumps(LIBVPX_AGENT_CONFIG, indent=2))

    print(f"[default] Created libvpx default deployment at {deploy_dir}")
    return True


# =============================================================================
# Service Management
# =============================================================================

def start_service(target: str, deploy_dir: Path) -> bool:
    """Start Docker service with default configuration."""
    if target == "libvpx":
        return True  # CLI tool, no service to start

    compose_dir = deploy_dir / "deploy"
    compose_file = compose_dir / "docker-compose.yml"

    if not compose_file.exists():
        print(f"[default] docker-compose.yml not found: {compose_file}")
        return False

    print(f"[default] Starting {target} service...")

    # Stop any existing container first
    subprocess.run(
        ["docker-compose", "-f", "docker-compose.yml", "down", "-v"],
        capture_output=True,
        cwd=str(compose_dir),
    )

    # Start fresh
    result = subprocess.run(
        ["docker-compose", "-f", "docker-compose.yml", "up", "-d"],
        capture_output=True,
        text=True,
        cwd=str(compose_dir),
    )

    if result.returncode != 0:
        print(f"[default] Failed to start service: {result.stderr}")
        return False

    # Wait for service to be healthy
    print("[default] Waiting for service to be ready...")
    for attempt in range(30):
        result = subprocess.run(
            ["docker-compose", "-f", "docker-compose.yml", "ps"],
            capture_output=True,
            text=True,
            cwd=str(compose_dir),
        )
        output_lower = result.stdout.lower()
        if "healthy" in output_lower or "(running)" in output_lower or " up " in output_lower:
            print("[default] Service is ready")
            return True
        time.sleep(2)

    print("[default] Service did not become ready in time")
    return False


def stop_service(target: str, deploy_dir: Path) -> None:
    """Stop Docker service."""
    if target == "libvpx":
        return  # CLI tool, no service

    compose_dir = deploy_dir / "deploy"
    subprocess.run(
        ["docker-compose", "-f", "docker-compose.yml", "down"],
        capture_output=True,
        cwd=str(compose_dir),
    )
    print(f"[default] Stopped {target} service")


# =============================================================================
# Benchmarking
# =============================================================================

def run_benchmark(target: str, deploy_dir: Path) -> Dict[str, float]:
    """Run benchmark for the target software."""
    print(f"[default] Running benchmark for {target}...")

    try:
        if target == "nginx":
            from benchmarks.benchmark_nginx import NginxBenchmark
            benchmark = NginxBenchmark(deploy_dir)
        elif target == "postgresql":
            from benchmarks.benchmark_postgresql import PostgreSQLBenchmark
            benchmark = PostgreSQLBenchmark(deploy_dir)
        elif target == "libvpx":
            from benchmarks.benchmark_libvpx import LibvpxBenchmark
            benchmark = LibvpxBenchmark(deploy_dir)
        else:
            print(f"[default] Unknown target: {target}")
            return {}

        results = benchmark.execute()

        if not results:
            print(f"[default] Benchmark returned no results")
            return {}

        metrics = {}
        for result in results:
            if result.success:
                for key, value in result.metrics.items():
                    if isinstance(value, (int, float)):
                        metrics[f"{result.name}_{key}"] = value

        if not metrics:
            print(f"[default] No successful benchmark results")

        return metrics

    except Exception as e:
        import traceback
        print(f"[default] Benchmark error: {e}")
        traceback.print_exc()
        return {}


def get_primary_metric(metrics: Dict[str, float]) -> float:
    """Extract primary metric from benchmark results (higher is better)."""
    for pattern in METRIC_PRIORITY:
        for key, value in metrics.items():
            if pattern in key.lower():
                return value
    if metrics:
        return list(metrics.values())[0]
    return 0.0


# =============================================================================
# Main
# =============================================================================

def run_default_baseline(target: str, results_dir: Path) -> Dict[str, Any]:
    """
    Run default configuration baseline benchmark.

    Args:
        target: Target software (nginx, postgresql, libvpx)
        results_dir: Directory to save results

    Returns:
        Dict with benchmark results
    """
    print(f"\n{'='*60}")
    print(f"[default] DEFAULT CONFIGURATION BASELINE: {target}")
    print(f"[default] Results directory: {results_dir}")
    print(f"{'='*60}\n")

    start_time = time.time()

    # Get or create deploy directory
    deploy_dir = DEFAULT_DEPLOY_PATHS.get(target)
    if not deploy_dir:
        print(f"[default] Unknown target: {target}")
        return {"success": False, "error": f"Unknown target: {target}"}

    # Setup default deployment if needed
    if not deploy_dir.exists() or not (deploy_dir / "agent_configuration.json").exists():
        print(f"[default] Setting up default deployment for {target}...")
        if target == "nginx":
            setup_nginx_default(deploy_dir)
        elif target == "postgresql":
            setup_postgresql_default(deploy_dir)
        elif target == "libvpx":
            setup_libvpx_default(deploy_dir)

    # Start service
    if not start_service(target, deploy_dir):
        return {"success": False, "error": "Failed to start service"}

    # Run benchmark
    metrics = run_benchmark(target, deploy_dir)

    # Stop service
    stop_service(target, deploy_dir)

    total_duration = time.time() - start_time

    if not metrics:
        result = {
            "success": False,
            "error": "Benchmark failed",
            "target": target,
            "timestamp": datetime.now().isoformat(),
            "duration_seconds": total_duration,
        }
    else:
        primary_metric = get_primary_metric(metrics)
        result = {
            "success": True,
            "target": target,
            "mode": "default_baseline",
            "timestamp": datetime.now().isoformat(),
            "duration_seconds": round(total_duration, 2),
            "primary_metric": primary_metric,
            "metrics": metrics,
            "configuration": "default (unmodified)",
            "description": "Baseline benchmark with default software configuration - no optimization applied"
        }

    # Save results
    results_dir.mkdir(parents=True, exist_ok=True)
    results_path = results_dir / "default_baseline_results.json"
    with open(results_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{'='*60}")
    print(f"[default] DEFAULT BASELINE COMPLETE")
    print(f"[default] Duration: {total_duration/60:.1f} minutes")
    if result["success"]:
        print(f"[default] Primary metric: {result['primary_metric']:.2f}")
    else:
        print(f"[default] Error: {result.get('error', 'Unknown')}")
    print(f"[default] Results saved to: {results_path}")
    print(f"{'='*60}\n")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Run default configuration baseline benchmark"
    )
    parser.add_argument(
        "--target",
        type=str,
        choices=["nginx", "postgresql", "libvpx"],
        help="Target software to benchmark",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run baseline for all targets",
    )

    args = parser.parse_args()

    if not args.target and not args.all:
        parser.error("Either --target or --all must be specified")

    targets = ["nginx", "postgresql", "libvpx"] if args.all else [args.target]

    all_results = {}

    for target in targets:
        # Create output directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_dir = PROJECT_ROOT / "runs" / "baseline_results" / target / f"default_{timestamp}"

        try:
            result = run_default_baseline(target, results_dir)
            all_results[target] = result
        except Exception as e:
            print(f"[default] Error running baseline for {target}: {e}")
            import traceback
            traceback.print_exc()
            all_results[target] = {"success": False, "error": str(e)}

    # Print summary
    print("\n" + "="*60)
    print("DEFAULT BASELINE SUMMARY")
    print("="*60)
    for target, result in all_results.items():
        if result.get("success"):
            print(f"  {target}: {result['primary_metric']:.2f}")
        else:
            print(f"  {target}: FAILED - {result.get('error', 'Unknown')}")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
