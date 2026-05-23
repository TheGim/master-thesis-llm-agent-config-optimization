"""
Benchmark suite for PostgreSQL database.

Based on: "Performance Evolution of Configurable Software Systems: An Empirical Study"
         - Empirical Software Engineering, 2023

Reference paper methodology:
- PostgreSQL with 18 tunable configuration parameters
- PolePosition SQL benchmark for mixed workloads
- Key parameters: shared_buffers, work_mem, synchronous_commit, checkpoint settings
- Performance measured via transaction throughput

Benchmark approach (using pgbench as PolePosition alternative):
1. Prerequisites:
   - PostgreSQL must be running and accessible
   - pgbench tool required (comes with PostgreSQL)

2. Test configuration:
   - TPC-B-like workload (mixed SELECT, INSERT, UPDATE)
   - Duration: 60 seconds per iteration
   - Threads: matches system CPU cores
   - Scale factor: 100 (approximately 10MB of data)
   - Iterations: 5 for statistical validity

3. Metrics collected:
   - transactions_per_second: Primary metric (higher is better)
   - latency_avg_ms: Average transaction latency
   - latency_stddev_ms: Standard deviation of latency
   - connections: Number of concurrent connections

4. Execution flow:
   a) Verify PostgreSQL is responding (pg_isready)
   b) Detect pgbench availability
   c) Initialize pgbench test database
   d) Run 5 iterations of TPC-B benchmark
   e) Parse pgbench output to extract metrics
   f) Calculate averages and aggregate results

5. pgbench command:
   pgbench -h 127.0.0.1 -p 5432 -U postgres -c 4 -j 4 -T 60 benchdb

Install dependencies:
  Debian/Ubuntu: sudo apt-get install postgresql-client
  Fedora/RHEL:   sudo dnf install postgresql
  Arch Linux:    sudo pacman -S postgresql
"""

import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional, Tuple

from .base import BenchmarkResult, BenchmarkRunner


class PostgreSQLBenchmark(BenchmarkRunner):
    """PostgreSQL database throughput benchmarks using pgbench."""

    # Test configuration
    NUM_ITERATIONS = 5
    BENCHMARK_DURATION = 60  # seconds per iteration
    SCALE_FACTOR = 100  # pgbench scale factor (approx 10MB per scale)

    def __init__(self, results_dir: Path = None):
        super().__init__("postgresql", results_dir)
        self.port = 5432
        self.host = "127.0.0.1"
        self.user = "postgres"
        self.password = ""
        self.database = "benchdb"
        self.threads = os.cpu_count() or 4
        self.clients = self.threads  # Number of concurrent clients
        self.temp_dir: Optional[Path] = None
        self.container_name: Optional[str] = None
        self.use_docker = False
        self._load_config()

    def _load_config(self) -> None:
        """Load PostgreSQL configuration from agent_configuration.json or docker-compose.yml."""
        if not self.results_dir:
            return

        # First try agent_configuration.json
        config_path = self.results_dir / "agent_configuration.json"
        compose_path = self.results_dir / "deploy" / "docker-compose.yml"

        compose_content = None

        if config_path.exists():
            try:
                with open(config_path) as f:
                    config = json.load(f)

                for cf in config.get("config_files", []):
                    content = cf.get("content", "")
                    path = cf.get("path", "")

                    if "docker-compose" in path:
                        compose_content = content
                        break
            except Exception as e:
                print(f"[benchmark] Could not read config: {e}", flush=True)

        # Also try reading docker-compose.yml directly
        if not compose_content and compose_path.exists():
            try:
                with open(compose_path) as f:
                    compose_content = f.read()
            except Exception as e:
                print(f"[benchmark] Could not read docker-compose.yml: {e}", flush=True)

        if compose_content:
            self._parse_docker_compose(compose_content)

    def _parse_docker_compose(self, content: str) -> None:
        """Parse docker-compose.yml to extract PostgreSQL configuration."""
        self.use_docker = True

        # Get port mapping
        port_match = re.search(r'["\']?(\d+):5432["\']?', content)
        if port_match:
            self.port = int(port_match.group(1))
            print(f"[benchmark] Detected PostgreSQL port {self.port} from docker-compose", flush=True)

        # Get explicit container name
        name_match = re.search(r'container_name:\s*["\']?(\S+)["\']?', content)
        if name_match:
            self.container_name = name_match.group(1).strip('"\'')
            print(f"[benchmark] Detected container: {self.container_name}", flush=True)
        else:
            # Infer container name from service name
            service_match = re.search(r'services:\s*\n\s+(\w+):', content)
            if service_match:
                service_name = service_match.group(1)
                self.container_name = service_name
                print(f"[benchmark] Inferred service name: {service_name}", flush=True)

        # Get password (support various env var formats, skip commented lines)
        pass_patterns = [
            r'^[^#\n]*POSTGRES_PASSWORD[=:]\s*["\']?([^"\'\s\n]+)',
            r'^[^#\n]*POSTGRESQL_PASSWORD[=:]\s*["\']?([^"\'\s\n]+)',
        ]
        for pattern in pass_patterns:
            pass_match = re.search(pattern, content, re.MULTILINE)
            if pass_match:
                self.password = pass_match.group(1).strip('"\'')
                print("[benchmark] Found PostgreSQL password in config", flush=True)
                break

        # Get user if specified (skip commented lines)
        user_patterns = [
            r'^[^#\n]*POSTGRES_USER[=:]\s*["\']?([^"\'\s\n]+)',
            r'^[^#\n]*POSTGRESQL_USER[=:]\s*["\']?([^"\'\s\n]+)',
        ]
        for pattern in user_patterns:
            user_match = re.search(pattern, content, re.MULTILINE)
            if user_match:
                self.user = user_match.group(1).strip('"\'')
                print(f"[benchmark] Found PostgreSQL user: {self.user}", flush=True)
                break

        # Check for trust auth (no password needed, skip commented lines)
        if re.search(r'^[^#\n]*POSTGRES_HOST_AUTH_METHOD[=:]\s*["\']?trust', content, re.MULTILINE):
            self.password = ""
            print("[benchmark] Trust auth enabled, no password needed", flush=True)

    def setup(self) -> bool:
        """Verify PostgreSQL is running and pgbench is available."""
        print(f"[benchmark] Setting up PostgreSQL benchmark...", flush=True)
        print(f"[benchmark]   Host: {self.host}:{self.port}", flush=True)
        print(f"[benchmark]   User: {self.user}", flush=True)
        print(f"[benchmark]   Clients: {self.clients}", flush=True)
        print(f"[benchmark]   Use Docker: {self.use_docker}", flush=True)

        # If using Docker, find the actual container name
        if self.use_docker:
            self._find_docker_container()

        # Check if PostgreSQL is responding
        if not self._check_postgres_connection():
            print("[benchmark] PostgreSQL is not responding", flush=True)
            return False

        print("[benchmark] PostgreSQL is running", flush=True)

        # Check for pgbench - location depends on deployment mode
        if self.use_docker and self.container_name:
            # Check inside the container
            pgbench_check = self.run_command(f"docker exec {self.container_name} which pgbench")
            if pgbench_check.returncode != 0:
                print("[benchmark] pgbench not found in container. This shouldn't happen with official postgres image.", flush=True)
                return False
            print("[benchmark] pgbench is available (in container)", flush=True)
        else:
            # Check on the host for bare-metal
            pgbench_check = self.run_command("which pgbench")
            if pgbench_check.returncode != 0:
                print("[benchmark] pgbench not found. Install with: apt-get install postgresql-client-16", flush=True)
                return False
            print("[benchmark] pgbench is available (on host)", flush=True)

        # Create temp directory
        self.temp_dir = Path(tempfile.mkdtemp(prefix="postgres_benchmark_"))
        print(f"[benchmark] Temp directory: {self.temp_dir}", flush=True)

        # Prepare test database
        if not self._prepare_database():
            print("[benchmark] Failed to prepare test database", flush=True)
            return False

        print("[benchmark] Test database prepared", flush=True)
        return True

    def _find_docker_container(self) -> None:
        """Find the actual Docker container name for PostgreSQL."""
        if not self.container_name:
            return

        # Check if the exact name exists
        result = self.run_command(f"docker ps --format '{{{{.Names}}}}' | grep -E '^{self.container_name}$'")
        if result.returncode == 0 and result.stdout.strip():
            self.container_name = result.stdout.strip()
            print(f"[benchmark] Found container: {self.container_name}", flush=True)
            return

        # Try common Docker Compose naming patterns
        patterns = [
            f"{self.container_name}",
            f"deploy[-_]{self.container_name}[-_]1",
            f".*[-_]{self.container_name}[-_]1",
            f"{self.container_name}[-_]1",
        ]

        result = self.run_command("docker ps --format '{{.Names}}'")
        if result.returncode == 0:
            containers = result.stdout.strip().split('\n')
            for container in containers:
                for pattern in patterns:
                    if re.match(pattern, container):
                        self.container_name = container
                        print(f"[benchmark] Found container: {self.container_name}", flush=True)
                        return

            # Try to find any PostgreSQL container
            for container in containers:
                if 'postgres' in container.lower() or 'postgresql' in container.lower():
                    self.container_name = container
                    print(f"[benchmark] Found PostgreSQL container: {self.container_name}", flush=True)
                    return

        print(f"[benchmark] Could not find container, will try direct connection", flush=True)
        self.container_name = None

    def _check_postgres_connection(self, max_retries: int = 30, retry_interval: int = 2) -> bool:
        """Check if PostgreSQL is responding, trying multiple connection methods."""
        connection_methods = []

        # Build list of connection methods to try
        if self.use_docker and self.container_name:
            # Docker exec with pg_isready
            connection_methods.append({
                'type': 'docker_exec_pg_isready',
                'cmd': f"docker exec {self.container_name} pg_isready -U {self.user} 2>/dev/null"
            })

        # Direct connection with pg_isready
        connection_methods.append({
            'type': 'direct_pg_isready',
            'cmd': f"pg_isready -h {self.host} -p {self.port} -U {self.user} 2>/dev/null"
        })

        # Retry loop - wait for PostgreSQL to be ready
        print(f"[benchmark] Waiting for PostgreSQL to be ready (max {max_retries * retry_interval}s)...", flush=True)

        for attempt in range(max_retries):
            for method in connection_methods:
                result = self.run_command(method['cmd'], timeout=10)
                if result.returncode == 0 or 'accepting connections' in result.stdout.lower():
                    print(f"[benchmark] Connected via {method['type']}", flush=True)
                    return True

            if attempt < max_retries - 1:
                if attempt == 0:
                    print(f"[benchmark] PostgreSQL not ready, waiting...", flush=True)
                time.sleep(retry_interval)

        # Print diagnostic info
        print("[benchmark] All connection methods failed. Diagnostics:", flush=True)
        if self.container_name:
            diag = self.run_command(f"docker logs {self.container_name} 2>&1 | tail -20")
            if diag.stdout:
                print(f"[benchmark] Container logs:\n{diag.stdout[:500]}", flush=True)

        return False

    def _get_psql_env(self) -> Dict[str, str]:
        """Get environment variables for psql command."""
        env = os.environ.copy()
        if self.password:
            env['PGPASSWORD'] = self.password
        return env

    def _run_psql_command(self, sql: str, database: str = "postgres") -> Any:
        """Execute a PostgreSQL command using psql.

        Args:
            sql: SQL command to execute
            database: Database to connect to (default: postgres for admin commands)
        """
        if self.use_docker and self.container_name:
            cmd = f"docker exec"
            if self.password:
                cmd += f" -e PGPASSWORD='{self.password}'"
            cmd += f" {self.container_name} psql -U {self.user} -d {database} -c \"{sql}\""
        else:
            cmd = f"psql -h {self.host} -p {self.port} -U {self.user} -d {database} -c \"{sql}\""

        return self.run_command(cmd, timeout=30, env=self._get_psql_env())

    def _prepare_database(self) -> bool:
        """Create test database and initialize pgbench tables."""
        # Create database if not exists
        result = self._run_psql_command(f"SELECT 1 FROM pg_database WHERE datname = '{self.database}';")
        if self.database not in result.stdout:
            result = self._run_psql_command(f"CREATE DATABASE {self.database};")
            if result.returncode != 0 and 'already exists' not in result.stderr:
                print(f"[benchmark] Failed to create database: {result.stderr}", flush=True)
                return False

        # Initialize pgbench tables
        print(f"[benchmark] Initializing pgbench tables (scale={self.SCALE_FACTOR})...", flush=True)
        cmd = self._build_pgbench_init_cmd()

        result = self.run_command(cmd, timeout=300, env=self._get_psql_env())
        if result.returncode != 0:
            # Check if tables already exist (that's fine)
            if 'already exists' not in result.stderr:
                print(f"[benchmark] pgbench init failed: {result.stderr}", flush=True)
                return False

        return True

    def _build_pgbench_init_cmd(self) -> str:
        """Build pgbench initialization command."""
        if self.use_docker and self.container_name:
            # Run pgbench inside the container
            cmd = f"docker exec"
            if self.password:
                cmd += f" -e PGPASSWORD='{self.password}'"
            cmd += (
                f" {self.container_name} pgbench -i "
                f"-U {self.user} "
                f"-s {self.SCALE_FACTOR} "
                f"{self.database}"
            )
        else:
            cmd = (
                f"pgbench -i "
                f"-h {self.host} "
                f"-p {self.port} "
                f"-U {self.user} "
                f"-s {self.SCALE_FACTOR} "
                f"{self.database}"
            )
        return cmd

    def _build_pgbench_cmd(self) -> str:
        """Build pgbench benchmark command."""
        if self.use_docker and self.container_name:
            # Run pgbench inside the container
            cmd = f"docker exec"
            if self.password:
                cmd += f" -e PGPASSWORD='{self.password}'"
            cmd += (
                f" {self.container_name} pgbench "
                f"-U {self.user} "
                f"-c {self.clients} "
                f"-j {self.threads} "
                f"-T {self.BENCHMARK_DURATION} "
                f"-r "  # Report per-statement latencies
                f"{self.database}"
            )
        else:
            cmd = (
                f"pgbench "
                f"-h {self.host} "
                f"-p {self.port} "
                f"-U {self.user} "
                f"-c {self.clients} "
                f"-j {self.threads} "
                f"-T {self.BENCHMARK_DURATION} "
                f"-r "  # Report per-statement latencies
                f"{self.database}"
            )
        return cmd

    def run_benchmarks(self) -> List[BenchmarkResult]:
        """Run PostgreSQL benchmarks."""
        results = []

        # Main throughput benchmark (TPC-B-like)
        throughput_result = self._run_tpcb_benchmark()
        results.append(throughput_result)

        return results

    def _run_tpcb_benchmark(self) -> BenchmarkResult:
        """
        Run TPC-B-like benchmark with multiple iterations.

        Measures:
        - transactions_per_second: Primary metric (higher is better)
        - latency_avg_ms: Average transaction latency
        - latency_stddev_ms: Standard deviation of latency
        """
        print(f"[benchmark] Running TPC-B benchmark ({self.NUM_ITERATIONS} iterations)...", flush=True)
        print(f"[benchmark]   Duration: {self.BENCHMARK_DURATION}s per iteration", flush=True)
        print(f"[benchmark]   Clients: {self.clients}", flush=True)
        print(f"[benchmark]   Scale factor: {self.SCALE_FACTOR}", flush=True)

        all_metrics = []
        errors = []

        for i in range(self.NUM_ITERATIONS):
            print(f"[benchmark]   Iteration {i+1}/{self.NUM_ITERATIONS}...", flush=True)

            metrics, error = self._run_pgbench_iteration()

            if metrics:
                all_metrics.append(metrics)
                tps = metrics.get('transactions_per_second', 0)
                lat = metrics.get('latency_avg_ms', 0)
                print(f"[benchmark]     {tps:.0f} TPS, {lat:.2f}ms latency", flush=True)
            else:
                errors.append(f"Iteration {i+1}: {error}")
                print(f"[benchmark]     FAILED: {error}", flush=True)

            # Brief pause between iterations
            time.sleep(2)

        if not all_metrics:
            return BenchmarkResult(
                name="tpcb_like",
                target=self.target,
                success=False,
                duration_seconds=0.0,
                error="; ".join(errors),
                metrics={}
            )

        # Aggregate metrics across iterations
        metrics = self._aggregate_metrics(all_metrics, errors)

        print(f"[benchmark] TPC-B benchmark complete:", flush=True)
        print(f"[benchmark]   Avg TPS: {metrics['transactions_per_second']:.0f}", flush=True)
        print(f"[benchmark]   Avg latency: {metrics['latency_avg_ms']:.2f}ms", flush=True)

        return BenchmarkResult(
            name="tpcb_like",
            target=self.target,
            success=True,
            duration_seconds=self.BENCHMARK_DURATION * len(all_metrics),
            metrics=metrics,
            error="; ".join(errors) if errors else None
        )

    def _run_pgbench_iteration(self) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Run a single pgbench iteration and parse results."""
        cmd = self._build_pgbench_cmd()

        result = self.run_command(cmd, timeout=self.BENCHMARK_DURATION + 60, env=self._get_psql_env())

        if result.returncode != 0:
            return None, result.stderr or "pgbench failed"

        return self._parse_pgbench_output(result.stdout + result.stderr)

    def _parse_pgbench_output(self, output: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """
        Parse pgbench output to extract metrics.

        Example pgbench output:
        transaction type: <builtin: TPC-B (sort of)>
        scaling factor: 100
        query mode: simple
        number of clients: 4
        number of threads: 4
        duration: 60 s
        number of transactions actually processed: 145678
        latency average = 1.644 ms
        latency stddev = 0.891 ms
        initial connection time = 12.345 ms
        tps = 2427.966 (without initial connection time)
        """
        try:
            metrics = {}

            # Extract transactions per second
            tps_match = re.search(r'tps\s*=\s*([\d.]+)', output)
            if tps_match:
                metrics['transactions_per_second'] = float(tps_match.group(1))
            else:
                return None, "Could not parse TPS from pgbench output"

            # Extract total transactions
            trans_match = re.search(r'number of transactions actually processed:\s*(\d+)', output)
            if trans_match:
                metrics['total_transactions'] = int(trans_match.group(1))

            # Extract latency metrics
            lat_avg_match = re.search(r'latency average\s*=\s*([\d.]+)\s*ms', output)
            if lat_avg_match:
                metrics['latency_avg_ms'] = float(lat_avg_match.group(1))

            lat_std_match = re.search(r'latency stddev\s*=\s*([\d.]+)\s*ms', output)
            if lat_std_match:
                metrics['latency_stddev_ms'] = float(lat_std_match.group(1))

            # Extract connection time
            conn_match = re.search(r'initial connection time\s*=\s*([\d.]+)\s*ms', output)
            if conn_match:
                metrics['connection_time_ms'] = float(conn_match.group(1))

            # Extract configuration info
            clients_match = re.search(r'number of clients:\s*(\d+)', output)
            if clients_match:
                metrics['clients'] = int(clients_match.group(1))

            threads_match = re.search(r'number of threads:\s*(\d+)', output)
            if threads_match:
                metrics['threads'] = int(threads_match.group(1))

            return metrics, None

        except Exception as e:
            return None, f"Error parsing pgbench output: {e}"

    def _aggregate_metrics(self, all_metrics: List[Dict[str, Any]], errors: List[str]) -> Dict[str, Any]:
        """Aggregate metrics across all iterations (using median for robustness)."""
        def med(key: str) -> float:
            values = [m.get(key, 0) for m in all_metrics if key in m]
            return median(values) if values else 0

        def max_val(key: str) -> float:
            values = [m.get(key, 0) for m in all_metrics if key in m]
            return max(values) if values else 0

        def min_val(key: str) -> float:
            values = [m.get(key, float('inf')) for m in all_metrics if key in m]
            return min(values) if values else 0

        return {
            # Primary metric: transactions per second (higher is better)
            "transactions_per_second": med('transactions_per_second'),
            "transactions_per_second_max": max_val('transactions_per_second'),
            "transactions_per_second_min": min_val('transactions_per_second'),
            # Latency metrics
            "latency_avg_ms": med('latency_avg_ms'),
            "latency_stddev_ms": med('latency_stddev_ms'),
            # Connection time
            "connection_time_ms": med('connection_time_ms'),
            # Total transactions (sum across iterations)
            "total_transactions": sum(m.get('total_transactions', 0) for m in all_metrics),
            # Test configuration
            "clients": self.clients,
            "threads": self.threads,
            "scale_factor": self.SCALE_FACTOR,
            "duration_per_iteration": self.BENCHMARK_DURATION,
            # Iteration info
            "iterations_completed": len(all_metrics),
            "iterations_failed": len(errors),
            # Individual measurements
            "iteration_tps": [m.get('transactions_per_second', 0) for m in all_metrics],
            # Aggregation method for thesis documentation
            "aggregation_method": "median",
        }

    def teardown(self) -> None:
        """Cleanup after benchmarks."""
        print("[benchmark] Cleaning up...", flush=True)

        # Optionally drop test database
        # self._run_psql_command(f"DROP DATABASE IF EXISTS {self.database};")

        # Clean up temp directory
        if self.temp_dir and self.temp_dir.exists():
            try:
                shutil.rmtree(self.temp_dir)
                print("[benchmark] Cleaned up temp directory", flush=True)
            except Exception as e:
                print(f"[benchmark] Warning: Could not clean up {self.temp_dir}: {e}", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run PostgreSQL benchmarks")
    parser.add_argument("--config-dir", type=str, help="Path to configuration directory")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="PostgreSQL host")
    parser.add_argument("--port", type=int, default=5432, help="PostgreSQL port")
    parser.add_argument("--user", type=str, default="postgres", help="PostgreSQL user")
    parser.add_argument("--password", type=str, default="", help="PostgreSQL password")
    parser.add_argument("--clients", type=int, default=None, help="Number of concurrent clients")
    parser.add_argument("--duration", type=int, default=60, help="Duration per iteration (seconds)")
    parser.add_argument("--iterations", type=int, default=5, help="Number of iterations")
    parser.add_argument("--scale", type=int, default=100, help="pgbench scale factor")
    args = parser.parse_args()

    results_dir = Path(args.config_dir) if args.config_dir else None
    benchmark = PostgreSQLBenchmark(results_dir)

    # Override settings from command line
    if args.host:
        benchmark.host = args.host
    if args.port:
        benchmark.port = args.port
    if args.user:
        benchmark.user = args.user
    if args.password:
        benchmark.password = args.password
    if args.clients:
        benchmark.clients = args.clients
    if args.duration:
        benchmark.BENCHMARK_DURATION = args.duration
    if args.iterations:
        benchmark.NUM_ITERATIONS = args.iterations
    if args.scale:
        benchmark.SCALE_FACTOR = args.scale

    results = benchmark.execute()

    # Print summary
    print("\n" + "="*60)
    print("PostgreSQL Benchmark Results")
    print("="*60)
    for result in results:
        print(f"\n{result.name}: {'PASS' if result.success else 'FAIL'}")
        if result.success:
            m = result.metrics
            print(f"  Transactions/sec: {m.get('transactions_per_second', 0):.0f}")
            print(f"  Avg latency: {m.get('latency_avg_ms', 0):.2f}ms")
            print(f"  Stddev latency: {m.get('latency_stddev_ms', 0):.2f}ms")
            print(f"  Total transactions: {m.get('total_transactions', 0):,}")
        else:
            print(f"  Error: {result.error}")
