"""
Benchmark suite for MySQL/MariaDB database.

Based on: "Performance Evolution of Configurable Software Systems: An Empirical Study"
         - Empirical Software Engineering, 2023

Reference paper methodology:
- MySQL with 21 tunable configuration parameters
- PolePosition SQL benchmark for mixed workloads
- Key parameters: buffer pool size, work memory, flush methods, cache settings
- Performance measured via transaction throughput

Benchmark approach (using sysbench as PolePosition alternative):
1. Prerequisites:
   - MySQL/MariaDB must be running and accessible
   - sysbench tool required (standard MySQL benchmark tool)

2. Test configuration:
   - OLTP read-write workload (mixed SELECT, INSERT, UPDATE, DELETE)
   - Duration: 60 seconds per iteration
   - Threads: matches system CPU cores
   - Table size: 100,000 rows
   - Iterations: 5 for statistical validity

3. Metrics collected:
   - transactions_per_second: Primary metric (higher is better)
   - queries_per_second: Total queries executed per second
   - latency_avg_ms: Average transaction latency
   - latency_95th_ms: 95th percentile latency

4. Execution flow:
   a) Verify MySQL is responding (mysqladmin ping or docker exec)
   b) Detect sysbench availability
   c) Prepare test database and tables
   d) Run 5 iterations of OLTP read-write benchmark
   e) Parse sysbench output to extract metrics
   f) Calculate averages and aggregate results
   g) Cleanup test database

5. sysbench command:
   sysbench oltp_read_write --db-driver=mysql --mysql-host=127.0.0.1
            --mysql-port=3306 --mysql-user=root --mysql-password=password
            --mysql-db=sbtest --table-size=100000 --threads=4
            --time=60 run

Install dependencies:
  Debian/Ubuntu: sudo apt-get install sysbench
  Fedora/RHEL:   sudo dnf install sysbench
  Arch Linux:    sudo pacman -S sysbench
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


class MySQLBenchmark(BenchmarkRunner):
    """MySQL/MariaDB database throughput benchmarks using sysbench."""

    # Test configuration
    NUM_ITERATIONS = 5
    BENCHMARK_DURATION = 60  # seconds per iteration
    TABLE_SIZE = 100000  # rows in test table
    NUM_TABLES = 4  # number of test tables

    def __init__(self, results_dir: Path = None):
        super().__init__("mysql-mariadb", results_dir)
        self.port = 3306
        self.host = "127.0.0.1"
        self.user = "root"
        self.password = ""
        self.database = "sbtest"
        self.threads = os.cpu_count() or 4
        self.temp_dir: Optional[Path] = None
        self.container_name: Optional[str] = None
        self.use_docker = False
        self._load_config()

    def _load_config(self) -> None:
        """Load MySQL configuration from agent_configuration.json or docker-compose.yml."""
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
        """Parse docker-compose.yml to extract MySQL configuration."""
        self.use_docker = True

        # Get port mapping
        port_match = re.search(r'["\']?(\d+):3306["\']?', content)
        if port_match:
            self.port = int(port_match.group(1))
            print(f"[benchmark] Detected MySQL port {self.port} from docker-compose", flush=True)

        # Get explicit container name
        name_match = re.search(r'container_name:\s*["\']?(\S+)["\']?', content)
        if name_match:
            self.container_name = name_match.group(1).strip('"\'')
            print(f"[benchmark] Detected container: {self.container_name}", flush=True)
        else:
            # Infer container name from service name
            # Docker Compose creates names like: <project>-<service>-1 or <project>_<service>_1
            service_match = re.search(r'services:\s*\n\s+(\w+):', content)
            if service_match:
                service_name = service_match.group(1)
                # Try to find the container - will be verified in setup
                self.container_name = service_name  # Will try variations in setup
                print(f"[benchmark] Inferred service name: {service_name}", flush=True)

        # Get root password (support both MySQL and MariaDB env vars)
        pass_patterns = [
            r'MYSQL_ROOT_PASSWORD[=:]\s*["\']?([^"\'\s\n]+)',
            r'MARIADB_ROOT_PASSWORD[=:]\s*["\']?([^"\'\s\n]+)',
        ]
        for pattern in pass_patterns:
            pass_match = re.search(pattern, content)
            if pass_match:
                self.password = pass_match.group(1).strip('"\'')
                print("[benchmark] Found MySQL root password in config", flush=True)
                break

        # Check for empty password allowed
        if re.search(r'MYSQL_ALLOW_EMPTY_PASSWORD|MARIADB_ALLOW_EMPTY_ROOT_PASSWORD', content):
            self.password = ""
            print("[benchmark] Empty password allowed", flush=True)

    def setup(self) -> bool:
        """Verify MySQL is running and sysbench is available."""
        print(f"[benchmark] Setting up MySQL benchmark...", flush=True)
        print(f"[benchmark]   Host: {self.host}:{self.port}", flush=True)
        print(f"[benchmark]   Threads: {self.threads}", flush=True)
        print(f"[benchmark]   Use Docker: {self.use_docker}", flush=True)

        # If using Docker, find the actual container name
        if self.use_docker:
            self._find_docker_container()

        # Check if MySQL is responding
        if not self._check_mysql_connection():
            print("[benchmark] MySQL is not responding", flush=True)
            return False

        print("[benchmark] MySQL is running", flush=True)

        # Check for sysbench
        sysbench_check = self.run_command("which sysbench")
        if sysbench_check.returncode != 0:
            print("[benchmark] sysbench not found. Install with: apt-get install sysbench", flush=True)
            return False

        print("[benchmark] sysbench is available", flush=True)

        # Create temp directory
        self.temp_dir = Path(tempfile.mkdtemp(prefix="mysql_benchmark_"))
        print(f"[benchmark] Temp directory: {self.temp_dir}", flush=True)

        # Prepare test database
        if not self._prepare_database():
            print("[benchmark] Failed to prepare test database", flush=True)
            return False

        print("[benchmark] Test database prepared", flush=True)
        return True

    def _find_docker_container(self) -> None:
        """Find the actual Docker container name for MySQL/MariaDB."""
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
            f"{self.container_name}",  # exact
            f"deploy[-_]{self.container_name}[-_]1",  # deploy-mariadb-1 or deploy_mariadb_1
            f".*[-_]{self.container_name}[-_]1",  # any prefix
            f"{self.container_name}[-_]1",  # mariadb-1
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

            # Try to find any MySQL/MariaDB container
            for container in containers:
                if 'mysql' in container.lower() or 'mariadb' in container.lower():
                    self.container_name = container
                    print(f"[benchmark] Found MySQL container: {self.container_name}", flush=True)
                    return

        print(f"[benchmark] Could not find container, will try direct connection", flush=True)
        self.container_name = None

    def _check_mysql_connection(self, max_retries: int = 30, retry_interval: int = 2) -> bool:
        """Check if MySQL is responding, trying multiple connection methods.

        Args:
            max_retries: Maximum number of retry attempts (default: 30 = 60 seconds)
            retry_interval: Seconds between retries (default: 2)
        """
        connection_methods = []

        # Build list of connection methods to try
        # Try both mariadb-admin (newer MariaDB) and mysqladmin (MySQL/older MariaDB)
        if self.use_docker and self.container_name:
            for admin_cmd in ['mariadb-admin', 'mysqladmin']:
                # Docker exec with password
                if self.password:
                    connection_methods.append({
                        'type': f'docker_exec_{admin_cmd}',
                        'cmd': f"docker exec {self.container_name} {admin_cmd} ping -u{self.user} -p'{self.password}' 2>/dev/null"
                    })
                # Docker exec without password (works if ALLOW_EMPTY_PASSWORD=yes)
                connection_methods.append({
                    'type': f'docker_exec_no_pass_{admin_cmd}',
                    'cmd': f"docker exec {self.container_name} {admin_cmd} ping -u{self.user} 2>/dev/null"
                })

        # Direct connection methods (try both admin commands)
        for admin_cmd in ['mariadb-admin', 'mysqladmin']:
            if self.password:
                connection_methods.append({
                    'type': f'direct_{admin_cmd}',
                    'cmd': f"{admin_cmd} ping -h{self.host} -P{self.port} -u{self.user} -p'{self.password}' 2>/dev/null"
                })
            connection_methods.append({
                'type': f'direct_no_pass_{admin_cmd}',
                'cmd': f"{admin_cmd} ping -h{self.host} -P{self.port} -u{self.user} 2>/dev/null"
            })

        # Retry loop - wait for MySQL to be ready (container may still be starting)
        print(f"[benchmark] Waiting for MySQL to be ready (max {max_retries * retry_interval}s)...", flush=True)

        for attempt in range(max_retries):
            # Try each connection method
            for method in connection_methods:
                result = self.run_command(method['cmd'], timeout=10)
                if result.returncode == 0 or 'alive' in result.stdout.lower():
                    print(f"[benchmark] Connected via {method['type']}", flush=True)
                    # Update connection settings based on what worked
                    if 'docker_exec' in method['type']:
                        self.use_docker = True
                        if 'no_pass' in method['type']:
                            self.password = ""
                    elif 'direct' in method['type']:
                        self.use_docker = False
                        if 'no_pass' in method['type']:
                            self.password = ""
                    return True

            # No connection yet - wait and retry
            if attempt < max_retries - 1:
                if attempt == 0:
                    print(f"[benchmark] MySQL not ready, waiting...", flush=True)
                time.sleep(retry_interval)

        # If docker exec didn't work, try to grant remote access as last resort
        if self.use_docker and self.container_name:
            print("[benchmark] Trying to grant remote access...", flush=True)
            # Try both mariadb and mysql clients
            for client in ['mariadb', 'mysql']:
                grant_cmd = (
                    f"docker exec {self.container_name} {client} -u{self.user} "
                    f"-e \"CREATE USER IF NOT EXISTS 'root'@'%' IDENTIFIED BY ''; "
                    f"GRANT ALL PRIVILEGES ON *.* TO 'root'@'%'; FLUSH PRIVILEGES;\" 2>/dev/null"
                )
                result = self.run_command(grant_cmd, timeout=10)
                if result.returncode == 0:
                    # Try direct connection again
                    direct_cmd = f"mysqladmin ping -h{self.host} -P{self.port} -u{self.user} 2>/dev/null"
                    result = self.run_command(direct_cmd, timeout=10)
                    if result.returncode == 0 or 'alive' in result.stdout.lower():
                        print("[benchmark] Remote access granted, connected via direct", flush=True)
                        self.use_docker = False
                        self.password = ""
                        return True
                    break  # Grant worked, but direct still fails

        # If all methods failed, print diagnostic info
        print("[benchmark] All connection methods failed. Diagnostics:", flush=True)
        if self.container_name:
            diag = self.run_command(f"docker logs {self.container_name} 2>&1 | tail -20")
            if diag.stdout:
                print(f"[benchmark] Container logs:\n{diag.stdout[:500]}", flush=True)

        return False

    def _run_mysql_command(self, sql: str):
        """Execute a MySQL command. Tries both 'mariadb' and 'mysql' client."""
        # Escape single quotes in SQL
        sql_escaped = sql.replace("'", "'\\''")

        # Try both mariadb (newer) and mysql (older) clients
        for client in ['mariadb', 'mysql']:
            if self.use_docker and self.container_name:
                cmd = f"docker exec {self.container_name} {client} -u{self.user}"
                if self.password:
                    cmd += f" -p'{self.password}'"
                cmd += f" -e '{sql_escaped}'"
            else:
                cmd = f"{client} -h{self.host} -P{self.port} -u{self.user}"
                if self.password:
                    cmd += f" -p'{self.password}'"
                cmd += f" -e '{sql_escaped}'"

            result = self.run_command(cmd, timeout=30)
            if result.returncode == 0:
                return result
            # If command not found, try next client
            if 'not found' not in result.stderr.lower():
                return result  # Real error, return it

        return result  # Return last result if all failed

    def _prepare_database(self) -> bool:
        """Create test database and prepare sysbench tables."""
        # Create database if not exists
        result = self._run_mysql_command(f"CREATE DATABASE IF NOT EXISTS {self.database};")
        if result.returncode != 0:
            print(f"[benchmark] Failed to create database: {result.stderr}", flush=True)
            return False

        # Build sysbench prepare command
        cmd = self._build_sysbench_cmd("prepare")
        print(f"[benchmark] Preparing sysbench tables...", flush=True)

        result = self.run_command(cmd, timeout=300)
        if result.returncode != 0:
            print(f"[benchmark] sysbench prepare failed: {result.stderr}", flush=True)
            return False

        return True

    def _build_sysbench_cmd(self, action: str) -> str:
        """Build sysbench command with proper parameters."""
        cmd = (
            f"sysbench oltp_read_write "
            f"--db-driver=mysql "
            f"--mysql-host={self.host} "
            f"--mysql-port={self.port} "
            f"--mysql-user={self.user} "
        )

        if self.password:
            # Quote password to handle special characters
            cmd += f"--mysql-password='{self.password}' "

        cmd += (
            f"--mysql-db={self.database} "
            f"--table-size={self.TABLE_SIZE} "
            f"--tables={self.NUM_TABLES} "
            f"--threads={self.threads} "
            f"--time={self.BENCHMARK_DURATION} "
            f"--report-interval=10 "
            f"{action}"
        )

        return cmd

    def run_benchmarks(self) -> List[BenchmarkResult]:
        """Run MySQL benchmarks."""
        results = []

        # Main throughput benchmark (OLTP read-write)
        throughput_result = self._run_oltp_benchmark()
        results.append(throughput_result)

        return results

    def _run_oltp_benchmark(self) -> BenchmarkResult:
        """
        Run OLTP read-write benchmark with multiple iterations.

        Measures:
        - transactions_per_second: Primary metric (higher is better)
        - queries_per_second: Total SQL queries per second
        - latency_avg_ms: Average transaction latency
        - latency_95th_ms: 95th percentile latency
        """
        print(f"[benchmark] Running OLTP read-write benchmark ({self.NUM_ITERATIONS} iterations)...", flush=True)
        print(f"[benchmark]   Duration: {self.BENCHMARK_DURATION}s per iteration", flush=True)
        print(f"[benchmark]   Threads: {self.threads}", flush=True)
        print(f"[benchmark]   Table size: {self.TABLE_SIZE} rows", flush=True)
        print(f"[benchmark]   Tables: {self.NUM_TABLES}", flush=True)

        all_metrics = []
        errors = []

        for i in range(self.NUM_ITERATIONS):
            print(f"[benchmark]   Iteration {i+1}/{self.NUM_ITERATIONS}...", flush=True)

            metrics, error = self._run_sysbench_iteration()

            if metrics:
                all_metrics.append(metrics)
                tps = metrics.get('transactions_per_second', 0)
                qps = metrics.get('queries_per_second', 0)
                lat = metrics.get('latency_avg_ms', 0)
                print(f"[benchmark]     {tps:.0f} TPS, {qps:.0f} QPS, {lat:.2f}ms latency", flush=True)
            else:
                errors.append(f"Iteration {i+1}: {error}")
                print(f"[benchmark]     FAILED: {error}", flush=True)

            # Brief pause between iterations
            time.sleep(2)

        if not all_metrics:
            return BenchmarkResult(
                name="oltp_read_write",
                target=self.target,
                success=False,
                duration_seconds=0.0,
                error="; ".join(errors),
                metrics={}
            )

        # Aggregate metrics across iterations
        metrics = self._aggregate_metrics(all_metrics, errors)

        print(f"[benchmark] OLTP benchmark complete:", flush=True)
        print(f"[benchmark]   Avg TPS: {metrics['transactions_per_second']:.0f}", flush=True)
        print(f"[benchmark]   Avg QPS: {metrics['queries_per_second']:.0f}", flush=True)
        print(f"[benchmark]   Avg latency: {metrics['latency_avg_ms']:.2f}ms", flush=True)
        print(f"[benchmark]   95th latency: {metrics['latency_95th_ms']:.2f}ms", flush=True)

        return BenchmarkResult(
            name="oltp_read_write",
            target=self.target,
            success=True,
            duration_seconds=self.BENCHMARK_DURATION * len(all_metrics),
            metrics=metrics,
            error="; ".join(errors) if errors else None
        )

    def _run_sysbench_iteration(self) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Run a single sysbench iteration and parse results."""
        cmd = self._build_sysbench_cmd("run")

        result = self.run_command(cmd, timeout=self.BENCHMARK_DURATION + 60)

        if result.returncode != 0:
            return None, result.stderr or "sysbench failed"

        return self._parse_sysbench_output(result.stdout)

    def _parse_sysbench_output(self, output: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """
        Parse sysbench output to extract metrics.

        Example sysbench output:
        SQL statistics:
            queries performed:
                read:                            140000
                write:                           40000
                other:                           20000
                total:                           200000
            transactions:                        10000  (166.55 per sec.)
            queries:                             200000 (3331.00 per sec.)
            ignored errors:                      0      (0.00 per sec.)
            reconnects:                          0      (0.00 per sec.)

        Latency (ms):
                 min:                                   10.23
                 avg:                                   23.98
                 max:                                  156.78
                 95th percentile:                       41.85
                 sum:                               239800.45
        """
        try:
            metrics = {}

            # Extract transactions per second
            tps_match = re.search(r'transactions:\s+\d+\s+\(([\d.]+)\s+per sec\.\)', output)
            if tps_match:
                metrics['transactions_per_second'] = float(tps_match.group(1))
            else:
                return None, "Could not parse transactions/sec from sysbench output"

            # Extract queries per second
            qps_match = re.search(r'queries:\s+\d+\s+\(([\d.]+)\s+per sec\.\)', output)
            if qps_match:
                metrics['queries_per_second'] = float(qps_match.group(1))

            # Extract total transactions and queries
            total_trans_match = re.search(r'transactions:\s+(\d+)', output)
            if total_trans_match:
                metrics['total_transactions'] = int(total_trans_match.group(1))

            total_queries_match = re.search(r'total:\s+(\d+)', output)
            if total_queries_match:
                metrics['total_queries'] = int(total_queries_match.group(1))

            # Extract read/write breakdown
            read_match = re.search(r'read:\s+(\d+)', output)
            if read_match:
                metrics['queries_read'] = int(read_match.group(1))

            write_match = re.search(r'write:\s+(\d+)', output)
            if write_match:
                metrics['queries_write'] = int(write_match.group(1))

            # Extract latency metrics
            latency_avg_match = re.search(r'avg:\s+([\d.]+)', output)
            if latency_avg_match:
                metrics['latency_avg_ms'] = float(latency_avg_match.group(1))

            latency_min_match = re.search(r'min:\s+([\d.]+)', output)
            if latency_min_match:
                metrics['latency_min_ms'] = float(latency_min_match.group(1))

            latency_max_match = re.search(r'max:\s+([\d.]+)', output)
            if latency_max_match:
                metrics['latency_max_ms'] = float(latency_max_match.group(1))

            latency_95_match = re.search(r'95th percentile:\s+([\d.]+)', output)
            if latency_95_match:
                metrics['latency_95th_ms'] = float(latency_95_match.group(1))

            # Extract errors
            errors_match = re.search(r'ignored errors:\s+(\d+)', output)
            if errors_match:
                metrics['ignored_errors'] = int(errors_match.group(1))

            return metrics, None

        except Exception as e:
            return None, f"Error parsing sysbench output: {e}"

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
            # Queries per second
            "queries_per_second": med('queries_per_second'),
            "queries_per_second_max": max_val('queries_per_second'),
            # Latency metrics
            "latency_avg_ms": med('latency_avg_ms'),
            "latency_min_ms": min_val('latency_min_ms'),
            "latency_max_ms": max_val('latency_max_ms'),
            "latency_95th_ms": med('latency_95th_ms'),
            # Total queries (sum across iterations)
            "total_queries": sum(m.get('total_queries', 0) for m in all_metrics),
            "total_transactions": sum(m.get('total_transactions', 0) for m in all_metrics),
            # Query breakdown (average)
            "queries_read_ratio": med('queries_read') / max(med('total_queries'), 1),
            "queries_write_ratio": med('queries_write') / max(med('total_queries'), 1),
            # Test configuration
            "threads": self.threads,
            "table_size": self.TABLE_SIZE,
            "num_tables": self.NUM_TABLES,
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

        # Cleanup sysbench tables
        cmd = self._build_sysbench_cmd("cleanup")
        self.run_command(cmd, timeout=60)

        # Optionally drop test database
        # self._run_mysql_command(f"DROP DATABASE IF EXISTS {self.database};")

        # Clean up temp directory
        if self.temp_dir and self.temp_dir.exists():
            try:
                shutil.rmtree(self.temp_dir)
                print("[benchmark] Cleaned up temp directory", flush=True)
            except Exception as e:
                print(f"[benchmark] Warning: Could not clean up {self.temp_dir}: {e}", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run MySQL/MariaDB benchmarks")
    parser.add_argument("--config-dir", type=str, help="Path to configuration directory")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="MySQL host")
    parser.add_argument("--port", type=int, default=3306, help="MySQL port")
    parser.add_argument("--user", type=str, default="root", help="MySQL user")
    parser.add_argument("--password", type=str, default="", help="MySQL password")
    parser.add_argument("--threads", type=int, default=None, help="Number of threads")
    parser.add_argument("--duration", type=int, default=60, help="Duration per iteration (seconds)")
    parser.add_argument("--iterations", type=int, default=5, help="Number of iterations")
    args = parser.parse_args()

    results_dir = Path(args.config_dir) if args.config_dir else None
    benchmark = MySQLBenchmark(results_dir)

    # Override settings from command line
    if args.host:
        benchmark.host = args.host
    if args.port:
        benchmark.port = args.port
    if args.user:
        benchmark.user = args.user
    if args.password:
        benchmark.password = args.password
    if args.threads:
        benchmark.threads = args.threads
    if args.duration:
        benchmark.BENCHMARK_DURATION = args.duration
    if args.iterations:
        benchmark.NUM_ITERATIONS = args.iterations

    results = benchmark.execute()

    # Print summary
    print("\n" + "="*60)
    print("MySQL/MariaDB Benchmark Results")
    print("="*60)
    for result in results:
        print(f"\n{result.name}: {'PASS' if result.success else 'FAIL'}")
        if result.success:
            m = result.metrics
            print(f"  Transactions/sec: {m.get('transactions_per_second', 0):.0f}")
            print(f"  Queries/sec: {m.get('queries_per_second', 0):.0f}")
            print(f"  Avg latency: {m.get('latency_avg_ms', 0):.2f}ms")
            print(f"  95th latency: {m.get('latency_95th_ms', 0):.2f}ms")
            print(f"  Total transactions: {m.get('total_transactions', 0):,}")
        else:
            print(f"  Error: {result.error}")
