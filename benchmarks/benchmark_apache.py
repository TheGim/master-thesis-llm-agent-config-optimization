"""
Benchmark suite for Apache HTTP Server.

Based on: "Twins or False Friends? A Study on Energy Consumption and
Performance of Configurable Software" - ICSE 2023

Reference paper methodology:
- Apache HTTP Server with tunable configuration parameters
- Key parameters: MaxWorkers, KeepAlive, KeepAliveTimeout, MPM settings,
  buffer sizes, compression modules, caching options
- Performance measured via HTTP load testing under concurrent access

Benchmark approach:
1. Prerequisites:
   - Apache must be running and accessible on configured port (default: 80)
   - Load testing tool required: wrk (preferred) or ApacheBench (ab)

2. Test configuration:
   - Duration: 10 seconds per iteration
   - Concurrent connections: 100
   - Threads: 4 (for wrk)
   - Iterations: 5 for statistical validity

3. Metrics collected:
   - requests_per_second: Primary metric (higher is better)
   - latency_avg_ms: Average response latency
   - transfer_rate_mb_per_second: Data throughput

4. Execution flow:
   a) Verify Apache is responding (any HTTP response code)
   b) Detect available load testing tool (wrk preferred, ab fallback)
   c) Run 5 iterations of load test
   d) Parse tool output to extract metrics
   e) Calculate averages and aggregate results

5. Tool-specific commands:
   - wrk: wrk -t4 -c100 -d10s http://localhost:80/
   - ab:  ab -t 10 -c 100 -n 1000000 http://localhost:80/

Install dependencies:
  Debian/Ubuntu: sudo apt-get install wrk apache2-utils
  Fedora/RHEL:   sudo dnf install httpd-tools (ab only, wrk from source)
  Arch Linux:    sudo pacman -S wrk apache
"""

import re
import shutil
import tempfile
import time
from pathlib import Path
from statistics import median
from typing import List, Optional, Tuple

from .base import BenchmarkResult, BenchmarkRunner


class ApacheBenchmark(BenchmarkRunner):
    """Apache HTTP Server throughput benchmarks."""

    # Test configuration
    NUM_ITERATIONS = 5
    BENCHMARK_DURATION = 10  # seconds per iteration
    CONCURRENT_CONNECTIONS = 100
    THREADS = 4

    def __init__(self, results_dir: Path = None):
        super().__init__("apache", results_dir)
        self.port = self._detect_port()
        self.host = "localhost"
        self.temp_dir: Optional[Path] = None
        self.load_tool: Optional[str] = None  # 'wrk' or 'ab'

    def _detect_port(self) -> int:
        """Detect the configured HTTP port from agent_configuration.json or httpd.conf."""
        import json
        import re

        # Try to read from agent_configuration.json
        if self.results_dir:
            config_path = self.results_dir / "agent_configuration.json"
            if config_path.exists():
                try:
                    with open(config_path) as f:
                        config = json.load(f)
                    # Look for Listen directive in config files
                    for cf in config.get("config_files", []):
                        content = cf.get("content", "")
                        # Find Listen directives (prefer non-SSL port)
                        listen_matches = re.findall(r'Listen\s+(\d+)', content)
                        for port_str in listen_matches:
                            port = int(port_str)
                            # Prefer standard HTTP ports, skip common SSL ports
                            if port not in [443, 8443]:
                                print(f"[benchmark] Detected port {port} from config", flush=True)
                                return port
                        # If only SSL ports found, use first one
                        if listen_matches:
                            port = int(listen_matches[0])
                            print(f"[benchmark] Using port {port} from config", flush=True)
                            return port
                except Exception as e:
                    print(f"[benchmark] Could not read config: {e}", flush=True)

            # Try to read from deployed httpd.conf
            httpd_conf = self.results_dir / "deploy" / "httpd.conf"
            if httpd_conf.exists():
                try:
                    with open(httpd_conf) as f:
                        content = f.read()
                    listen_matches = re.findall(r'Listen\s+(\d+)', content)
                    for port_str in listen_matches:
                        port = int(port_str)
                        if port not in [443, 8443]:
                            print(f"[benchmark] Detected port {port} from httpd.conf", flush=True)
                            return port
                    if listen_matches:
                        port = int(listen_matches[0])
                        print(f"[benchmark] Using port {port} from httpd.conf", flush=True)
                        return port
                except Exception as e:
                    print(f"[benchmark] Could not read httpd.conf: {e}", flush=True)

        print("[benchmark] Using default port 80", flush=True)
        return 80

    def setup(self) -> bool:
        """Verify Apache is running and load testing tools are available."""
        # Check if Apache is responding (accept any HTTP response)
        print(f"[benchmark] Checking Apache at http://{self.host}:{self.port}...", flush=True)
        result = self.run_command(
            f"curl -s -o /dev/null -w '%{{http_code}}' http://{self.host}:{self.port}",
            timeout=10
        )
        http_code = result.stdout.strip()
        # Accept any valid HTTP response (Apache is responding)
        if result.returncode != 0 or not http_code.isdigit():
            print(f"[benchmark] Apache not responding (got: {http_code})", flush=True)
            return False

        print(f"[benchmark] Apache is running (HTTP {http_code})", flush=True)

        # Check for load testing tools (prefer wrk)
        wrk_check = self.run_command("which wrk")
        if wrk_check.returncode == 0:
            self.load_tool = "wrk"
            print("[benchmark] Using wrk for load testing", flush=True)
        else:
            ab_check = self.run_command("which ab")
            if ab_check.returncode == 0:
                self.load_tool = "ab"
                print("[benchmark] Using ApacheBench (ab) for load testing", flush=True)
            else:
                print("[benchmark] No load testing tool found (need wrk or ab)", flush=True)
                return False

        # Create temp directory for any test files
        self.temp_dir = Path(tempfile.mkdtemp(prefix="apache_benchmark_"))
        print(f"[benchmark] Temp directory: {self.temp_dir}", flush=True)

        return True

    def run_benchmarks(self) -> List[BenchmarkResult]:
        """Run HTTP load test benchmarks."""
        results = []

        # Main throughput benchmark
        throughput_result = self._run_throughput_benchmark()
        results.append(throughput_result)

        return results

    def _run_throughput_benchmark(self) -> BenchmarkResult:
        """
        Run HTTP throughput benchmark with multiple iterations.

        Measures:
        - requests_per_second: Primary metric (higher is better)
        - latency_avg_ms: Average response latency
        - transfer_rate_mb_per_second: Data transfer rate
        """
        print(f"[benchmark] Running throughput benchmark ({self.NUM_ITERATIONS} iterations)...", flush=True)
        print(f"[benchmark]   Duration: {self.BENCHMARK_DURATION}s per iteration", flush=True)
        print(f"[benchmark]   Connections: {self.CONCURRENT_CONNECTIONS}", flush=True)
        print(f"[benchmark]   Threads: {self.THREADS}", flush=True)

        all_metrics = []
        errors = []

        for i in range(self.NUM_ITERATIONS):
            print(f"[benchmark]   Iteration {i+1}/{self.NUM_ITERATIONS}...", flush=True)

            if self.load_tool == "wrk":
                metrics, error = self._run_wrk_iteration()
            else:
                metrics, error = self._run_ab_iteration()

            if metrics:
                all_metrics.append(metrics)
                print(f"[benchmark]     {metrics['requests_per_second']:.0f} req/s", flush=True)
            else:
                errors.append(f"Iteration {i+1}: {error}")
                print(f"[benchmark]     FAILED: {error}", flush=True)

            # Brief pause between iterations
            time.sleep(1)

        if not all_metrics:
            return BenchmarkResult(
                name="http_throughput",
                target=self.target,
                success=False,
                duration_seconds=0.0,
                error="; ".join(errors),
                metrics={}
            )

        # Aggregate metrics across iterations (using median for robustness)
        median_rps = median(m['requests_per_second'] for m in all_metrics)
        max_rps = max(m['requests_per_second'] for m in all_metrics)
        min_rps = min(m['requests_per_second'] for m in all_metrics)

        median_latency = median(m.get('latency_avg_ms', 0) for m in all_metrics)
        median_transfer = median(m.get('transfer_rate_mb_per_second', 0) for m in all_metrics)

        metrics = {
            # Primary metric: requests per second (higher is better)
            "requests_per_second": median_rps,
            "requests_per_second_max": max_rps,
            "requests_per_second_min": min_rps,
            # Latency metrics
            "latency_avg_ms": median_latency,
            # Transfer rate
            "transfer_rate_mb_per_second": median_transfer,
            # Test configuration
            "concurrent_connections": self.CONCURRENT_CONNECTIONS,
            "threads": self.THREADS,
            "duration_per_iteration": self.BENCHMARK_DURATION,
            # Iteration info
            "iterations_completed": len(all_metrics),
            "iterations_failed": len(errors),
            "load_tool": self.load_tool,
            # Individual measurements
            "iteration_rps": [m['requests_per_second'] for m in all_metrics],
            # Aggregation method for thesis documentation
            "aggregation_method": "median",
        }

        print(f"[benchmark] Throughput benchmark complete:", flush=True)
        print(f"[benchmark]   Median requests/sec: {median_rps:.0f}", flush=True)
        print(f"[benchmark]   Median latency: {median_latency:.2f}ms", flush=True)
        print(f"[benchmark]   Transfer rate: {median_transfer:.2f} MB/s", flush=True)

        return BenchmarkResult(
            name="http_throughput",
            target=self.target,
            success=True,
            duration_seconds=self.BENCHMARK_DURATION * len(all_metrics),
            metrics=metrics,
            error="; ".join(errors) if errors else None
        )

    def _run_wrk_iteration(self) -> Tuple[Optional[dict], Optional[str]]:
        """Run a single wrk iteration and parse results."""
        cmd = (
            f"wrk -t{self.THREADS} -c{self.CONCURRENT_CONNECTIONS} "
            f"-d{self.BENCHMARK_DURATION}s http://{self.host}:{self.port}/"
        )

        result = self.run_command(cmd, timeout=self.BENCHMARK_DURATION + 30)

        if result.returncode != 0:
            return None, result.stderr or "wrk failed"

        return self._parse_wrk_output(result.stdout)

    def _parse_wrk_output(self, output: str) -> Tuple[Optional[dict], Optional[str]]:
        """
        Parse wrk output to extract metrics.

        Example wrk output:
        Running 10s test @ http://localhost:80/
          4 threads and 100 connections
          Thread Stats   Avg      Stdev     Max   +/- Stdev
            Latency     1.23ms  456.78us   15.67ms   89.12%
            Req/Sec    20.45k     1.23k    25.67k    78.90%
          812345 requests in 10.00s, 678.90MB read
        Requests/sec:  81234.56
        Transfer/sec:     67.89MB
        """
        try:
            metrics = {}

            # Extract Requests/sec
            rps_match = re.search(r'Requests/sec:\s+([\d.]+)', output)
            if rps_match:
                metrics['requests_per_second'] = float(rps_match.group(1))
            else:
                return None, "Could not parse requests/sec from wrk output"

            # Extract Transfer/sec (convert to MB/s)
            transfer_match = re.search(r'Transfer/sec:\s+([\d.]+)(\w+)', output)
            if transfer_match:
                value = float(transfer_match.group(1))
                unit = transfer_match.group(2).upper()
                if 'GB' in unit:
                    value *= 1024
                elif 'KB' in unit:
                    value /= 1024
                metrics['transfer_rate_mb_per_second'] = value

            # Extract average latency
            latency_match = re.search(r'Latency\s+([\d.]+)(us|ms|s)', output)
            if latency_match:
                value = float(latency_match.group(1))
                unit = latency_match.group(2)
                if unit == 'us':
                    value /= 1000  # Convert to ms
                elif unit == 's':
                    value *= 1000  # Convert to ms
                metrics['latency_avg_ms'] = value

            # Extract total requests
            total_match = re.search(r'(\d+)\s+requests in', output)
            if total_match:
                metrics['total_requests'] = int(total_match.group(1))

            return metrics, None

        except Exception as e:
            return None, f"Error parsing wrk output: {e}"

    def _run_ab_iteration(self) -> Tuple[Optional[dict], Optional[str]]:
        """Run a single ApacheBench iteration and parse results."""
        # Calculate total requests based on duration and expected rate
        # Use a high number, ab will stop after the time limit with -t
        total_requests = 1000000  # High limit, -t controls duration

        cmd = (
            f"ab -t {self.BENCHMARK_DURATION} -c {self.CONCURRENT_CONNECTIONS} "
            f"-n {total_requests} http://{self.host}:{self.port}/"
        )

        result = self.run_command(cmd, timeout=self.BENCHMARK_DURATION + 30)

        if result.returncode != 0:
            return None, result.stderr or "ab failed"

        return self._parse_ab_output(result.stdout)

    def _parse_ab_output(self, output: str) -> Tuple[Optional[dict], Optional[str]]:
        """
        Parse ApacheBench output to extract metrics.

        Example ab output:
        Requests per second:    12345.67 [#/sec] (mean)
        Time per request:       8.101 [ms] (mean)
        Transfer rate:          9876.54 [Kbytes/sec] received
        """
        try:
            metrics = {}

            # Extract Requests per second
            rps_match = re.search(r'Requests per second:\s+([\d.]+)', output)
            if rps_match:
                metrics['requests_per_second'] = float(rps_match.group(1))
            else:
                return None, "Could not parse requests/sec from ab output"

            # Extract Time per request (latency)
            latency_match = re.search(r'Time per request:\s+([\d.]+)\s+\[ms\]', output)
            if latency_match:
                metrics['latency_avg_ms'] = float(latency_match.group(1))

            # Extract Transfer rate (convert KB/s to MB/s)
            transfer_match = re.search(r'Transfer rate:\s+([\d.]+)\s+\[Kbytes/sec\]', output)
            if transfer_match:
                metrics['transfer_rate_mb_per_second'] = float(transfer_match.group(1)) / 1024

            # Extract total requests
            complete_match = re.search(r'Complete requests:\s+(\d+)', output)
            if complete_match:
                metrics['total_requests'] = int(complete_match.group(1))

            return metrics, None

        except Exception as e:
            return None, f"Error parsing ab output: {e}"

    def teardown(self) -> None:
        """Clean up temporary files."""
        if self.temp_dir and self.temp_dir.exists():
            try:
                shutil.rmtree(self.temp_dir)
                print("[benchmark] Cleaned up temp directory", flush=True)
            except Exception as e:
                print(f"[benchmark] Warning: Could not clean up {self.temp_dir}: {e}", flush=True)


if __name__ == "__main__":
    benchmark = ApacheBenchmark()
    results = benchmark.execute()

    # Print summary
    for result in results:
        print(f"\n{result.name}: {'PASS' if result.success else 'FAIL'}")
        if result.success:
            print(f"  Requests/sec: {result.metrics.get('requests_per_second', 0):.0f}")
            print(f"  Latency: {result.metrics.get('latency_avg_ms', 0):.2f}ms")
            print(f"  Transfer: {result.metrics.get('transfer_rate_mb_per_second', 0):.2f} MB/s")
