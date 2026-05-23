"""
Benchmark suite for nginx web server.

Based on: "An Empirical Study of Configuration Modifications in Code Reviews"
ICSE 2023 - HTTP throughput testing

Reference paper methodology:
- nginx is a high-performance HTTP server with tunable configuration parameters
- Key parameters: worker_processes, worker_connections, keepalive_timeout,
  sendfile, tcp_nopush, tcp_nodelay, gzip, gzip_comp_level, etc.
- Performance measured via HTTP load testing under concurrent access

Benchmark approach:
1. Prerequisites:
   - nginx must be running and accessible on configured port (default: 80)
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
   a) Verify nginx is responding (HTTP 200 on /)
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
import yaml
from pathlib import Path
from statistics import median
from typing import List, Optional, Set, Tuple

from .base import BenchmarkResult, BenchmarkRunner


class NginxBenchmark(BenchmarkRunner):
    """Nginx-specific HTTP throughput benchmarks."""

    # Test configuration
    NUM_ITERATIONS = 5
    BENCHMARK_DURATION = 10  # seconds per iteration
    CONCURRENT_CONNECTIONS = 100
    THREADS = 4

    # Test file sizes (for static content)
    TEST_FILE_SIZE_KB = 100  # 100KB static file
    DEFAULT_HTTP_PORT_CANDIDATES = [9080, 8081, 8080, 80]

    def __init__(self, results_dir: Path = None):
        super().__init__("nginx", results_dir)
        # results_dir is the deploy dir for baselines and the run dir for LLM/sampling runs.
        self.port_candidates = self._detect_candidate_ports(results_dir) if results_dir else [80]
        self.port = self.port_candidates[0]
        self.host = "localhost"
        self.temp_dir: Optional[Path] = None
        self.load_tool: Optional[str] = None  # 'wrk' or 'ab'

    def _find_compose_file(self, base_dir: Path) -> Optional[Path]:
        """Locate docker-compose.yml relative to baseline or run directories."""
        for path in (base_dir / "docker-compose.yml", base_dir / "deploy" / "docker-compose.yml"):
            if path.exists():
                return path
        return None

    def _find_config_files(self, base_dir: Path) -> List[Path]:
        """Collect nginx config files that may contain listen directives."""
        config_files = []
        seen = set()

        for root_dir in (base_dir, base_dir / "deploy"):
            if not root_dir.exists():
                continue

            for pattern in ("nginx.conf", "*.conf", "conf.d/*.conf"):
                for path in sorted(root_dir.glob(pattern)):
                    if path.is_file() and path not in seen:
                        seen.add(path)
                        config_files.append(path)

        return config_files

    def _parse_port_mapping(self, port_mapping: str) -> Optional[Tuple[int, int]]:
        """Parse docker-compose port mapping strings like 8081:80 or 127.0.0.1:18080:9080."""
        mapping = str(port_mapping).strip().strip('"').strip("'")
        if not mapping:
            return None

        if "/" in mapping:
            mapping = mapping.split("/", 1)[0]

        parts = [part.strip("[]") for part in mapping.split(":")]

        # Single number means same host/container port.
        if len(parts) == 1 and parts[0].isdigit():
            port = int(parts[0])
            return port, port

        numeric_parts = [part for part in parts if part.isdigit()]
        if len(numeric_parts) < 2:
            return None

        host_port = int(numeric_parts[-2])
        container_port = int(numeric_parts[-1])
        return host_port, container_port

    def _extract_port_mappings(self, compose_file: Path) -> List[Tuple[int, int]]:
        """Extract host->container port mappings from docker-compose, even if YAML is imperfect."""
        mappings: List[Tuple[int, int]] = []
        seen = set()

        def add_mapping(mapping: Optional[Tuple[int, int]]) -> None:
            if mapping and mapping not in seen:
                seen.add(mapping)
                mappings.append(mapping)

        try:
            with open(compose_file, "r") as f:
                config = yaml.safe_load(f) or {}

            for service in config.get("services", {}).values():
                for port_mapping in service.get("ports", []):
                    if isinstance(port_mapping, str):
                        add_mapping(self._parse_port_mapping(port_mapping))
                    elif isinstance(port_mapping, dict):
                        published = port_mapping.get("published")
                        target = port_mapping.get("target")
                        if published is not None and target is not None:
                            add_mapping((int(published), int(target)))
        except Exception:
            pass

        # Regex fallback for LLM-generated compose files that may not be valid YAML.
        try:
            content = compose_file.read_text()
            for match in re.finditer(r'^\s*-\s*["\']?([^"\']+)["\']?\s*$', content, re.MULTILINE):
                add_mapping(self._parse_port_mapping(match.group(1)))
        except Exception:
            pass

        return mappings

    def _extract_port_from_listen_directive(self, directive: str) -> Optional[int]:
        """Extract the TCP port from a single nginx listen directive."""
        for token in directive.split():
            token = token.strip().rstrip(";")
            if not token or token.startswith("#"):
                continue
            if token.startswith("unix:"):
                return None
            if token.isdigit():
                return int(token)
            if ":" in token:
                candidate = token.rsplit(":", 1)[-1].strip("[]")
                if candidate.isdigit():
                    return int(candidate)
        return None

    def _extract_listen_ports(self, base_dir: Path) -> Tuple[Set[int], Set[int]]:
        """Extract HTTP and HTTPS listen ports from nginx config files."""
        http_ports: Set[int] = set()
        https_ports: Set[int] = set()

        for config_file in self._find_config_files(base_dir):
            try:
                content = config_file.read_text()
            except Exception:
                continue

            for directive in re.findall(r'^\s*listen\s+([^;#]+)', content, re.MULTILINE):
                port = self._extract_port_from_listen_directive(directive)
                if port is None:
                    continue

                if "ssl" in directive.lower():
                    https_ports.add(port)
                else:
                    http_ports.add(port)

        return http_ports, https_ports

    def _detect_candidate_ports(self, base_dir: Path) -> List[int]:
        """Detect likely HTTP ports for nginx by combining compose mappings and nginx listen directives."""
        if not base_dir:
            return [80]

        compose_file = self._find_compose_file(base_dir)
        port_mappings = self._extract_port_mappings(compose_file) if compose_file else []
        http_ports, https_ports = self._extract_listen_ports(base_dir)

        candidates: List[int] = []
        seen = set()

        def add_candidate(port: Optional[int]) -> None:
            if port is None or port in seen:
                return
            seen.add(port)
            candidates.append(port)

        # Best signal: a published host port whose container port is configured as HTTP listen port.
        for host_port, container_port in port_mappings:
            if container_port in http_ports:
                add_candidate(host_port)

        # Next best: direct listen ports from config (works when host/container ports are identical).
        for port in sorted(http_ports):
            add_candidate(port)

        # Fallback: any published host port that is not clearly HTTPS-only.
        for host_port, container_port in port_mappings:
            if container_port not in https_ports:
                add_candidate(host_port)

        # Only use generic defaults when we could not infer anything from compose/config.
        if not candidates:
            for port in self.DEFAULT_HTTP_PORT_CANDIDATES:
                add_candidate(port)

        return candidates or [80]

    def _probe_http_port(self, port: int) -> Optional[str]:
        """Return the HTTP status code if the port serves HTTP, else None."""
        result = self.run_command(
            f"curl -s -o /dev/null -w '%{{http_code}}' http://{self.host}:{port}",
            timeout=10,
        )
        http_code = result.stdout.strip()
        if result.returncode == 0 and http_code.isdigit():
            return http_code
        return None

    def setup(self) -> bool:
        """Verify nginx is running and load testing tools are available."""
        # Check likely HTTP ports derived from the deployment config.
        print(f"[benchmark] Candidate nginx HTTP ports: {self.port_candidates}", flush=True)

        successful_port = None
        probed_statuses = []
        for candidate_port in self.port_candidates:
            print(f"[benchmark] Checking nginx at http://{self.host}:{candidate_port}...", flush=True)
            http_code = self._probe_http_port(candidate_port)
            if http_code is not None:
                probed_statuses.append(f"{candidate_port}->{http_code}")
            if http_code == "200":
                self.port = candidate_port
                successful_port = candidate_port
                break

        if successful_port is None:
            status_summary = ", ".join(probed_statuses) if probed_statuses else "no HTTP response"
            print(
                f"[benchmark] nginx did not return HTTP 200 on any detected HTTP port ({status_summary})",
                flush=True,
            )
            return False

        print(f"[benchmark] nginx is running on port {self.port} (HTTP 200)", flush=True)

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
        self.temp_dir = Path(tempfile.mkdtemp(prefix="nginx_benchmark_"))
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
        - latency_p99_ms: 99th percentile latency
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
    benchmark = NginxBenchmark()
    results = benchmark.execute()

    # Print summary
    for result in results:
        print(f"\n{result.name}: {'PASS' if result.success else 'FAIL'}")
        if result.success:
            print(f"  Requests/sec: {result.metrics.get('requests_per_second', 0):.0f}")
            print(f"  Latency: {result.metrics.get('latency_avg_ms', 0):.2f}ms")
            print(f"  Transfer: {result.metrics.get('transfer_rate_mb_per_second', 0):.2f} MB/s")
