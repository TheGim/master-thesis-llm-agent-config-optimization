"""
Benchmark suite for 7z compression tool.

Based on: "Twins or False Friends? A Study on Energy Consumption and
Performance of Configurable Software" - ICSE 2023 (Leipzig U.)

Benchmark approach:
- Compress a ~100MB text dataset
- Measure compression duration (primary metric)
- Derive throughput (MB/s) from duration
- Run multiple iterations for statistical validity
"""

import os
import shutil
import tempfile
import time
from pathlib import Path
from statistics import median
from typing import List, Optional

from .base import BenchmarkResult, BenchmarkRunner


class SevenZipBenchmark(BenchmarkRunner):
    """7z-specific benchmarks based on file compression."""

    # Test data configuration
    TEST_DATA_SIZE_MB = 100
    NUM_ITERATIONS = 5

    def __init__(self, results_dir: Path = None):
        super().__init__("7z", results_dir)
        self.test_data_path: Optional[Path] = None
        self.temp_dir: Optional[Path] = None

    def setup(self) -> bool:
        """Verify 7z is available and prepare test data."""
        # Check if 7z is installed
        result = self.run_command("7z --help")
        if result.returncode != 0:
            print("[benchmark] 7z not found", flush=True)
            return False

        # Create temp directory for test data
        self.temp_dir = Path(tempfile.mkdtemp(prefix="7z_benchmark_"))
        self.test_data_path = self.temp_dir / "test_data.txt"

        # Generate reproducible text data (~100MB)
        print(f"[benchmark] Generating {self.TEST_DATA_SIZE_MB}MB test data...", flush=True)
        if not self._generate_test_data():
            print("[benchmark] Failed to generate test data", flush=True)
            return False

        actual_size = self.test_data_path.stat().st_size / (1024 * 1024)
        print(f"[benchmark] Test data ready: {actual_size:.1f}MB", flush=True)
        return True

    def _generate_test_data(self) -> bool:
        """
        Generate reproducible text data for compression benchmark.

        Uses a deterministic pattern to ensure consistent compression
        characteristics across runs. The text includes varied patterns
        to simulate realistic text data.
        """
        try:
            target_bytes = self.TEST_DATA_SIZE_MB * 1024 * 1024

            # Use a mix of patterns for realistic text compression behavior
            # This simulates natural language with some repetition
            base_patterns = [
                "The quick brown fox jumps over the lazy dog. ",
                "Lorem ipsum dolor sit amet, consectetur adipiscing elit. ",
                "Configuration optimization requires systematic benchmarking. ",
                "Performance metrics include throughput and latency measurements. ",
                "Software systems exhibit complex configuration dependencies. ",
                "0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz\n",
            ]

            with open(self.test_data_path, "w") as f:
                bytes_written = 0
                pattern_idx = 0
                line_num = 0

                while bytes_written < target_bytes:
                    # Add line number for variety
                    line = f"{line_num:08d}: {base_patterns[pattern_idx % len(base_patterns)]}"
                    f.write(line)
                    bytes_written += len(line.encode('utf-8'))
                    pattern_idx += 1
                    line_num += 1

                    # Add occasional newlines for realistic text structure
                    if line_num % 10 == 0:
                        f.write("\n")
                        bytes_written += 1

            return True
        except Exception as e:
            print(f"[benchmark] Error generating test data: {e}", flush=True)
            return False

    def run_benchmarks(self) -> List[BenchmarkResult]:
        """Run compression benchmarks with multiple iterations."""
        results = []

        # Main compression benchmark
        compression_result = self._run_compression_benchmark()
        results.append(compression_result)

        return results

    def _run_compression_benchmark(self) -> BenchmarkResult:
        """
        Run compression benchmark with multiple iterations.

        Measures:
        - compression_time_seconds: Average time to compress
        - throughput_mb_per_second: Compression speed (MB/s)
        - compression_ratio: Original size / compressed size
        """
        print(f"[benchmark] Running compression benchmark ({self.NUM_ITERATIONS} iterations)...", flush=True)

        input_size_mb = self.test_data_path.stat().st_size / (1024 * 1024)
        input_size_bytes = self.test_data_path.stat().st_size

        times = []
        compressed_sizes = []
        errors = []

        for i in range(self.NUM_ITERATIONS):
            output_path = self.temp_dir / f"output_{i}.7z"

            # Clean up previous output if exists
            if output_path.exists():
                output_path.unlink()

            # Run compression and measure time
            start_time = time.perf_counter()
            result = self.run_command(
                f"7z a -y '{output_path}' '{self.test_data_path}'",
                timeout=600  # 10 minute timeout
            )
            elapsed = time.perf_counter() - start_time

            if result.returncode == 0 and output_path.exists():
                times.append(elapsed)
                compressed_sizes.append(output_path.stat().st_size)
                print(f"[benchmark]   Iteration {i+1}/{self.NUM_ITERATIONS}: {elapsed:.2f}s", flush=True)
            else:
                error_msg = result.stderr if result.stderr else "Unknown error"
                errors.append(f"Iteration {i+1}: {error_msg}")
                print(f"[benchmark]   Iteration {i+1}/{self.NUM_ITERATIONS}: FAILED", flush=True)

            # Clean up compressed file
            if output_path.exists():
                output_path.unlink()

        if not times:
            return BenchmarkResult(
                name="compression",
                target=self.target,
                success=False,
                duration_seconds=0.0,
                error="; ".join(errors),
                metrics={}
            )

        # Calculate metrics (using median for robustness)
        median_time = median(times)
        min_time = min(times)
        max_time = max(times)
        median_compressed_size = median(compressed_sizes)
        compression_ratio = input_size_bytes / median_compressed_size if median_compressed_size > 0 else 0

        metrics = {
            # Primary metric: throughput (higher is better for optimizer)
            "throughput_mb_per_second": input_size_mb / median_time,
            # Timing metrics
            "compression_time_avg_seconds": median_time,
            "compression_time_min_seconds": min_time,
            "compression_time_max_seconds": max_time,
            # Size metrics
            "input_size_mb": input_size_mb,
            "compressed_size_avg_bytes": median_compressed_size,
            "compression_ratio": compression_ratio,
            # Iteration info
            "iterations_completed": len(times),
            "iterations_failed": len(errors),
            # Individual times for analysis
            "iteration_times": times,
            # Aggregation method for thesis documentation
            "aggregation_method": "median",
        }

        print(f"[benchmark] Compression benchmark complete:", flush=True)
        print(f"[benchmark]   Median time: {median_time:.2f}s", flush=True)
        print(f"[benchmark]   Throughput: {metrics['throughput_mb_per_second']:.2f} MB/s", flush=True)
        print(f"[benchmark]   Compression ratio: {compression_ratio:.2f}x", flush=True)

        return BenchmarkResult(
            name="compression",
            target=self.target,
            success=True,
            duration_seconds=median_time,
            metrics=metrics,
            error="; ".join(errors) if errors else None
        )

    def teardown(self) -> None:
        """Clean up temporary files."""
        if self.temp_dir and self.temp_dir.exists():
            try:
                shutil.rmtree(self.temp_dir)
                print(f"[benchmark] Cleaned up temp directory", flush=True)
            except Exception as e:
                print(f"[benchmark] Warning: Could not clean up {self.temp_dir}: {e}", flush=True)


if __name__ == "__main__":
    benchmark = SevenZipBenchmark()
    results = benchmark.execute()

    # Print summary
    for result in results:
        print(f"\n{result.name}: {'PASS' if result.success else 'FAIL'}")
        if result.success:
            print(f"  Throughput: {result.metrics.get('throughput_mb_per_second', 0):.2f} MB/s")
            print(f"  Avg time: {result.metrics.get('compression_time_avg_seconds', 0):.2f}s")
