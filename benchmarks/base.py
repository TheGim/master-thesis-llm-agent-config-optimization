"""
Base classes for benchmark framework.
"""

import json
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class BenchmarkResult:
    """Result of a single benchmark run."""
    name: str
    target: str
    success: bool
    duration_seconds: float
    metrics: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class BenchmarkRunner(ABC):
    """Base class for target-specific benchmarks."""

    def __init__(self, target: str, results_dir: Optional[Path] = None):
        self.target = target
        self.results_dir = results_dir or Path(f"runs/results/{target}")
        self.results: List[BenchmarkResult] = []

    @abstractmethod
    def setup(self) -> bool:
        """Prepare benchmark environment. Return True if successful."""
        pass

    @abstractmethod
    def run_benchmarks(self) -> List[BenchmarkResult]:
        """Run all benchmarks for this target. Return list of results."""
        pass

    @abstractmethod
    def teardown(self) -> None:
        """Clean up after benchmarks."""
        pass

    def run_command(
        self,
        command: str,
        timeout: int = 300,
        capture_output: bool = True,
        env: dict = None
    ) -> subprocess.CompletedProcess:
        """Run a shell command with timeout."""
        import os
        # Merge with current environment if env is provided
        run_env = None
        if env:
            run_env = os.environ.copy()
            run_env.update(env)
        return subprocess.run(
            command,
            shell=True,
            capture_output=capture_output,
            text=True,
            timeout=timeout,
            env=run_env,
        )

    def measure_time(self, func, *args, **kwargs) -> tuple[Any, float]:
        """Measure execution time of a function."""
        start = time.perf_counter()
        result = func(*args, **kwargs)
        duration = time.perf_counter() - start
        return result, duration

    def save_results(self, output_path: Optional[Path] = None) -> Path:
        """Save benchmark results to JSON file."""
        path = output_path or self.results_dir / "benchmark_results.json"
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "target": self.target,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "results": [
                {
                    "name": r.name,
                    "target": r.target,
                    "success": r.success,
                    "duration_seconds": r.duration_seconds,
                    "metrics": r.metrics,
                    "error": r.error,
                    "timestamp": r.timestamp,
                }
                for r in self.results
            ],
            "summary": {
                "total": len(self.results),
                "passed": sum(1 for r in self.results if r.success),
                "failed": sum(1 for r in self.results if not r.success),
            }
        }

        with open(path, "w") as f:
            json.dump(data, f, indent=2)

        return path

    def execute(self) -> List[BenchmarkResult]:
        """Full benchmark execution: setup -> run -> teardown."""
        print(f"[benchmark] Starting benchmarks for {self.target}", flush=True)

        if not self.setup():
            print(f"[benchmark] Setup failed for {self.target}", flush=True)
            return []

        try:
            self.results = self.run_benchmarks()
        finally:
            self.teardown()

        self.save_results()

        passed = sum(1 for r in self.results if r.success)
        print(f"[benchmark] Completed: {passed}/{len(self.results)} passed", flush=True)

        return self.results
