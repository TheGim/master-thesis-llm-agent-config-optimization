"""
Benchmark framework for testing configured software performance.

Each target software has its own benchmark module that implements
target-specific performance tests.
"""

from .base import BenchmarkResult, BenchmarkRunner

__all__ = ["BenchmarkResult", "BenchmarkRunner"]
