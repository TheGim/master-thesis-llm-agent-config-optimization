#!/usr/bin/env python3
"""
Testsuite für Nginx (Webserver)

Nginx ist ein weit verbreiteter Webserver mit vielen
Performance-relevanten Parametern.

Verwendung:
    python runs/tests/test_nginx.py
    python runs/tests/test_nginx.py --skip-full-run
    python runs/tests/test_nginx.py --start-run 6
    python runs/tests/test_nginx.py --dry-run
"""

from pathlib import Path
from typing import Optional

from test_base import (
    PROJECT_ROOT,
    SoftwareTestSuite,
    create_test_cli,
)


class NginxTestSuite(SoftwareTestSuite):
    """
    Testsuite für Nginx Webserver.

    Eigenschaften:
    - Typ: Service (Docker)
    - Benchmark: Requests pro Sekunde (req/s) via wrk
    - Wichtige Parameter: worker_processes, worker_connections, buffer sizes
    - Repräsentativ für I/O-intensive Workloads
    """

    @property
    def target(self) -> str:
        return "nginx"

    @property
    def performance_model_path(self) -> Optional[Path]:
        return PROJECT_ROOT / "performance_models" / "out" / "nginx" / "PerformanceModel.json"

    @property
    def display_name(self) -> str:
        return "Nginx (Webserver)"


if __name__ == "__main__":
    create_test_cli(NginxTestSuite)
