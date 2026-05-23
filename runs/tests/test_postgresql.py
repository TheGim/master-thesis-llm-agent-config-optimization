#!/usr/bin/env python3
"""
Testsuite für PostgreSQL (Datenbank)

PostgreSQL ist ein Industriestandard-RDBMS mit gut dokumentierten
Tuning-Parametern und etablierten Benchmark-Tools (pgbench).

Verwendung:
    python runs/tests/test_postgresql.py
    python runs/tests/test_postgresql.py --skip-full-run
    python runs/tests/test_postgresql.py --start-run 6
    python runs/tests/test_postgresql.py --dry-run
"""

from pathlib import Path
from typing import Optional

from test_base import (
    PROJECT_ROOT,
    SoftwareTestSuite,
    create_test_cli,
)


class PostgreSQLTestSuite(SoftwareTestSuite):
    """
    Testsuite für PostgreSQL Datenbank.

    Eigenschaften:
    - Typ: Service (Docker)
    - Benchmark: Transaktionen pro Sekunde (tps) via pgbench
    - Wichtige Parameter: shared_buffers, work_mem, max_connections
    - Repräsentativ für speicherintensive Workloads
    """

    @property
    def target(self) -> str:
        return "postgresql"

    @property
    def performance_model_path(self) -> Optional[Path]:
        # Hinweis: Das Modell heißt "postgresql-evo"
        return PROJECT_ROOT / "performance_models" / "out" / "postgresql-evo" / "PerformanceModel.json"

    @property
    def display_name(self) -> str:
        return "PostgreSQL (Datenbank)"


if __name__ == "__main__":
    create_test_cli(PostgreSQLTestSuite)
