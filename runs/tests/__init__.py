"""
Testsuites für die Masterarbeit.

Enthält separate Tests für jede Zielsoftware:
- test_libvpx.py: LibVPX Video-Encoder
- test_postgresql.py: PostgreSQL Datenbank
- test_nginx.py: Nginx Webserver

Verwendung:
    # Einzelne Software testen
    python runs/tests/test_libvpx.py
    python runs/tests/test_postgresql.py
    python runs/tests/test_nginx.py

    # Alle Tests ausführen
    python runs/tests/run_all.py
"""

from test_base import (
    SoftwareTestSuite,
    create_test_cli,
    get_results_dir,
    RUNS_WITHOUT_PM,
    RUNS_WITH_PM,
    MAX_OPTIMIZATION_ITERATIONS,
)

from test_libvpx import LibVPXTestSuite
from test_postgresql import PostgreSQLTestSuite
from test_nginx import NginxTestSuite

__all__ = [
    "SoftwareTestSuite",
    "create_test_cli",
    "get_results_dir",
    "LibVPXTestSuite",
    "PostgreSQLTestSuite",
    "NginxTestSuite",
    "RUNS_WITHOUT_PM",
    "RUNS_WITH_PM",
    "MAX_OPTIMIZATION_ITERATIONS",
]
