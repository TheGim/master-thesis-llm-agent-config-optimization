#!/usr/bin/env python3
"""
Testsuite für LibVPX (Video-Encoder)

LibVPX ist ein CLI-Tool mit hoher Parametervielfalt und großen
messbaren Performance-Unterschieden zwischen Konfigurationen.

Verwendung:
    python runs/tests/test_libvpx.py
    python runs/tests/test_libvpx.py --skip-full-run
    python runs/tests/test_libvpx.py --start-run 6
    python runs/tests/test_libvpx.py --dry-run
"""

from pathlib import Path
from typing import Optional

from test_base import (
    PROJECT_ROOT,
    SoftwareTestSuite,
    create_test_cli,
)


class LibVPXTestSuite(SoftwareTestSuite):
    """
    Testsuite für LibVPX Video-Encoder.

    Eigenschaften:
    - Typ: CLI-Tool
    - Benchmark: Encoding-Geschwindigkeit (fps)
    - Hohe Parametervielfalt (cpu-used, threads, tile-columns, etc.)
    - Performance variiert um Faktor 2-10x je nach Einstellung
    """

    @property
    def target(self) -> str:
        return "libvpx"

    @property
    def performance_model_path(self) -> Optional[Path]:
        return PROJECT_ROOT / "performance_models" / "out" / "libvpx" / "PerformanceModel.json"

    @property
    def display_name(self) -> str:
        return "LibVPX (Video-Encoder)"


if __name__ == "__main__":
    create_test_cli(LibVPXTestSuite)
