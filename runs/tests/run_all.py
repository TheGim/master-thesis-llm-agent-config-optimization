#!/usr/bin/env python3
"""
Runner für alle Software-Tests der Masterarbeit.

Führt alle Testsuites (LibVPX, PostgreSQL, Nginx) aus.

Verwendung:
    python runs/tests/run_all.py
    python runs/tests/run_all.py --dry-run
    python runs/tests/run_all.py --skip-full-run
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

from test_base import (
    get_results_dir,
    save_json,
    RUNS_WITHOUT_PM,
    RUNS_WITH_PM,
    MAX_OPTIMIZATION_ITERATIONS,
    CONVERGENCE_THRESHOLD,
    CONVERGENCE_PATIENCE,
)

from test_libvpx import LibVPXTestSuite
from test_postgresql import PostgreSQLTestSuite
from test_nginx import NginxTestSuite


ALL_SUITES = [
    LibVPXTestSuite,
    PostgreSQLTestSuite,
    NginxTestSuite,
]


def print_test_matrix():
    """Zeigt die Testmatrix an."""
    print("\n" + "=" * 70)
    print("TESTMATRIX - Kostenoptimierter Versuchsaufbau (Masterarbeit)")
    print("=" * 70)
    print()
    print("Zielsoftware:")
    for suite_class in ALL_SUITES:
        suite = suite_class()
        pm_status = "✓" if suite.performance_model_path and suite.performance_model_path.exists() else "✗"
        print(f"  - {suite.display_name} (Performance Model: {pm_status})")
    print()
    print("Runs pro Software:")
    print(f"  Ohne PM: {RUNS_WITHOUT_PM} (1 Full + {RUNS_WITHOUT_PM - 1} Modifiziert)")
    print(f"  Mit PM:  {RUNS_WITH_PM} (alle Modifiziert)")
    print(f"  Gesamt:  {RUNS_WITHOUT_PM + RUNS_WITH_PM} Runs")
    print()
    print("Gesamte Runs:")
    total = len(ALL_SUITES) * (RUNS_WITHOUT_PM + RUNS_WITH_PM)
    print(f"  {len(ALL_SUITES)} Software × {RUNS_WITHOUT_PM + RUNS_WITH_PM} Runs = {total} Runs")
    print()
    print("Optimierung:")
    print(f"  Max Iterationen:       {MAX_OPTIMIZATION_ITERATIONS}")
    print(f"  Konvergenz-Schwelle:   {CONVERGENCE_THRESHOLD} ({CONVERGENCE_THRESHOLD * 100}%)")
    print(f"  Konvergenz-Geduld:     {CONVERGENCE_PATIENCE} Iterationen")
    print()
    print("Output-Verzeichnis:")
    print(f"  {get_results_dir()}")
    print("=" * 70 + "\n")


def print_final_summary(all_results: Dict[str, List[Dict[str, Any]]]):
    """Druckt die Gesamtzusammenfassung."""
    print(f"\n{'='*70}")
    print("GESAMTZUSAMMENFASSUNG")
    print(f"{'='*70}\n")

    total_runs = 0
    total_success = 0

    for target, runs in all_results.items():
        successful = sum(1 for r in runs if r["success"])
        total = len(runs)
        total_runs += total
        total_success += successful

        print(f"{target.upper()}:")
        print(f"  Erfolgreiche Runs: {successful}/{total}")

        without_pm = [r for r in runs if not r["with_pm"]]
        with_pm = [r for r in runs if r["with_pm"]]

        print(f"  Ohne PM: {sum(1 for r in without_pm if r['success'])}/{len(without_pm)}")
        print(f"  Mit PM:  {sum(1 for r in with_pm if r['success'])}/{len(with_pm)}")
        print()

    print(f"GESAMT: {total_success}/{total_runs} Runs erfolgreich")


def main():
    parser = argparse.ArgumentParser(
        description="Runner für alle Software-Tests",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="LLM Model",
    )

    parser.add_argument(
        "--skip-full-run",
        action="store_true",
        help="Full Runs überspringen",
    )

    parser.add_argument(
        "--start-run",
        type=int,
        default=1,
        help="Ab welchem Run starten (1-10)",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Nur Konfiguration anzeigen",
    )

    parser.add_argument(
        "--suite",
        choices=["libvpx", "postgresql", "nginx"],
        help="Nur eine spezifische Suite ausführen",
    )

    args = parser.parse_args()

    print_test_matrix()

    if args.dry_run:
        print("DRY RUN - Keine Tests werden durchgeführt.")
        if args.suite:
            print(f"Ausgewählte Suite: {args.suite}")
        if args.skip_full_run:
            print("Full Runs werden übersprungen")
        if args.start_run > 1:
            print(f"Start ab Run {args.start_run}")
        return

    # Suite-Auswahl
    if args.suite:
        suite_map = {
            "libvpx": LibVPXTestSuite,
            "postgresql": PostgreSQLTestSuite,
            "nginx": NginxTestSuite,
        }
        suites = [suite_map[args.suite]]
    else:
        suites = ALL_SUITES

    all_results = {}

    for suite_class in suites:
        suite = suite_class(model=args.model)
        results = suite.run_all(
            skip_full_run=args.skip_full_run,
            start_run=args.start_run,
        )
        all_results[suite.target] = results
        suite.print_summary()

    print_final_summary(all_results)

    # Gesamtzusammenfassung speichern
    final_summary = {
        "suites": [s().target for s in suites],
        "completed_at": datetime.now().isoformat(),
        "results": all_results,
    }

    summary_path = get_results_dir() / "test_suite_summary.json"
    save_json(summary_path, final_summary)
    print(f"\nGesamtzusammenfassung: {summary_path}")


if __name__ == "__main__":
    main()
