#!/usr/bin/env python3
"""
Testpipeline für die Masterarbeit: Kostenoptimierter Versuchsaufbau

Dieses Script führt die in docs/agent/07_testmethodik.md definierte
Versuchsreihe durch:

Pro Zielsoftware (LibVPX, PostgreSQL, Nginx):
- 1x Full Run (Installation + Baseline) ohne Performance Model
- 4x Modifizierte Runs ohne Performance Model
- 5x Modifizierte Runs mit Performance Model

Gesamt: 30 Runs (3 Software × 10 Runs)

Verwendung:
    python runs/run_test_pipeline.py --target libvpx
    python runs/run_test_pipeline.py --target postgresql
    python runs/run_test_pipeline.py --target nginx
    python runs/run_test_pipeline.py --all  # Alle 3 Software
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).parent.parent.absolute()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Konfiguration
TARGETS = ["libvpx", "postgresql", "nginx"]
RUNS_WITHOUT_PM = 5  # 1 Full Run + 4 Modifizierte Runs
RUNS_WITH_PM = 5
MAX_OPTIMIZATION_ITERATIONS = 10
CONVERGENCE_THRESHOLD = 0.01
CONVERGENCE_PATIENCE = 3
TEMPERATURE = 0.0

# Performance Model Pfade (vortrainierte Modelle)
PERFORMANCE_MODEL_PATHS = {
    "libvpx": PROJECT_ROOT / "performance_models" / "out" / "libvpx" / "PerformanceModel.json",
    "postgresql": PROJECT_ROOT / "performance_models" / "out" / "postgresql-evo" / "PerformanceModel.json",
    "nginx": PROJECT_ROOT / "performance_models" / "out" / "nginx" / "PerformanceModel.json",
}


def get_results_dir() -> Path:
    """Basis-Verzeichnis für alle Testergebnisse."""
    return PROJECT_ROOT / "runs" / "test_results"


def get_run_dir(target: str, run_number: int, with_pm: bool) -> Path:
    """Verzeichnis für einen spezifischen Run."""
    pm_suffix = "with_pm" if with_pm else "no_pm"
    run_type = "full" if run_number == 1 and not with_pm else "mod"
    return get_results_dir() / target / f"run_{run_number:02d}_{run_type}_{pm_suffix}"


def save_json(path: Path, data: Dict[str, Any]) -> None:
    """JSON-Datei speichern."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(path: Path) -> Dict[str, Any]:
    """JSON-Datei laden."""
    with open(path) as f:
        return json.load(f)


def run_full_run(
    target: str,
    run_number: int,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Führt einen Full Run durch (alle Pipeline-Phasen).

    Full Run: Discovery → Planning → Retrieval → Configuration →
              Execution → Benchmark → Optimization

    Returns:
        Dict mit Run-Metadaten und Ergebnissen
    """
    run_dir = get_run_dir(target, run_number, with_pm=False)
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"FULL RUN {run_number}: {target}")
    print(f"Output: {run_dir}")
    print(f"{'='*60}\n")

    start_time = time.time()

    # Full Pipeline ausführen
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "runs" / "run_pipeline.py"),
    ]

    # Da run_pipeline.py keine CLI hat, rufen wir es als Modul auf
    # Wir müssen die Funktion direkt aufrufen
    from run_pipeline import run_pipeline

    try:
        run_pipeline(
            target=target,
            goal_profile="high-performance",
            temperature=TEMPERATURE,
            out_dir=str(run_dir),
            run_retrieval=True,
            run_benchmarks=True,
            enable_optimization=True,
            max_optimization_iterations=MAX_OPTIMIZATION_ITERATIONS,
            convergence_threshold=CONVERGENCE_THRESHOLD,
            convergence_patience=CONVERGENCE_PATIENCE,
            enable_iterative_debug=True,
            start_from="discovery",
            model=model,
        )
        success = True
    except Exception as e:
        print(f"[test-pipeline] Full Run fehlgeschlagen: {e}")
        success = False

    duration = time.time() - start_time

    # Run-Metadaten erstellen
    run_meta = {
        "run_number": run_number,
        "run_type": "full",
        "target": target,
        "with_pm": False,
        "success": success,
        "duration_seconds": round(duration, 2),
        "started_at": datetime.now().isoformat(),
        "output_dir": str(run_dir),
    }

    # Ergebnisse extrahieren falls erfolgreich
    if success:
        run_meta.update(_extract_run_results(run_dir))

    # Metadaten speichern
    save_json(run_dir / "run_meta.json", run_meta)

    return run_meta


def run_modified_run(
    target: str,
    run_number: int,
    with_pm: bool,
    full_run_dir: Path,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Führt einen modifizierten Run durch (überspringt Discovery, Config, Execution).

    Modifizierter Run: Planning → Retrieval → Optimization

    Voraussetzung: Full Run wurde bereits durchgeführt und Software ist installiert.

    Args:
        target: Zielsoftware
        run_number: Run-Nummer (2-10)
        with_pm: Performance Model aktivieren
        full_run_dir: Verzeichnis des Full Runs (für Discovery-Daten)
        model: Optional LLM Model

    Returns:
        Dict mit Run-Metadaten und Ergebnissen
    """
    run_dir = get_run_dir(target, run_number, with_pm)
    run_dir.mkdir(parents=True, exist_ok=True)

    pm_status = "MIT PM" if with_pm else "OHNE PM"
    print(f"\n{'='*60}")
    print(f"MODIFIZIERTER RUN {run_number} ({pm_status}): {target}")
    print(f"Output: {run_dir}")
    print(f"{'='*60}\n")

    start_time = time.time()

    # Discovery-Daten aus Full Run kopieren
    _copy_discovery_data(full_run_dir, run_dir)

    # Deploy-Verzeichnis aus Full Run kopieren (für Optimization Agent)
    _copy_deploy_data(full_run_dir, run_dir)

    env = os.environ.copy()
    env["MA_OUT_DIR"] = str(run_dir)

    success = True

    try:
        # Phase 1: Planning (mit oder ohne Performance Model)
        print("[test-pipeline] Phase 1: Planning...", flush=True)
        planning_cmd = [
            sys.executable,
            str(PROJECT_ROOT / "agent_planning.py"),
            "--target", target,
            "--goal-profile", "high-performance",
            "--temperature", str(TEMPERATURE),
        ]

        if with_pm:
            pm_path = PERFORMANCE_MODEL_PATHS.get(target)
            if pm_path and pm_path.exists():
                planning_cmd.extend([
                    "--performance-model", str(pm_path),
                    "--use-performance-model"
                ])
                print(f"[test-pipeline] Performance Model: {pm_path}", flush=True)
            else:
                print(f"[test-pipeline] WARNUNG: Kein Performance Model für {target}", flush=True)

        if model:
            planning_cmd.extend(["--model", model])

        subprocess.run(planning_cmd, check=True, env=env)
        print("[test-pipeline] Planning abgeschlossen.", flush=True)

        # Phase 2: Retrieval
        print("[test-pipeline] Phase 2: Retrieval...", flush=True)
        retrieval_cmd = [
            sys.executable,
            str(PROJECT_ROOT / "agent_retrival.py"),
            "--target", target,
            "--goal-profile", "high-performance",
            "--temperature", str(TEMPERATURE),
        ]

        subprocess.run(retrieval_cmd, check=True, env=env)
        print("[test-pipeline] Retrieval abgeschlossen.", flush=True)

        # Phase 3: Optimization (direkte Parameterinjektion + Benchmark)
        print("[test-pipeline] Phase 3: Optimization...", flush=True)
        optimization_cmd = [
            sys.executable,
            str(PROJECT_ROOT / "agent_optimization.py"),
            "--max-iterations", str(MAX_OPTIMIZATION_ITERATIONS),
            "--convergence-threshold", str(CONVERGENCE_THRESHOLD),
            "--convergence-patience", str(CONVERGENCE_PATIENCE),
            "--temperature", str(TEMPERATURE),
        ]

        if model:
            optimization_cmd.extend(["--model", model])

        subprocess.run(optimization_cmd, check=True, env=env)
        print("[test-pipeline] Optimization abgeschlossen.", flush=True)

    except subprocess.CalledProcessError as e:
        print(f"[test-pipeline] Modifizierter Run fehlgeschlagen: {e}")
        success = False
    except Exception as e:
        print(f"[test-pipeline] Unerwarteter Fehler: {e}")
        success = False

    duration = time.time() - start_time

    # Run-Metadaten erstellen
    run_meta = {
        "run_number": run_number,
        "run_type": "modified",
        "target": target,
        "with_pm": with_pm,
        "success": success,
        "duration_seconds": round(duration, 2),
        "started_at": datetime.now().isoformat(),
        "output_dir": str(run_dir),
        "full_run_source": str(full_run_dir),
    }

    # Ergebnisse extrahieren falls erfolgreich
    if success:
        run_meta.update(_extract_run_results(run_dir))

    # Metadaten speichern
    save_json(run_dir / "run_meta.json", run_meta)

    return run_meta


def _copy_discovery_data(source_dir: Path, target_dir: Path) -> None:
    """Kopiert Discovery-Daten aus dem Full Run."""
    discovery_file = source_dir / "agent_discovery_audit.json"
    if discovery_file.exists():
        shutil.copy(discovery_file, target_dir / "agent_discovery_audit.json")
        print(f"[test-pipeline] Discovery-Daten kopiert von {source_dir}")
    else:
        print(f"[test-pipeline] WARNUNG: Discovery-Datei nicht gefunden: {discovery_file}")


def _copy_deploy_data(source_dir: Path, target_dir: Path) -> None:
    """Kopiert Deploy-Verzeichnis aus dem Full Run."""
    source_deploy = source_dir / "deploy"
    target_deploy = target_dir / "deploy"

    if source_deploy.exists():
        if target_deploy.exists():
            shutil.rmtree(target_deploy)
        shutil.copytree(source_deploy, target_deploy)
        print(f"[test-pipeline] Deploy-Daten kopiert von {source_dir}")
    else:
        print(f"[test-pipeline] WARNUNG: Deploy-Verzeichnis nicht gefunden: {source_deploy}")


def _extract_run_results(run_dir: Path) -> Dict[str, Any]:
    """Extrahiert Ergebnisse aus einem Run-Verzeichnis."""
    results = {}

    # Optimization History
    opt_history_path = run_dir / "optimization_history.json"
    if opt_history_path.exists():
        opt_history = load_json(opt_history_path)
        results["optimization"] = {
            "iterations": len(opt_history.get("iterations", [])),
            "best_iteration": opt_history.get("best_iteration", {}).get("iteration"),
            "best_metric": opt_history.get("best_iteration", {}).get("primary_metric"),
            "convergence_reached": opt_history.get("convergence", {}).get("reached", False),
        }

    # Initial Benchmark
    initial_benchmark_path = run_dir / "benchmark_initial.json"
    if initial_benchmark_path.exists():
        initial_bench = load_json(initial_benchmark_path)
        results["baseline_metrics"] = initial_bench.get("metrics", {})

    # Pipeline Timing
    timing_path = run_dir / "pipeline_timing.json"
    if timing_path.exists():
        timing = load_json(timing_path)
        results["timing"] = timing.get("phases", {})

    return results


def run_all_for_target(
    target: str,
    model: Optional[str] = None,
    skip_full_run: bool = False,
    start_run: int = 1,
) -> List[Dict[str, Any]]:
    """
    Führt alle 10 Runs für eine Zielsoftware durch.

    Args:
        target: Zielsoftware (libvpx, postgresql, nginx)
        model: Optional LLM Model
        skip_full_run: Full Run überspringen (wenn bereits durchgeführt)
        start_run: Ab welchem Run starten (1-10)

    Returns:
        Liste aller Run-Metadaten
    """
    total_runs = RUNS_WITHOUT_PM + RUNS_WITH_PM
    print(f"\n{'#'*60}")
    print(f"# STARTE TESTSUITE FÜR: {target.upper()}")
    print(f"# Runs: 1 Full + {RUNS_WITHOUT_PM - 1} Mod (ohne PM) + {RUNS_WITH_PM} Mod (mit PM) = {total_runs}")
    if start_run > 1:
        print(f"# Start ab Run {start_run}")
    print(f"{'#'*60}\n")

    all_results = []
    full_run_dir = get_run_dir(target, 1, with_pm=False)

    # Run 1: Full Run (ohne PM)
    if start_run <= 1 and not skip_full_run:
        result = run_full_run(target, run_number=1, model=model)
        all_results.append(result)

        if not result["success"]:
            print(f"[test-pipeline] ABBRUCH: Full Run fehlgeschlagen für {target}")
            return all_results
    else:
        if start_run <= 1:
            print(f"[test-pipeline] Full Run übersprungen (--skip-full-run)")
        else:
            print(f"[test-pipeline] Full Run übersprungen (start_run={start_run})")

        if not full_run_dir.exists():
            print(f"[test-pipeline] FEHLER: Full Run Verzeichnis existiert nicht: {full_run_dir}")
            return all_results

    # Runs 2-5: Modifizierte Runs ohne PM
    for run_num in range(max(2, start_run), RUNS_WITHOUT_PM + 1):
        result = run_modified_run(
            target=target,
            run_number=run_num,
            with_pm=False,
            full_run_dir=full_run_dir,
            model=model,
        )
        all_results.append(result)

    # Runs 6-10: Modifizierte Runs mit PM
    for run_num in range(max(RUNS_WITHOUT_PM + 1, start_run), RUNS_WITHOUT_PM + RUNS_WITH_PM + 1):
        result = run_modified_run(
            target=target,
            run_number=run_num,
            with_pm=True,
            full_run_dir=full_run_dir,
            model=model,
        )
        all_results.append(result)

    # Zusammenfassung speichern
    summary = {
        "target": target,
        "total_runs": len(all_results),
        "successful_runs": sum(1 for r in all_results if r["success"]),
        "failed_runs": sum(1 for r in all_results if not r["success"]),
        "runs": all_results,
        "completed_at": datetime.now().isoformat(),
    }

    summary_path = get_results_dir() / target / "summary.json"
    save_json(summary_path, summary)
    print(f"\n[test-pipeline] Zusammenfassung gespeichert: {summary_path}")

    return all_results


def print_summary(results: Dict[str, List[Dict[str, Any]]]) -> None:
    """Druckt eine Zusammenfassung aller Runs."""
    print(f"\n{'='*60}")
    print("ZUSAMMENFASSUNG ALLER RUNS")
    print(f"{'='*60}\n")

    for target, runs in results.items():
        successful = sum(1 for r in runs if r["success"])
        total = len(runs)
        print(f"{target.upper()}:")
        print(f"  Erfolgreiche Runs: {successful}/{total}")

        # Gruppiere nach PM
        without_pm = [r for r in runs if not r["with_pm"]]
        with_pm = [r for r in runs if r["with_pm"]]

        print(f"  Ohne PM: {sum(1 for r in without_pm if r['success'])}/{len(without_pm)}")
        print(f"  Mit PM:  {sum(1 for r in with_pm if r['success'])}/{len(with_pm)}")
        print()


def print_test_matrix():
    """Zeigt die geplante Testmatrix an."""
    print("\n" + "=" * 70)
    print("TESTMATRIX - Kostenoptimierter Versuchsaufbau (Masterarbeit)")
    print("=" * 70)
    print()
    print("Zielsoftware:")
    for target in TARGETS:
        pm_path = PERFORMANCE_MODEL_PATHS.get(target)
        pm_status = "✓" if pm_path and pm_path.exists() else "✗"
        print(f"  - {target} (Performance Model: {pm_status})")
    print()
    print("Runs pro Software:")
    print(f"  Ohne PM: {RUNS_WITHOUT_PM} (1 Full + {RUNS_WITHOUT_PM - 1} Modifiziert)")
    print(f"  Mit PM:  {RUNS_WITH_PM} (alle Modifiziert)")
    print(f"  Gesamt:  {RUNS_WITHOUT_PM + RUNS_WITH_PM} Runs")
    print()
    print("Gesamte Runs:")
    total = len(TARGETS) * (RUNS_WITHOUT_PM + RUNS_WITH_PM)
    print(f"  {len(TARGETS)} Software × {RUNS_WITHOUT_PM + RUNS_WITH_PM} Runs = {total} Runs")
    print()
    print("Optimierung:")
    print(f"  Max Iterationen:       {MAX_OPTIMIZATION_ITERATIONS}")
    print(f"  Konvergenz-Schwelle:   {CONVERGENCE_THRESHOLD} ({CONVERGENCE_THRESHOLD * 100}%)")
    print(f"  Konvergenz-Geduld:     {CONVERGENCE_PATIENCE} Iterationen")
    print()
    print("Output-Verzeichnis:")
    print(f"  {get_results_dir()}")
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Testpipeline für die Masterarbeit",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--target",
        choices=TARGETS,
        help="Zielsoftware für die Tests",
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Alle Zielsoftware testen (libvpx, postgresql, nginx)",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="LLM Model (default: gpt-4-turbo)",
    )

    parser.add_argument(
        "--skip-full-run",
        action="store_true",
        help="Full Run überspringen (wenn bereits durchgeführt)",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Nur Konfiguration anzeigen, keine Runs durchführen",
    )

    parser.add_argument(
        "--start-run",
        type=int,
        default=1,
        help="Ab welchem Run starten (1-10, default: 1)",
    )

    args = parser.parse_args()

    if not args.target and not args.all:
        parser.error("Entweder --target oder --all muss angegeben werden")

    targets = TARGETS if args.all else [args.target]

    # Testmatrix anzeigen
    print_test_matrix()

    if args.dry_run:
        print("DRY RUN - Keine Runs werden durchgeführt.")
        print(f"Ausgewählte Targets: {targets}")
        if args.skip_full_run:
            print("Full Run wird übersprungen (--skip-full-run)")
        if args.start_run > 1:
            print(f"Start ab Run {args.start_run} (--start-run)")
        return

    all_results = {}

    for target in targets:
        results = run_all_for_target(
            target=target,
            model=args.model,
            skip_full_run=args.skip_full_run,
            start_run=args.start_run,
        )
        all_results[target] = results

    print_summary(all_results)

    # Gesamtzusammenfassung speichern
    final_summary = {
        "targets": targets,
        "completed_at": datetime.now().isoformat(),
        "results": all_results,
    }

    final_summary_path = get_results_dir() / "test_suite_summary.json"
    save_json(final_summary_path, final_summary)
    print(f"\nGesamtzusammenfassung: {final_summary_path}")


if __name__ == "__main__":
    main()
