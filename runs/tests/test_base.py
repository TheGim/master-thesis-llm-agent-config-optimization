"""
Basis-Modul für Software-Tests der Masterarbeit.

Enthält gemeinsame Funktionalität für alle Test-Suites.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).parent.parent.parent.absolute()
RUNS_DIR = Path(__file__).parent.parent.absolute()

# Pfade für Imports hinzufügen
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(RUNS_DIR) not in sys.path:
    sys.path.insert(0, str(RUNS_DIR))

# Globale Konfiguration
MAX_OPTIMIZATION_ITERATIONS = 10
CONVERGENCE_THRESHOLD = 0.01
CONVERGENCE_PATIENCE = 3
TEMPERATURE = 1.0  # gpt-5 unterstützt nur temperature=1.0
MAX_PARAMETERS = 10  # Limit für Retrieval (Token-Optimierung)
RUNS_WITHOUT_PM = 5
RUNS_WITH_PM = 5


def get_results_dir() -> Path:
    """Basis-Verzeichnis für alle Testergebnisse."""
    return PROJECT_ROOT / "runs" / "test_results"


def save_json(path: Path, data: Dict[str, Any]) -> None:
    """JSON-Datei speichern."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(path: Path) -> Dict[str, Any]:
    """JSON-Datei laden."""
    with open(path) as f:
        return json.load(f)


class SoftwareTestSuite(ABC):
    """
    Abstrakte Basisklasse für Software-Test-Suites.

    Jede Zielsoftware erbt von dieser Klasse und implementiert
    die spezifischen Konfigurationen.
    """

    def __init__(self, model: Optional[str] = None):
        self.model = model
        self.results: List[Dict[str, Any]] = []

    @property
    @abstractmethod
    def target(self) -> str:
        """Name der Zielsoftware (z.B. 'libvpx')."""
        pass

    @property
    @abstractmethod
    def performance_model_path(self) -> Optional[Path]:
        """Pfad zum vortrainierten Performance Model."""
        pass

    @property
    def display_name(self) -> str:
        """Anzeigename für Logs."""
        return self.target.upper()

    def get_run_dir(self, run_number: int, with_pm: bool) -> Path:
        """Verzeichnis für einen spezifischen Run."""
        pm_suffix = "with_pm" if with_pm else "no_pm"
        run_type = "full" if run_number == 1 and not with_pm else "mod"
        return get_results_dir() / self.target / f"run_{run_number:02d}_{run_type}_{pm_suffix}"

    def get_full_run_dir(self) -> Path:
        """Verzeichnis des Full Runs (Run 1)."""
        return self.get_run_dir(1, with_pm=False)

    def run_full_run(self, run_number: int = 1) -> Dict[str, Any]:
        """
        Führt einen Full Run durch (alle Pipeline-Phasen).
        """
        run_dir = self.get_run_dir(run_number, with_pm=False)
        run_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"FULL RUN {run_number}: {self.display_name}")
        print(f"Output: {run_dir}")
        print(f"{'='*60}\n")

        start_time = time.time()

        from run_pipeline import run_pipeline

        try:
            run_pipeline(
                target=self.target,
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
                model=self.model,
            )
            success = True
        except Exception as e:
            print(f"[{self.target}] Full Run fehlgeschlagen: {e}")
            success = False

        duration = time.time() - start_time

        run_meta = {
            "run_number": run_number,
            "run_type": "full",
            "target": self.target,
            "with_pm": False,
            "success": success,
            "duration_seconds": round(duration, 2),
            "started_at": datetime.now().isoformat(),
            "output_dir": str(run_dir),
        }

        if success:
            run_meta.update(self._extract_run_results(run_dir))

        save_json(run_dir / "run_meta.json", run_meta)
        return run_meta

    def run_modified_run(
        self,
        run_number: int,
        with_pm: bool,
    ) -> Dict[str, Any]:
        """
        Führt einen modifizierten Run durch.
        """
        run_dir = self.get_run_dir(run_number, with_pm)
        run_dir.mkdir(parents=True, exist_ok=True)
        full_run_dir = self.get_full_run_dir()

        pm_status = "MIT PM" if with_pm else "OHNE PM"
        print(f"\n{'='*60}")
        print(f"MODIFIZIERTER RUN {run_number} ({pm_status}): {self.display_name}")
        print(f"Output: {run_dir}")
        print(f"{'='*60}\n")

        start_time = time.time()

        # Daten aus Full Run kopieren (spart Token!)
        self._copy_discovery_data(full_run_dir, run_dir)
        self._copy_deploy_data(full_run_dir, run_dir)
        self._copy_benchmark_data(full_run_dir, run_dir)

        env = os.environ.copy()
        env["MA_OUT_DIR"] = str(run_dir)

        success = True

        try:
            # Phase 1: Planning (neu, mit/ohne PM)
            print(f"[{self.target}] Phase 1: Planning...", flush=True)
            planning_cmd = [
                sys.executable,
                str(PROJECT_ROOT / "agent_planning.py"),
                "--target", self.target,
                "--goal-profile", "high-performance",
                "--temperature", str(TEMPERATURE),
            ]

            if with_pm and self.performance_model_path and self.performance_model_path.exists():
                planning_cmd.extend([
                    "--performance-model", str(self.performance_model_path),
                    "--use-performance-model"
                ])
                print(f"[{self.target}] Performance Model: {self.performance_model_path}", flush=True)

            if self.model:
                planning_cmd.extend(["--model", self.model])

            subprocess.run(planning_cmd, check=True, env=env)
            print(f"[{self.target}] Planning abgeschlossen.", flush=True)

            # Phase 2: Retrieval (neu, basiert auf neuem Planning)
            print(f"[{self.target}] Phase 2: Retrieval...", flush=True)
            retrieval_cmd = [
                sys.executable,
                str(PROJECT_ROOT / "agent_retrival.py"),
                "--target", self.target,
                "--goal-profile", "high-performance",
                "--temperature", str(TEMPERATURE),
                "--max-parameters", str(MAX_PARAMETERS),
            ]

            subprocess.run(retrieval_cmd, check=True, env=env)
            print(f"[{self.target}] Retrieval abgeschlossen.", flush=True)

            # Phase 3: Configuration (nur Parameter, keine Steps/Validation/Rollback)
            print(f"[{self.target}] Phase 3: Configuration...", flush=True)
            configuration_cmd = [
                sys.executable,
                str(PROJECT_ROOT / "agent_configuration.py"),
                "--temperature", str(TEMPERATURE),
                "--optimization-only",  # Skip steps, validation, rollback 
            ]

            if self.model:
                configuration_cmd.extend(["--model", self.model])

            subprocess.run(configuration_cmd, check=True, env=env)
            print(f"[{self.target}] Configuration abgeschlossen.", flush=True)

            # Phase 4: Optimization (nutzt neue Config + kopierte Benchmark)
            print(f"[{self.target}] Phase 4: Optimization...", flush=True)
            optimization_cmd = [
                sys.executable,
                str(PROJECT_ROOT / "agent_optimization.py"),
                "--max-iterations", str(MAX_OPTIMIZATION_ITERATIONS),
                "--convergence-threshold", str(CONVERGENCE_THRESHOLD),
                "--convergence-patience", str(CONVERGENCE_PATIENCE),
                "--temperature", str(TEMPERATURE),
            ]

            if self.model:
                optimization_cmd.extend(["--model", self.model])

            subprocess.run(optimization_cmd, check=True, env=env)
            print(f"[{self.target}] Optimization abgeschlossen.", flush=True)

        except subprocess.CalledProcessError as e:
            print(f"[{self.target}] Modifizierter Run fehlgeschlagen: {e}")
            success = False
        except Exception as e:
            print(f"[{self.target}] Unerwarteter Fehler: {e}")
            success = False

        duration = time.time() - start_time

        run_meta = {
            "run_number": run_number,
            "run_type": "modified",
            "target": self.target,
            "with_pm": with_pm,
            "success": success,
            "duration_seconds": round(duration, 2),
            "started_at": datetime.now().isoformat(),
            "output_dir": str(run_dir),
            "full_run_source": str(full_run_dir),
        }

        if success:
            run_meta.update(self._extract_run_results(run_dir))

        save_json(run_dir / "run_meta.json", run_meta)
        return run_meta

    def run_all(
        self,
        skip_full_run: bool = False,
        start_run: int = 1,
        end_run: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Führt Runs durch.

        Args:
            skip_full_run: Full Run überspringen
            start_run: Ab welchem Run starten (1-10)
            end_run: Bei welchem Run stoppen (1-10, inklusive)

        Returns:
            Liste aller Run-Metadaten
        """
        total_runs = RUNS_WITHOUT_PM + RUNS_WITH_PM
        if end_run is None:
            end_run = total_runs

        self._print_header(start_run, total_runs, end_run)

        self.results = []
        full_run_dir = self.get_full_run_dir()

        # Run 1: Full Run
        if start_run <= 1 and not skip_full_run:
            result = self.run_full_run(run_number=1)
            self.results.append(result)

            if not result["success"]:
                print(f"[{self.target}] ABBRUCH: Full Run fehlgeschlagen")
                return self.results

            if end_run <= 1:
                self._save_summary()
                return self.results
        else:
            if start_run <= 1:
                print(f"[{self.target}] Full Run übersprungen (--skip-full-run)")
            else:
                print(f"[{self.target}] Full Run übersprungen (start_run={start_run})")

            if not full_run_dir.exists():
                print(f"[{self.target}] FEHLER: Full Run Verzeichnis existiert nicht: {full_run_dir}")
                return self.results

        # Runs 2-5: Ohne PM
        for run_num in range(max(2, start_run), min(RUNS_WITHOUT_PM + 1, end_run + 1)):
            result = self.run_modified_run(run_number=run_num, with_pm=False)
            self.results.append(result)

        # Runs 6-10: Mit PM
        for run_num in range(max(RUNS_WITHOUT_PM + 1, start_run), min(RUNS_WITHOUT_PM + RUNS_WITH_PM + 1, end_run + 1)):
            result = self.run_modified_run(run_number=run_num, with_pm=True)
            self.results.append(result)

        # Zusammenfassung speichern
        self._save_summary()

        return self.results

    def print_summary(self) -> None:
        """Druckt eine Zusammenfassung der Ergebnisse."""
        print(f"\n{'='*60}")
        print(f"ZUSAMMENFASSUNG: {self.display_name}")
        print(f"{'='*60}\n")

        successful = sum(1 for r in self.results if r["success"])
        total = len(self.results)

        print(f"Erfolgreiche Runs: {successful}/{total}")

        without_pm = [r for r in self.results if not r["with_pm"]]
        with_pm = [r for r in self.results if r["with_pm"]]

        print(f"  Ohne PM: {sum(1 for r in without_pm if r['success'])}/{len(without_pm)}")
        print(f"  Mit PM:  {sum(1 for r in with_pm if r['success'])}/{len(with_pm)}")

    def _print_header(self, start_run: int, total_runs: int, end_run: int) -> None:
        """Druckt den Test-Header."""
        print(f"\n{'#'*60}")
        print(f"# TESTSUITE: {self.display_name}")
        print(f"# Runs: 1 Full + {RUNS_WITHOUT_PM - 1} Mod (ohne PM) + {RUNS_WITH_PM} Mod (mit PM) = {total_runs}")
        if start_run > 1 or end_run < total_runs:
            print(f"# Ausführung: Run {start_run} bis {end_run}")
        pm_status = "✓" if self.performance_model_path and self.performance_model_path.exists() else "✗"
        print(f"# Performance Model: {pm_status}")
        print(f"{'#'*60}\n")

    def _copy_discovery_data(self, source_dir: Path, target_dir: Path) -> None:
        """Kopiert Discovery-Daten aus dem Full Run."""
        discovery_file = source_dir / "agent_discovery_audit.json"
        if discovery_file.exists():
            shutil.copy(discovery_file, target_dir / "agent_discovery_audit.json")
            print(f"[{self.target}] Discovery-Daten kopiert")
        else:
            print(f"[{self.target}] WARNUNG: Discovery-Datei nicht gefunden")

    def _copy_deploy_data(self, source_dir: Path, target_dir: Path) -> None:
        """Kopiert Deploy-Verzeichnis aus dem Full Run."""
        source_deploy = source_dir / "deploy"
        target_deploy = target_dir / "deploy"

        # Ignore files/dirs that may have root permissions (e.g., PostgreSQL data dir, logs)
        def ignore_protected(directory, files):
            ignored = []
            for f in files:
                path = Path(directory) / f
                try:
                    if path.is_dir():
                        list(path.iterdir())
                    else:
                        # Try to read file
                        with open(path, 'rb') as fh:
                            fh.read(1)
                except PermissionError:
                    ignored.append(f)
                    print(f"[{self.target}] Überspringe geschützt: {path.name}")
            return ignored

        if source_deploy.exists():
            if target_deploy.exists():
                shutil.rmtree(target_deploy, ignore_errors=True)
            shutil.copytree(source_deploy, target_deploy, ignore=ignore_protected)
            print(f"[{self.target}] Deploy-Daten kopiert")
        else:
            print(f"[{self.target}] WARNUNG: Deploy-Verzeichnis nicht gefunden")

    def _copy_configuration_data(self, source_dir: Path, target_dir: Path) -> None:
        """Kopiert Configuration-Datei aus dem Full Run."""
        config_file = source_dir / "agent_configuration.json"
        if config_file.exists():
            shutil.copy(config_file, target_dir / "agent_configuration.json")
            print(f"[{self.target}] Configuration-Daten kopiert")
        else:
            print(f"[{self.target}] WARNUNG: Configuration-Datei nicht gefunden")

    def _copy_benchmark_data(self, source_dir: Path, target_dir: Path) -> None:
        """Kopiert Initial-Benchmark aus dem Full Run."""
        benchmark_file = source_dir / "benchmark_initial.json"
        if benchmark_file.exists():
            shutil.copy(benchmark_file, target_dir / "benchmark_initial.json")
            print(f"[{self.target}] Benchmark-Daten kopiert")
        else:
            print(f"[{self.target}] WARNUNG: Benchmark-Datei nicht gefunden")

    def _extract_run_results(self, run_dir: Path) -> Dict[str, Any]:
        """Extrahiert Ergebnisse aus einem Run-Verzeichnis."""
        results = {}

        opt_history_path = run_dir / "optimization_history.json"
        if opt_history_path.exists():
            opt_history = load_json(opt_history_path)
            results["optimization"] = {
                "iterations": opt_history.get("total_iterations", 0),
                "best_iteration": opt_history.get("best_iteration"),
                "best_metric": opt_history.get("best_primary_metric"),
                "convergence_reached": opt_history.get("converged", False),
            }

        initial_benchmark_path = run_dir / "benchmark_initial.json"
        if initial_benchmark_path.exists():
            initial_bench = load_json(initial_benchmark_path)
            results["baseline_metrics"] = initial_bench.get("metrics", {})

        timing_path = run_dir / "pipeline_timing.json"
        if timing_path.exists():
            timing = load_json(timing_path)
            results["timing"] = timing.get("phases", {})

        return results

    def _save_summary(self) -> None:
        """Speichert die Zusammenfassung."""
        summary = {
            "target": self.target,
            "total_runs": len(self.results),
            "successful_runs": sum(1 for r in self.results if r["success"]),
            "failed_runs": sum(1 for r in self.results if not r["success"]),
            "runs": self.results,
            "completed_at": datetime.now().isoformat(),
        }

        summary_path = get_results_dir() / self.target / "summary.json"
        save_json(summary_path, summary)
        print(f"\n[{self.target}] Zusammenfassung gespeichert: {summary_path}")


def create_test_cli(test_class: type) -> None:
    """
    Erstellt eine CLI für eine Test-Suite.

    Verwendung in test_*.py:
        if __name__ == "__main__":
            create_test_cli(LibVPXTestSuite)
    """
    import argparse

    parser = argparse.ArgumentParser(
        description=f"Testsuite für {test_class.__name__}",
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
        help="Full Run überspringen",
    )

    parser.add_argument(
        "--start-run",
        type=int,
        default=1,
        help="Ab welchem Run starten (1-10)",
    )

    parser.add_argument(
        "--end-run",
        type=int,
        default=None,
        help="Bei welchem Run stoppen (1-10, inklusive)",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Nur Konfiguration anzeigen",
    )

    args = parser.parse_args()

    suite = test_class(model=args.model)

    if args.dry_run:
        print(f"\nDRY RUN - {suite.display_name}")
        print(f"  Target: {suite.target}")
        print(f"  Performance Model: {suite.performance_model_path}")
        pm_exists = suite.performance_model_path and suite.performance_model_path.exists()
        print(f"  PM existiert: {pm_exists}")
        print(f"  Output: {get_results_dir() / suite.target}")
        if args.start_run > 1:
            print(f"  Start: Run {args.start_run}")
        if args.end_run:
            print(f"  Ende: Run {args.end_run}")
        return

    suite.run_all(
        skip_full_run=args.skip_full_run,
        start_run=args.start_run,
        end_run=args.end_run,
    )

    suite.print_summary()
