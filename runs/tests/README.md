# Testsuites für die Masterarbeit

Kostenoptimierter Versuchsaufbau zur Evaluierung des LLM-gesteuerten Konfigurationssystems.

## Schnellstart

```bash
# LibVPX Tests starten
python3 runs/tests/test_libvpx.py

# PostgreSQL Tests starten
python3 runs/tests/test_postgresql.py

# Nginx Tests starten
python3 runs/tests/test_nginx.py

# Alle Tests starten
python3 runs/tests/run_all.py
```

## Testmatrix

| Software | Typ | Runs ohne PM | Runs mit PM | Gesamt |
|----------|-----|--------------|-------------|--------|
| LibVPX | CLI-Tool | 5 (1 Full + 4 Mod) | 5 (Mod) | 10 |
| PostgreSQL | Service | 5 (1 Full + 4 Mod) | 5 (Mod) | 10 |
| Nginx | Service | 5 (1 Full + 4 Mod) | 5 (Mod) | 10 |
| **Gesamt** | | **15** | **15** | **30** |

## Run-Typen

### Full Run (Run 1)
Kompletter Pipeline-Durchlauf mit Installation:
```
Discovery → Planning → Retrieval → Configuration → Execution → Benchmark → Optimization
```

### Modifizierter Run (Runs 2-10)
Überspringt redundante Phasen, nutzt bestehende Installation:
```
Planning → Retrieval → Optimization
```

## Optionen

```bash
# Dry-Run (nur Konfiguration anzeigen)
python3 test_libvpx.py --dry-run

# Full Run überspringen (wenn bereits durchgeführt)
python3 test_libvpx.py --skip-full-run

# Ab bestimmtem Run fortsetzen
python3 test_libvpx.py --start-run 6

# Spezifisches LLM Model verwenden
python3 test_libvpx.py --model gpt-4-turbo
```

## Output-Struktur

```
runs/test_results/
├── libvpx/
│   ├── run_01_full_no_pm/
│   │   ├── agent_discovery_audit.json
│   │   ├── agent_planning_plan.json
│   │   ├── optimization_history.json
│   │   ├── benchmark_initial.json
│   │   ├── deploy/
│   │   └── run_meta.json
│   ├── run_02_mod_no_pm/
│   ├── run_03_mod_no_pm/
│   ├── run_04_mod_no_pm/
│   ├── run_05_mod_no_pm/
│   ├── run_06_mod_with_pm/
│   ├── run_07_mod_with_pm/
│   ├── run_08_mod_with_pm/
│   ├── run_09_mod_with_pm/
│   ├── run_10_mod_with_pm/
│   └── summary.json
├── postgresql/
│   └── ...
├── nginx/
│   └── ...
└── test_suite_summary.json
```

## Konfiguration

Die Testparameter sind in `test_base.py` definiert:

| Parameter | Wert | Beschreibung |
|-----------|------|--------------|
| `MAX_OPTIMIZATION_ITERATIONS` | 10 | Max. Iterationen pro Run |
| `CONVERGENCE_THRESHOLD` | 0.01 | Minimale Verbesserung (1%) |
| `CONVERGENCE_PATIENCE` | 3 | Iterationen ohne Verbesserung bis Abbruch |
| `RUNS_WITHOUT_PM` | 5 | Runs ohne Performance Model |
| `RUNS_WITH_PM` | 5 | Runs mit Performance Model |

## Performance Models

Vortrainierte Modelle befinden sich in:
```
performance_models/out/
├── libvpx/PerformanceModel.json
├── postgresql-evo/PerformanceModel.json
└── nginx/PerformanceModel.json
```

## Dateien

| Datei | Beschreibung |
|-------|--------------|
| `test_base.py` | Abstrakte Basisklasse `SoftwareTestSuite` |
| `test_libvpx.py` | LibVPX Testsuite |
| `test_postgresql.py` | PostgreSQL Testsuite |
| `test_nginx.py` | Nginx Testsuite |
| `run_all.py` | Runner für alle Testsuites |

## Forschungsfragen

Die Tests liefern Daten für:

- **FF1:** End-to-End Zuverlässigkeit (Success Rate)
- **FF2:** Performance-Verbesserung (Finale vs. Baseline)
- **FF3:** Iterative Adaptivität (Konvergenzkurven)

Details siehe: `docs/agent/07_testmethodik.md`
