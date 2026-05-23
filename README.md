# ma-audit

Agentenbasierte Optimierung konfigurierbarer Softwaresysteme (Masterarbeit).

## Repository-Struktur

```text
ma-audit/
├── agent_*.py              # Agenten-Module
│   ├── agent_discovery.py      # System-Audit (Hardware, Container, Konfiguration)
│   ├── agent_planning.py       # Konfigurationsplanung
│   ├── agent_configuration.py  # Ausführungsschritte generieren
│   ├── agent_execution.py      # Schritte ausführen (Shell-Zugriff)
│   ├── agent_optimization.py   # Iterative Optimierungsschleife
│   └── agent_retrival.py       # RAG-Wrapper
│
├── benchmarks/             # Benchmark-Implementierungen (8 Targets)
├── performance_models/     # Trainierte Performance-Modelle
├── ma_rag/                 # RAG-System (Dokumentation)
├── ma_openai/              # LLM-Wrapper
│
├── runs/                   # Run-Scripts
│   ├── run_<target>.py         # Einzelne Target-Runs
│   ├── run_test_pipeline.py    # Versuchsmatrix (30 Runs)
│   └── run_pipeline.py         # Kern-Pipeline
│
├── results_final/          # Finale Versuchsergebnisse
│   ├── libvpx/
│   ├── nginx/
│   └── postgresql/
│       └── final/
│           ├── S1_idle/        # Lastszenario idle
│           ├── S2_moderate/    # Lastszenario moderate
│           └── S3_high/        # Lastszenario high
│               └── runs/
│                   ├── baseline_results/
│                   └── test_results/
│                       └── <target>/
│                           └── run_XX_<type>_<pm>/
│
└── evaluation/             # Statistische Auswertung
    ├── out/                    # Ergebnis-Dateien (CSV, JSON, MD)
    ├── build_*.py              # Datenaufbereitung
    └── run_ff*_statistics.py   # Statistische Tests (FF1-FF3)
```

## Ergebnisse

**Versuchsdaten:** `results_final/<target>/final/<szenario>/runs/test_results/`

- Jeder Run enthält: `run_summary.json`, `benchmark_results.json`, `optimization_history.json`

**Statistische Auswertung:** `evaluation/out/`

- `statistical_input_ff1_refined.csv` - Aufbereitete Daten (89 Runs)
- `statistics_ff*_*.csv` - Testergebnisse pro Forschungsfrage
- `statistics_holm_corrected_*.csv` - Holm-korrigierte p-Werte

## Voraussetzungen

- Python 3.10+
- Linux-System mit Docker
- OpenAI API Key (in `.env` als `OPENAI_API_KEY`)
- Passwordless sudo (für Execution-Agent)

### Benchmark-Tools

```bash
# Debian/Ubuntu
sudo apt-get install wrk apache2-utils sysbench

# Fedora/RHEL
sudo dnf install httpd-tools sysbench
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

`.env` aus `.env.example` erstellen:

```bash
cp .env.example .env
# OPENAI_API_KEY eintragen
```

## Agentensystem starten

### Einzelnes Softwaresystem

```bash
# Ohne Performance Model
python -m runs.run_nginx
python -m runs.run_postgresql
python -m runs.run_libvpx

# Mit Performance Model
python -m runs.run_nginx_perfromance_model
python -m runs.run_postgresql_performance_model
python -m runs.run_libvpx_performance_model

# Optionen
python -m runs.run_nginx --start-from planning  # Phase überspringen
python -m runs.run_nginx --no-benchmarks        # Ohne Benchmark
```

### Versuchsmatrix (30 Runs)

Die vollständige Versuchsreihe für die Masterarbeit:

```bash
# Einzelnes Target (10 Runs: 5 ohne PM, 5 mit PM)
python -m runs.run_test_pipeline --target nginx
python -m runs.run_test_pipeline --target postgresql
python -m runs.run_test_pipeline --target libvpx

# Alle Targets (30 Runs)
python -m runs.run_test_pipeline --all
```

### Baselines

```bash
# Default-Konfiguration Benchmark
python -m runs.run_default_baseline --all

# Random Sampling Baseline
python -m runs.run_random_sampling --target nginx --time-limit 60
python -m runs.run_baseline_tests --time-limit 60
```

## Evaluation

Nach den Runs die statistischen Auswertungen durchführen:

```bash
cd evaluation

# Metriken extrahieren
python build_run_metrics.py
python extract_iterations.py
python build_statistical_input.py
python build_baseline_comparisons.py

# Statistische Tests
python run_ff1_statistics.py
python run_ff2_descriptive.py
python run_ff3_statistics.py
python run_combined_statistics.py

# Konsistenzprüfung
python check_evaluation_consistency.py
```

## RAG-System

### Dokumentation crawlen

```bash
python -m ma_rag.web_import
```

Konfiguration in `web_docs.json`.

### Dokumentation ingestieren

```bash
python -m ma_rag.ingest
```

## Lizenz

Masterarbeit - Nicht zur Weiterverbreitung.
