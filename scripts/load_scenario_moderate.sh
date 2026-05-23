#!/bin/bash
# =============================================================================
# Szenario 2: Moderate, variable Systemlast mit Seed-basierter Reproduzierbarkeit
# =============================================================================
#
# Simuliert realistische Hintergrundlast mit:
#   - Variablen Phasendauern (15-60s)
#   - Variablen Lastintensitäten (40-70% CPU, 6-10GB RAM)
#   - Überlappenden Phasen (10-20s Overlap)
#   - Seed-basierter Reproduzierbarkeit für wissenschaftliche Tests
#
# System-Anforderungen: 12 Cores, 15.6GB RAM (WSL)
#
# Verwendung:
#   ./load_scenario_moderate.sh              # Mit Default-Seed (42)
#   ./load_scenario_moderate.sh 12345        # Mit spezifischem Seed
#   pkill -f load_scenario_moderate          # Beendet das Skript
#
# =============================================================================

set -e

# =============================================================================
# Konfiguration
# =============================================================================

# Seed für Reproduzierbarkeit (aus Parameter oder Default)
SEED=${1:-42}

# System-Parameter (WSL: 12 Cores, 15.6GB RAM)
TOTAL_CORES=12
TOTAL_RAM_GB=15.6

# Last-Bereiche (moderate = 40-70% nach wissenschaftlicher Definition)
CPU_LOAD_MIN=40          # Minimum Gesamt-CPU-Last in %
CPU_LOAD_MAX=70          # Maximum Gesamt-CPU-Last in %
RAM_MIN_GB=6             # Minimum RAM-Nutzung in GB
RAM_MAX_GB=10            # Maximum RAM-Nutzung in GB

# Timing-Bereiche
PHASE_DURATION_MIN=15    # Minimum Phasendauer in Sekunden
PHASE_DURATION_MAX=60    # Maximum Phasendauer in Sekunden
OVERLAP_MIN=10           # Minimum Überlappung in Sekunden
OVERLAP_MAX=20           # Maximum Überlappung in Sekunden

# Zyklus-Limit (0 = unendlich)
CYCLE_COUNT=0

# Farben für Output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

# =============================================================================
# Deterministischer Pseudo-Random Number Generator (Linear Congruential Generator)
# =============================================================================
# LCG Parameter (gleiche wie glibc): a=1103515245, c=12345, m=2^31
# Formel: next = (a * current + c) mod m
# WICHTIG: Kein Subshell-Aufruf, um State-Verlust zu vermeiden

LCG_STATE=$SEED
LCG_A=1103515245
LCG_C=12345
LCG_M=2147483648  # 2^31

# Aktualisiert LCG State (ohne Subshell)
lcg_update() {
    LCG_STATE=$(( (LCG_A * LCG_STATE + LCG_C) % LCG_M ))
}

# Generiert Zufallszahl im Bereich [min, max] - Ergebnis in RANDOM_RESULT
random_range() {
    local min=$1
    local max=$2
    lcg_update
    local range=$((max - min + 1))
    RANDOM_RESULT=$((min + (LCG_STATE % range)))
}

# Generiert die nächsten Phasen-Parameter (deterministisch basierend auf Seed)
generate_phase_params() {
    local phase_name=$1

    # Phasendauer
    random_range $PHASE_DURATION_MIN $PHASE_DURATION_MAX
    CURRENT_DURATION=$RANDOM_RESULT

    # Überlappung zur nächsten Phase
    random_range $OVERLAP_MIN $OVERLAP_MAX
    CURRENT_OVERLAP=$RANDOM_RESULT

    # CPU-Last (Gesamt-Prozent -> Worker-Konfiguration)
    random_range $CPU_LOAD_MIN $CPU_LOAD_MAX
    local target_cpu_percent=$RANDOM_RESULT
    # Berechne Worker-Anzahl und Last pro Worker
    # Formel: target% = (workers * load_per_worker) / total_cores
    # Wir nutzen 50% der Cores als Workers mit variabler Last
    CURRENT_CPU_WORKERS=$((TOTAL_CORES / 2))
    CURRENT_CPU_LOAD=$((target_cpu_percent * 2))  # Da nur 50% der Cores
    if [ $CURRENT_CPU_LOAD -gt 100 ]; then
        CURRENT_CPU_LOAD=100
    fi

    # RAM-Last
    random_range $RAM_MIN_GB $RAM_MAX_GB
    local target_ram_gb=$RANDOM_RESULT
    # Verteile auf 2-4 Workers
    random_range 2 4
    CURRENT_MEM_WORKERS=$RANDOM_RESULT
    local ram_per_worker=$((target_ram_gb * 1024 / CURRENT_MEM_WORKERS))
    CURRENT_MEM_BYTES="${ram_per_worker}M"

    # I/O-Workers (1-3)
    random_range 1 3
    CURRENT_IO_WORKERS=$RANDOM_RESULT

    # Log die Parameter
    echo -e "${CYAN}  Parameter: Dauer=${CURRENT_DURATION}s, Overlap=${CURRENT_OVERLAP}s${NC}"
    echo -e "${CYAN}  CPU: ${CURRENT_CPU_WORKERS} Workers @ ${CURRENT_CPU_LOAD}% (~${target_cpu_percent}% Gesamt)${NC}"
    echo -e "${CYAN}  RAM: ${CURRENT_MEM_WORKERS} Workers @ ${CURRENT_MEM_BYTES} (~${target_ram_gb}GB Gesamt)${NC}"
    echo -e "${CYAN}  I/O: ${CURRENT_IO_WORKERS} Workers${NC}"
}

# =============================================================================
# Validierung
# =============================================================================

if ! command -v stress-ng &> /dev/null; then
    echo -e "${RED}Error: stress-ng ist nicht installiert${NC}"
    echo "Installation: sudo apt install stress-ng"
    exit 1
fi

# =============================================================================
# Signal Handler
# =============================================================================

cleanup() {
    echo -e "\n${YELLOW}Beende Lastgenerator...${NC}"
    # Beende alle stress-ng Prozesse dieser Session
    pkill -P $$ 2>/dev/null || true
    pkill -f "stress-ng" 2>/dev/null || true
    exit 0
}
trap cleanup SIGINT SIGTERM EXIT

# =============================================================================
# Hauptprogramm
# =============================================================================

echo "============================================================"
echo "  Szenario 2: Moderate variable Systemlast"
echo "============================================================"
echo ""
echo -e "${GREEN}Seed für Reproduzierbarkeit: ${SEED}${NC}"
echo ""
echo "Konfiguration:"
echo "  - System:         ${TOTAL_CORES} Cores, ${TOTAL_RAM_GB}GB RAM (WSL)"
echo "  - CPU-Last:       ${CPU_LOAD_MIN}-${CPU_LOAD_MAX}% (variabel)"
echo "  - RAM-Last:       ${RAM_MIN_GB}-${RAM_MAX_GB}GB (variabel)"
echo "  - Phasendauer:    ${PHASE_DURATION_MIN}-${PHASE_DURATION_MAX}s (variabel)"
echo "  - Überlappung:    ${OVERLAP_MIN}-${OVERLAP_MAX}s (variabel)"
echo ""
echo "Beenden mit: Ctrl+C oder 'pkill -f load_scenario_moderate'"
echo ""

# Speichere Seed-Log für Reproduzierbarkeit (im Projekt-Verzeichnis für Git-Tracking)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${SCRIPT_DIR}/../logs"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/load_moderate_seed_${SEED}.log"
echo "Seed: $SEED" > "$LOG_FILE"
echo "Start: $(date -Iseconds)" >> "$LOG_FILE"
echo "---" >> "$LOG_FILE"

cycle=1
while true; do
    echo -e "${BLUE}=== Zyklus $cycle (Seed: $SEED) ===${NC}"
    echo "Zyklus $cycle Start: $(date -Iseconds)" >> "$LOG_FILE"

    # Phase 1: CPU-intensive Last
    echo -e "${GREEN}[Phase 1/4] CPU-Last${NC}"
    generate_phase_params "CPU"
    echo "Phase 1: CPU, Duration=${CURRENT_DURATION}, Overlap=${CURRENT_OVERLAP}" >> "$LOG_FILE"

    stress-ng --cpu ${CURRENT_CPU_WORKERS} --cpu-load ${CURRENT_CPU_LOAD} \
              --timeout ${CURRENT_DURATION}s --quiet &
    CPU_PID=$!

    # Warte bis Overlap-Zeit, dann starte nächste Phase
    WAIT_TIME=$((CURRENT_DURATION - CURRENT_OVERLAP))
    if [ $WAIT_TIME -gt 0 ]; then
        sleep $WAIT_TIME
    fi

    # Phase 2: Memory-intensive Last (überlappt mit Phase 1)
    echo -e "${GREEN}[Phase 2/4] Memory-Last (Overlap mit CPU)${NC}"
    generate_phase_params "Memory"
    echo "Phase 2: Memory, Duration=${CURRENT_DURATION}, Overlap=${CURRENT_OVERLAP}" >> "$LOG_FILE"

    stress-ng --vm ${CURRENT_MEM_WORKERS} --vm-bytes ${CURRENT_MEM_BYTES} \
              --vm-hang 0 --timeout ${CURRENT_DURATION}s --quiet &
    MEM_PID=$!

    # Warte auf CPU-Phase Ende falls noch aktiv
    wait $CPU_PID 2>/dev/null || true

    # Warte bis Overlap-Zeit für nächste Phase
    WAIT_TIME=$((CURRENT_DURATION - CURRENT_OVERLAP))
    if [ $WAIT_TIME -gt 0 ]; then
        sleep $WAIT_TIME
    fi

    # Phase 3: I/O-intensive Last (überlappt mit Phase 2)
    echo -e "${GREEN}[Phase 3/4] I/O-Last (Overlap mit Memory)${NC}"
    generate_phase_params "I/O"
    echo "Phase 3: I/O, Duration=${CURRENT_DURATION}, Overlap=${CURRENT_OVERLAP}" >> "$LOG_FILE"

    stress-ng --hdd ${CURRENT_IO_WORKERS} --hdd-bytes 256M \
              --timeout ${CURRENT_DURATION}s --quiet &
    IO_PID=$!

    # Warte auf Memory-Phase Ende
    wait $MEM_PID 2>/dev/null || true

    # Warte bis Overlap-Zeit für Mixed Phase
    WAIT_TIME=$((CURRENT_DURATION - CURRENT_OVERLAP))
    if [ $WAIT_TIME -gt 0 ]; then
        sleep $WAIT_TIME
    fi

    # Phase 4: Mixed Load (überlappt mit Phase 3)
    echo -e "${GREEN}[Phase 4/4] Mixed Load (Overlap mit I/O)${NC}"
    generate_phase_params "Mixed"
    echo "Phase 4: Mixed, Duration=${CURRENT_DURATION}, Overlap=${CURRENT_OVERLAP}" >> "$LOG_FILE"

    # Mixed: reduzierte Werte von allem
    mixed_cpu=$((CURRENT_CPU_WORKERS / 2))
    mixed_mem=$((CURRENT_MEM_WORKERS / 2))
    [ $mixed_cpu -lt 1 ] && mixed_cpu=1
    [ $mixed_mem -lt 1 ] && mixed_mem=1

    stress-ng --cpu $mixed_cpu --cpu-load ${CURRENT_CPU_LOAD} \
              --vm $mixed_mem --vm-bytes ${CURRENT_MEM_BYTES} \
              --hdd 1 --hdd-bytes 256M \
              --timeout ${CURRENT_DURATION}s --quiet &
    MIXED_PID=$!

    # Warte auf I/O-Phase Ende
    wait $IO_PID 2>/dev/null || true

    # Warte auf Mixed-Phase Ende
    wait $MIXED_PID 2>/dev/null || true

    echo "Zyklus $cycle Ende: $(date -Iseconds)" >> "$LOG_FILE"
    echo "---" >> "$LOG_FILE"

    ((cycle++))

    # Optionale Zyklusbegrenzung
    if [ ${CYCLE_COUNT} -gt 0 ] && [ ${cycle} -gt ${CYCLE_COUNT} ]; then
        echo -e "${YELLOW}Maximale Zyklusanzahl erreicht. Beende.${NC}"
        break
    fi

    echo ""
done
