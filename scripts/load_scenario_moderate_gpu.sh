#!/bin/bash
# =============================================================================
# Szenario 2b: Moderate Systemlast MIT GPU (NVENC)
# =============================================================================
#
# Wie load_scenario_moderate.sh, aber mit zusätzlicher GPU-Last via NVENC.
# Für Tests mit Video-Encoding-Workloads (libvpx, NVENC).
#
# Simuliert realistische Hintergrundlast mit:
#   - Variablen Phasendauern (15-60s)
#   - Variablen Lastintensitäten (40-70% CPU, 6-10GB RAM)
#   - GPU-Last via FFmpeg NVENC (1-3 parallele Streams)
#   - Überlappenden Phasen (10-20s Overlap)
#   - Seed-basierter Reproduzierbarkeit
#
# Voraussetzungen: NVIDIA GPU, FFmpeg mit NVENC-Support
#
# Verwendung:
#   ./load_scenario_moderate_gpu.sh              # Mit Default-Seed (42)
#   ./load_scenario_moderate_gpu.sh 12345        # Mit spezifischem Seed
#   pkill -f load_scenario_moderate_gpu          # Beendet das Skript
#
# =============================================================================

set -e

# =============================================================================
# Konfiguration
# =============================================================================

SEED=${1:-42}

# System-Parameter
TOTAL_CORES=12
TOTAL_RAM_GB=15.6

# CPU/RAM Last-Bereiche (moderate = 40-70%)
CPU_LOAD_MIN=40
CPU_LOAD_MAX=70
RAM_MIN_GB=6
RAM_MAX_GB=10

# GPU-Last-Bereiche (moderate: 1-3 Streams)
GPU_STREAMS_MIN=1
GPU_STREAMS_MAX=3

# Timing-Bereiche
PHASE_DURATION_MIN=15
PHASE_DURATION_MAX=60
OVERLAP_MIN=10
OVERLAP_MAX=20

CYCLE_COUNT=0

# Farben
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
MAGENTA='\033[0;35m'
NC='\033[0m'

# =============================================================================
# GPU-Verfügbarkeit prüfen (erforderlich für dieses Skript)
# =============================================================================

check_gpu() {
    if ! command -v nvidia-smi &> /dev/null; then
        echo -e "${RED}Error: nvidia-smi nicht gefunden${NC}"
        echo "Dieses Skript benötigt eine NVIDIA GPU."
        exit 1
    fi

    if ! command -v ffmpeg &> /dev/null; then
        echo -e "${RED}Error: ffmpeg nicht gefunden${NC}"
        exit 1
    fi

    if ! ffmpeg -hide_banner -encoders 2>/dev/null | grep -q "h264_nvenc"; then
        echo -e "${RED}Error: FFmpeg hat keinen NVENC-Support${NC}"
        echo "Bitte FFmpeg mit NVENC neu kompilieren oder nvenc-Paket installieren."
        exit 1
    fi
}

check_gpu

# =============================================================================
# LCG Pseudo-Random Generator
# =============================================================================

LCG_STATE=$SEED
LCG_A=1103515245
LCG_C=12345
LCG_M=2147483648

lcg_update() {
    LCG_STATE=$(( (LCG_A * LCG_STATE + LCG_C) % LCG_M ))
}

random_range() {
    local min=$1
    local max=$2
    lcg_update
    local range=$((max - min + 1))
    RANDOM_RESULT=$((min + (LCG_STATE % range)))
}

# =============================================================================
# Parameter-Generierung
# =============================================================================

generate_phase_params() {
    random_range $PHASE_DURATION_MIN $PHASE_DURATION_MAX
    CURRENT_DURATION=$RANDOM_RESULT

    random_range $OVERLAP_MIN $OVERLAP_MAX
    CURRENT_OVERLAP=$RANDOM_RESULT

    random_range $CPU_LOAD_MIN $CPU_LOAD_MAX
    local target_cpu_percent=$RANDOM_RESULT
    CURRENT_CPU_WORKERS=$((TOTAL_CORES / 2))
    CURRENT_CPU_LOAD=$((target_cpu_percent * 2))
    [ $CURRENT_CPU_LOAD -gt 100 ] && CURRENT_CPU_LOAD=100

    random_range $RAM_MIN_GB $RAM_MAX_GB
    local target_ram_gb=$RANDOM_RESULT
    random_range 2 4
    CURRENT_MEM_WORKERS=$RANDOM_RESULT
    local ram_per_worker=$((target_ram_gb * 1024 / CURRENT_MEM_WORKERS))
    CURRENT_MEM_BYTES="${ram_per_worker}M"

    random_range 1 3
    CURRENT_IO_WORKERS=$RANDOM_RESULT

    random_range $GPU_STREAMS_MIN $GPU_STREAMS_MAX
    CURRENT_GPU_STREAMS=$RANDOM_RESULT

    echo -e "${CYAN}  Dauer=${CURRENT_DURATION}s, Overlap=${CURRENT_OVERLAP}s${NC}"
    echo -e "${CYAN}  CPU: ${CURRENT_CPU_WORKERS}w @ ${CURRENT_CPU_LOAD}% | RAM: ${CURRENT_MEM_BYTES} | I/O: ${CURRENT_IO_WORKERS}w | GPU: ${CURRENT_GPU_STREAMS} Streams${NC}"
}

# =============================================================================
# GPU-Last Funktionen
# =============================================================================

GPU_PIDS=()

start_gpu_load() {
    local streams=$1
    local duration=$2

    GPU_PIDS=()
    for ((i=1; i<=streams; i++)); do
        ffmpeg -hide_banner -loglevel error \
            -f lavfi -i "testsrc=s=1920x1080:r=60" \
            -c:v h264_nvenc -preset p4 -b:v 30M \
            -t "$duration" -f null - &
        GPU_PIDS+=($!)
    done
}

wait_gpu_load() {
    for pid in "${GPU_PIDS[@]}"; do
        wait $pid 2>/dev/null || true
    done
    GPU_PIDS=()
}

# =============================================================================
# Validierung
# =============================================================================

if ! command -v stress-ng &> /dev/null; then
    echo -e "${RED}Error: stress-ng ist nicht installiert${NC}"
    exit 1
fi

# =============================================================================
# Signal Handler
# =============================================================================

cleanup() {
    echo -e "\n${YELLOW}Beende Lastgenerator...${NC}"
    pkill -P $$ 2>/dev/null || true
    pkill -f "stress-ng" 2>/dev/null || true
    pkill -f "ffmpeg.*testsrc.*nvenc" 2>/dev/null || true
    exit 0
}
trap cleanup SIGINT SIGTERM EXIT

# =============================================================================
# Hauptprogramm
# =============================================================================

echo "============================================================"
echo "  Szenario 2b: Moderate Systemlast MIT GPU"
echo "============================================================"
echo ""
echo -e "${GREEN}Seed: ${SEED}${NC}"
echo -e "${MAGENTA}GPU:  NVENC aktiv (${GPU_STREAMS_MIN}-${GPU_STREAMS_MAX} Streams)${NC}"
echo ""
echo "  CPU:  ${CPU_LOAD_MIN}-${CPU_LOAD_MAX}% | RAM: ${RAM_MIN_GB}-${RAM_MAX_GB}GB"
echo "  Zeit: ${PHASE_DURATION_MIN}-${PHASE_DURATION_MAX}s | Overlap: ${OVERLAP_MIN}-${OVERLAP_MAX}s"
echo ""
echo "Beenden: Ctrl+C oder 'pkill -f load_scenario_moderate_gpu'"
echo ""

# Log - verwende absoluten Pfad zum Projekt
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$SCRIPT_DIR" == "/tmp"* ]]; then
    LOG_DIR="/tmp"
else
    LOG_DIR="${SCRIPT_DIR}/../logs"
    mkdir -p "$LOG_DIR"
fi
LOG_FILE="${LOG_DIR}/load_moderate_gpu_seed_${SEED}.log"
echo "Seed: $SEED" > "$LOG_FILE"
echo "GPU: NVENC" >> "$LOG_FILE"
echo "Start: $(date -Iseconds)" >> "$LOG_FILE"
echo "---" >> "$LOG_FILE"

cycle=1
while true; do
    echo -e "${BLUE}=== Zyklus $cycle ===${NC}"
    echo "Zyklus $cycle: $(date -Iseconds)" >> "$LOG_FILE"

    # Phase 1: CPU + GPU
    echo -e "${GREEN}[1/5] CPU + GPU${NC}"
    generate_phase_params
    echo "Phase 1: CPU+GPU, D=${CURRENT_DURATION}, GPU=${CURRENT_GPU_STREAMS}" >> "$LOG_FILE"

    stress-ng --cpu ${CURRENT_CPU_WORKERS} --cpu-load ${CURRENT_CPU_LOAD} \
              --timeout ${CURRENT_DURATION}s --quiet &
    CPU_PID=$!
    start_gpu_load $CURRENT_GPU_STREAMS $CURRENT_DURATION

    WAIT_TIME=$((CURRENT_DURATION - CURRENT_OVERLAP))
    [ $WAIT_TIME -gt 0 ] && sleep $WAIT_TIME

    # Phase 2: Memory + GPU
    echo -e "${GREEN}[2/5] Memory + GPU${NC}"
    generate_phase_params
    echo "Phase 2: Mem+GPU, D=${CURRENT_DURATION}" >> "$LOG_FILE"

    stress-ng --vm ${CURRENT_MEM_WORKERS} --vm-bytes ${CURRENT_MEM_BYTES} \
              --vm-hang 0 --timeout ${CURRENT_DURATION}s --quiet &
    MEM_PID=$!

    wait $CPU_PID 2>/dev/null || true
    wait_gpu_load
    start_gpu_load $CURRENT_GPU_STREAMS $CURRENT_DURATION

    WAIT_TIME=$((CURRENT_DURATION - CURRENT_OVERLAP))
    [ $WAIT_TIME -gt 0 ] && sleep $WAIT_TIME

    # Phase 3: I/O + GPU
    echo -e "${GREEN}[3/5] I/O + GPU${NC}"
    generate_phase_params
    echo "Phase 3: I/O+GPU, D=${CURRENT_DURATION}" >> "$LOG_FILE"

    stress-ng --hdd ${CURRENT_IO_WORKERS} --hdd-bytes 256M \
              --timeout ${CURRENT_DURATION}s --quiet &
    IO_PID=$!

    wait $MEM_PID 2>/dev/null || true
    wait_gpu_load
    start_gpu_load $CURRENT_GPU_STREAMS $CURRENT_DURATION

    WAIT_TIME=$((CURRENT_DURATION - CURRENT_OVERLAP))
    [ $WAIT_TIME -gt 0 ] && sleep $WAIT_TIME

    # Phase 4: GPU-intensiv
    echo -e "${MAGENTA}[4/5] GPU-intensiv${NC}"
    generate_phase_params
    # Mehr GPU-Streams für GPU-intensive Phase
    CURRENT_GPU_STREAMS=$GPU_STREAMS_MAX
    echo "Phase 4: GPU-intensiv, D=${CURRENT_DURATION}, Streams=${CURRENT_GPU_STREAMS}" >> "$LOG_FILE"

    wait $IO_PID 2>/dev/null || true
    wait_gpu_load
    start_gpu_load $CURRENT_GPU_STREAMS $CURRENT_DURATION

    WAIT_TIME=$((CURRENT_DURATION - CURRENT_OVERLAP))
    [ $WAIT_TIME -gt 0 ] && sleep $WAIT_TIME

    # Phase 5: Mixed
    echo -e "${GREEN}[5/5] Mixed${NC}"
    generate_phase_params
    echo "Phase 5: Mixed, D=${CURRENT_DURATION}" >> "$LOG_FILE"

    mixed_cpu=$((CURRENT_CPU_WORKERS / 2))
    mixed_mem=$((CURRENT_MEM_WORKERS / 2))
    [ $mixed_cpu -lt 1 ] && mixed_cpu=1
    [ $mixed_mem -lt 1 ] && mixed_mem=1

    stress-ng --cpu $mixed_cpu --cpu-load ${CURRENT_CPU_LOAD} \
              --vm $mixed_mem --vm-bytes ${CURRENT_MEM_BYTES} \
              --hdd 1 --hdd-bytes 256M \
              --timeout ${CURRENT_DURATION}s --quiet &
    MIXED_PID=$!

    wait_gpu_load
    start_gpu_load 1 $CURRENT_DURATION  # Reduzierte GPU in Mixed

    wait $MIXED_PID 2>/dev/null || true
    wait_gpu_load

    echo "Zyklus $cycle Ende: $(date -Iseconds)" >> "$LOG_FILE"
    echo "---" >> "$LOG_FILE"

    ((cycle++))

    if [ ${CYCLE_COUNT} -gt 0 ] && [ ${cycle} -gt ${CYCLE_COUNT} ]; then
        echo -e "${YELLOW}Zykluslimit erreicht.${NC}"
        break
    fi

    echo ""
done
