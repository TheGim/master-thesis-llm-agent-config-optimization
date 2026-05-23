#!/usr/bin/env bash
#
# Re-run random sampling for S2 (moderate) scenario after broken run
# Usage: ./scripts/rerun_sampling_s2.sh <SESSION_TAG>
#
# Example: ./scripts/rerun_sampling_s2.sh 20260419_123456
#

set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}}")/.." && pwd)"
TARGET="postgresql"
SEED=42
LOAD_SCRIPT="scripts/load_scenario_moderate.sh"
LOAD_PID=""

cleanup() {
    if [[ -n "$LOAD_PID" ]]; then
        echo "Stopping load generator (PID $LOAD_PID)..."
        kill -TERM "$LOAD_PID" 2>/dev/null || true
        wait "$LOAD_PID" 2>/dev/null || true
    fi
}

trap cleanup EXIT

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <SESSION_TAG>"
    echo ""
    echo "Find your session tag in: results_final/postgresql/"
    ls -1 "${PROJECT_ROOT}/results_final/postgresql/" 2>/dev/null || echo "(no sessions found)"
    exit 1
fi

SESSION_TAG="$1"
SESSION_DIR="${PROJECT_ROOT}/results_final/${TARGET}/${SESSION_TAG}"
S2_DIR="${SESSION_DIR}/S2_moderate"

if [[ ! -d "$S2_DIR" ]]; then
    echo "ERROR: S2 directory not found: $S2_DIR"
    exit 1
fi

RUN_DIR="${S2_DIR}/runs/test_results/${TARGET}/run_01_full_no_pm"
BASELINE_DIR="${S2_DIR}/runs/baseline_results/${TARGET}"
RUN_META="${RUN_DIR}/run_meta.json"

if [[ ! -f "$RUN_META" ]]; then
    echo "ERROR: run_meta.json not found: $RUN_META"
    exit 1
fi

# Calculate time limit from original LLM run duration
TIME_LIMIT=$(python3 - "$RUN_META" <<'PY'
import json
import math
import sys
with open(sys.argv[1], "r") as f:
    data = json.load(f)
seconds = float(data.get("duration_seconds", 0) or 0)
print(max(1, math.ceil(seconds / 60)))
PY
)

echo "=========================================="
echo "Re-running S2 Random Sampling"
echo "=========================================="
echo "Session:     ${SESSION_TAG}"
echo "Run dir:     ${RUN_DIR}"
echo "Time limit:  ${TIME_LIMIT} minute(s)"
echo "Seed:        ${SEED}"
echo "=========================================="

# Remove old broken sampling results
OLD_SAMPLING=$(find "$BASELINE_DIR" -maxdepth 1 -type d -name 'sampling_*' 2>/dev/null | head -1)
if [[ -n "$OLD_SAMPLING" ]]; then
    echo "Removing old sampling: $OLD_SAMPLING"
    rm -rf "$OLD_SAMPLING"
fi

# Start load generator for S2 (moderate load)
LOAD_LOG="${S2_DIR}/load_generator_rerun.log"
echo "Starting load generator: ${LOAD_SCRIPT} with seed ${SEED}"
"${PROJECT_ROOT}/${LOAD_SCRIPT}" "${SEED}" >>"$LOAD_LOG" 2>&1 &
LOAD_PID=$!
sleep 5

if ! kill -0 "$LOAD_PID" 2>/dev/null; then
    echo "ERROR: Load generator exited early"
    exit 1
fi
echo "Load generator running (PID $LOAD_PID)"

# Run new sampling
echo "Starting new random sampling..."
python3 "${PROJECT_ROOT}/runs/run_random_sampling.py" \
    --target "$TARGET" \
    --time-limit "$TIME_LIMIT" \
    --run-dir "$RUN_DIR" \
    --seed "$SEED"

# Stop load generator
echo "Stopping load generator..."
kill -TERM "$LOAD_PID" 2>/dev/null || true
wait "$LOAD_PID" 2>/dev/null || true
LOAD_PID=""

# Find and move new sampling results
NEW_SAMPLING=$(find "${PROJECT_ROOT}/runs/baseline_results/${TARGET}" -maxdepth 1 -type d -name 'sampling_*' -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -1 | cut -d' ' -f2-)

if [[ -z "$NEW_SAMPLING" ]]; then
    echo "ERROR: Could not find new sampling directory"
    exit 1
fi

echo "Moving new sampling to: ${BASELINE_DIR}/$(basename "$NEW_SAMPLING")"
mv "$NEW_SAMPLING" "${BASELINE_DIR}/"

echo "=========================================="
echo "S2 Random Sampling Re-run Complete"
echo "Results: ${BASELINE_DIR}/$(basename "$NEW_SAMPLING")"
echo "=========================================="
