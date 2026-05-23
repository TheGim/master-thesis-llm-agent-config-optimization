#!/usr/bin/env bash

set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="nginx"
DEFAULT_RESULTS_ROOT="${PROJECT_ROOT}/results_final"
DEFAULT_SCENARIOS="S1,S2,S3"
DEFAULT_SEED=42

RESULTS_ROOT="$DEFAULT_RESULTS_ROOT"
SCENARIOS="$DEFAULT_SCENARIOS"
SEED="$DEFAULT_SEED"
SESSION_TAG="$(date +%Y%m%d_%H%M%S)"
DRY_RUN=0

TEST_RESULTS_DIR="${PROJECT_ROOT}/runs/test_results/${TARGET}"
BASELINE_RESULTS_DIR="${PROJECT_ROOT}/runs/baseline_results/${TARGET}"

CURRENT_LOAD_PID=""
CURRENT_LOAD_NAME=""
SUDO_KEEPALIVE_PID=""

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Automates the full Nginx experiment matrix:
  S1 idle
  S2 moderate load
  S3 high load

Options:
  --seed N              Seed for load scripts (default: ${DEFAULT_SEED})
  --scenarios LIST      Comma-separated list: S1,S2,S3 (default: ${DEFAULT_SCENARIOS})
                        Examples:
                          --scenarios S1,S2,S3   Run all scenarios (default)
                          --scenarios S2,S3      Skip S1, start from S2
                          --scenarios S3         Only run S3
  --results-root PATH   Base directory for final archived results
  --session-tag TAG     Custom session directory name (use existing tag to resume)
  --dry-run             Print commands without executing them
  --help                Show this help

Resume Examples:
  # If S1 completed but S2 failed, resume with:
  $(basename "$0") --session-tag <existing_tag> --scenarios S2,S3

  # If S1 and S2 completed but S3 failed, resume with:
  $(basename "$0") --session-tag <existing_tag> --scenarios S3
EOF
}

log() {
    printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

fail() {
    log "ERROR: $*"
    exit 1
}

run_cmd() {
    log "\$ $*"
    if [[ "$DRY_RUN" -eq 0 ]]; then
        "$@"
    fi
}

require_command() {
    local cmd="$1"
    command -v "$cmd" >/dev/null 2>&1 || fail "Required command not found: $cmd"
}

find_new_dir_since() {
    local parent_dir="$1"
    local pattern="$2"
    local marker_file="$3"

    find "$parent_dir" -maxdepth 1 -mindepth 1 -type d -name "$pattern" -newer "$marker_file" -print | sort | tail -n 1
}

stop_load_generator() {
    if [[ -n "$CURRENT_LOAD_PID" ]]; then
        log "Stopping load generator ${CURRENT_LOAD_NAME} (PID ${CURRENT_LOAD_PID})"
        kill -TERM "$CURRENT_LOAD_PID" 2>/dev/null || true
        wait "$CURRENT_LOAD_PID" 2>/dev/null || true
        CURRENT_LOAD_PID=""
        CURRENT_LOAD_NAME=""
    fi
}

stop_nginx_containers() {
    log "Stopping any running Nginx containers..."
    # Stop known container names
    docker stop nginx 2>/dev/null || true
    docker rm nginx 2>/dev/null || true
    docker stop nginx_default_baseline 2>/dev/null || true
    docker rm nginx_default_baseline 2>/dev/null || true
    docker stop nginx_baseline 2>/dev/null || true
    docker rm nginx_baseline 2>/dev/null || true
    # Stop any containers with nginx in name (dynamic names like deploy-nginx-1)
    for container in $(docker ps -a --format '{{.Names}}' 2>/dev/null | grep -iE 'nginx' || true); do
        docker stop "$container" 2>/dev/null || true
        docker rm "$container" 2>/dev/null || true
    done
}

stop_sudo_keepalive() {
    if [[ -n "$SUDO_KEEPALIVE_PID" ]]; then
        kill "$SUDO_KEEPALIVE_PID" 2>/dev/null || true
        wait "$SUDO_KEEPALIVE_PID" 2>/dev/null || true
        SUDO_KEEPALIVE_PID=""
    fi
}

start_sudo_keepalive() {
    require_command sudo

    log "Requesting sudo credentials upfront"
    sudo -k
    sudo -v

    (
        while true; do
            sleep 60
            sudo -n -v >/dev/null 2>&1 || exit 0
        done
    ) &
    SUDO_KEEPALIVE_PID=$!
}

run_with_optional_load() {
    local load_script="$1"
    local step_name="$2"
    shift 2

    if [[ "$load_script" != "none" ]]; then
        [[ -x "${PROJECT_ROOT}/${load_script}" ]] || fail "Load script is missing or not executable: ${PROJECT_ROOT}/${load_script}"
        log "Starting load generator ${load_script} with seed ${SEED} for ${step_name}"
        "${PROJECT_ROOT}/${load_script}" "${SEED}" >>"$CURRENT_SCENARIO_LOAD_LOG" 2>&1 &
        CURRENT_LOAD_PID=$!
        CURRENT_LOAD_NAME="$load_script"
        sleep 5
        kill -0 "$CURRENT_LOAD_PID" 2>/dev/null || fail "Load generator exited early: ${load_script}"
    fi

    "$@"

    if [[ "$load_script" != "none" ]]; then
        stop_load_generator
    fi
}

cleanup() {
    stop_load_generator
    stop_nginx_containers
    stop_sudo_keepalive
}

trap cleanup EXIT

stash_existing_test_results() {
    local stash_dir="$1"
    local dest_path

    if [[ ! -d "$TEST_RESULTS_DIR" ]]; then
        return
    fi

    if [[ -z "$(find "$TEST_RESULTS_DIR" -mindepth 1 -print -quit 2>/dev/null)" ]]; then
        return
    fi

    mkdir -p "$stash_dir"
    dest_path="$stash_dir/test_results_${TARGET}_preexisting"

    if [[ -e "$dest_path" ]]; then
        dest_path="${dest_path}_$(date +%Y%m%d_%H%M%S)"
    fi

    log "Stashing existing test results from ${TEST_RESULTS_DIR}"
    run_cmd mv "$TEST_RESULTS_DIR" "$dest_path"
}

compute_time_limit_minutes() {
    local run_meta_path="$1"

    python3 - "$run_meta_path" <<'PY'
import json
import math
import sys

with open(sys.argv[1], "r", encoding="utf-8") as handle:
    data = json.load(handle)

seconds = float(data.get("duration_seconds", 0) or 0)
minutes = max(1, math.ceil(seconds / 60))
print(minutes)
PY
}

write_scenario_metadata() {
    local scenario_dir="$1"
    local scenario_key="$2"
    local scenario_label="$3"
    local load_script="$4"
    local time_limit_minutes="$5"
    local default_dir_name="$6"
    local sampling_dir_name="$7"

    local run_meta_path="${scenario_dir}/runs/test_results/${TARGET}/run_01_full_no_pm/run_meta.json"

    python3 - "$scenario_dir/scenario_meta.json" \
        "$TARGET" "$scenario_key" "$scenario_label" "$SEED" "$SESSION_TAG" \
        "$load_script" "$time_limit_minutes" "$default_dir_name" "$sampling_dir_name" "$run_meta_path" <<'PY'
import json
import sys
from pathlib import Path

out_path = Path(sys.argv[1])
run_meta_path = Path(sys.argv[11])
run_meta = {}

if run_meta_path.exists():
    with run_meta_path.open("r", encoding="utf-8") as handle:
        run_meta = json.load(handle)

payload = {
    "target": sys.argv[2],
    "scenario": sys.argv[3],
    "label": sys.argv[4],
    "seed": int(sys.argv[5]),
    "session_tag": sys.argv[6],
    "load_script": sys.argv[7] if sys.argv[7] != "none" else None,
    "sampling_time_limit_minutes": int(sys.argv[8]),
    "artifacts": {
        "default_baseline_dir": sys.argv[9],
        "sampling_dir": sys.argv[10],
        "llm_run_dir": str(run_meta.get("output_dir", "")),
    },
    "llm_full_run_duration_seconds": run_meta.get("duration_seconds"),
}

out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
PY
}

run_scenario() {
    local scenario_key="$1"
    local scenario_label="$2"
    local load_script="$3"

    local scenario_dir="${SESSION_DIR}/${scenario_key}_${scenario_label}"
    local runs_archive_dir="${scenario_dir}/runs"
    local scenario_baseline_dir="${runs_archive_dir}/baseline_results/${TARGET}"
    local scenario_test_dir="${runs_archive_dir}/test_results"
    local load_log_path="${scenario_dir}/load_generator.log"
    local preexisting_dir="${SESSION_DIR}/preexisting/${scenario_key}_${scenario_label}"

    # Check if scenario already completed
    if [[ -f "${scenario_dir}/scenario_meta.json" ]]; then
        log "Scenario ${scenario_key} already completed (scenario_meta.json exists), skipping..."
        return
    fi

    mkdir -p "$scenario_baseline_dir" "$scenario_test_dir"
    stash_existing_test_results "$preexisting_dir"

    log "=========================================="
    log "Starting ${scenario_key} (${scenario_label})"
    log "=========================================="

    if [[ "$DRY_RUN" -eq 1 ]]; then
        if [[ "$load_script" != "none" ]]; then
            log "Would start ${load_script} with seed ${SEED} separately for default baseline, LLM run, and random sampling"
        fi
        log "Would run default baseline, full ${TARGET} test suite, extract runtime, run random sampling, and archive results to ${scenario_dir}"
        return
    fi

    CURRENT_SCENARIO_LOAD_LOG="$load_log_path"
    : >"$CURRENT_SCENARIO_LOAD_LOG"

    local default_marker
    default_marker="$(mktemp)"

    run_with_optional_load \
        "$load_script" \
        "default baseline" \
        python3 "${PROJECT_ROOT}/runs/run_default_baseline.py" --target "$TARGET"

    local default_dir
    default_dir="$(find_new_dir_since "$BASELINE_RESULTS_DIR" 'default_*' "$default_marker")"
    rm -f "$default_marker"
    [[ -n "$default_dir" ]] || fail "Could not detect newly created default baseline directory"

    run_with_optional_load \
        "$load_script" \
        "LLM test suite" \
        python3 "${PROJECT_ROOT}/runs/tests/test_${TARGET}.py"

    local full_run_meta="${TEST_RESULTS_DIR}/run_01_full_no_pm/run_meta.json"
    [[ -f "$full_run_meta" ]] || fail "Expected run metadata missing: ${full_run_meta}"

    local time_limit_minutes
    time_limit_minutes="$(compute_time_limit_minutes "$full_run_meta")"
    log "Derived random sampling time limit: ${time_limit_minutes} minute(s)"

    local sampling_marker
    sampling_marker="$(mktemp)"

    run_with_optional_load \
        "$load_script" \
        "random sampling" \
        python3 "${PROJECT_ROOT}/runs/run_random_sampling.py" \
            --target "$TARGET" \
            --time-limit "$time_limit_minutes" \
            --run-dir "${TEST_RESULTS_DIR}/run_01_full_no_pm" \
            --seed "$SEED"

    local sampling_dir
    sampling_dir="$(find_new_dir_since "$BASELINE_RESULTS_DIR" 'sampling_*' "$sampling_marker")"
    rm -f "$sampling_marker"
    [[ -n "$sampling_dir" ]] || fail "Could not detect newly created sampling directory"

    run_cmd mv "$default_dir" "${scenario_baseline_dir}/$(basename "$default_dir")"
    run_cmd mv "$sampling_dir" "${scenario_baseline_dir}/$(basename "$sampling_dir")"
    run_cmd mv "$TEST_RESULTS_DIR" "${scenario_test_dir}/${TARGET}"

    if [[ -f "${PROJECT_ROOT}/logs/load_moderate_seed_${SEED}.log" && "$scenario_key" == "S2" ]]; then
        run_cmd cp "${PROJECT_ROOT}/logs/load_moderate_seed_${SEED}.log" "${scenario_dir}/load_seed_log.txt"
    fi

    if [[ -f "${PROJECT_ROOT}/logs/load_high_seed_${SEED}.log" && "$scenario_key" == "S3" ]]; then
        run_cmd cp "${PROJECT_ROOT}/logs/load_high_seed_${SEED}.log" "${scenario_dir}/load_seed_log.txt"
    fi

    write_scenario_metadata \
        "$scenario_dir" \
        "$scenario_key" \
        "$scenario_label" \
        "$load_script" \
        "$time_limit_minutes" \
        "$(basename "$default_dir")" \
        "$(basename "$sampling_dir")"

    # Stop containers before next scenario
    stop_nginx_containers

    log "=========================================="
    log "Completed ${scenario_key} (${scenario_label})"
    log "=========================================="
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --seed)
            SEED="$2"
            shift 2
            ;;
        --scenarios)
            SCENARIOS="$2"
            shift 2
            ;;
        --results-root)
            RESULTS_ROOT="$2"
            shift 2
            ;;
        --session-tag)
            SESSION_TAG="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            usage
            fail "Unknown argument: $1"
            ;;
    esac
done

SESSION_DIR="${RESULTS_ROOT}/${TARGET}/${SESSION_TAG}"
mkdir -p "$SESSION_DIR"

log "=========================================="
log "Nginx Load Matrix Test Suite"
log "=========================================="
log "Session:    ${SESSION_TAG}"
log "Scenarios:  ${SCENARIOS}"
log "Seed:       ${SEED}"
log "Output:     ${SESSION_DIR}"
log "=========================================="

require_command python3
require_command find
require_command mv
require_command docker
require_command wrk

if [[ "$SCENARIOS" == *"S2"* || "$SCENARIOS" == *"S3"* ]]; then
    require_command stress-ng
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
    start_sudo_keepalive
fi

IFS=',' read -r -a scenario_list <<< "$SCENARIOS"

# Only write session meta if it doesn't exist (for resume support)
if [[ ! -f "$SESSION_DIR/session_meta.json" ]]; then
    python3 - "$SESSION_DIR/session_meta.json" "$TARGET" "$SEED" "$SESSION_TAG" "$SCENARIOS" <<'PY'
import json
import sys
from pathlib import Path

payload = {
    "target": sys.argv[2],
    "seed": int(sys.argv[3]),
    "session_tag": sys.argv[4],
    "requested_scenarios": sys.argv[5].split(","),
}

Path(sys.argv[1]).write_text(json.dumps(payload, indent=2), encoding="utf-8")
PY
fi

for scenario in "${scenario_list[@]}"; do
    case "$scenario" in
        S1)
            run_scenario "S1" "idle" "none"
            ;;
        S2)
            run_scenario "S2" "moderate" "scripts/load_scenario_moderate.sh"
            ;;
        S3)
            run_scenario "S3" "high" "scripts/load_scenario_high.sh"
            ;;
        *)
            fail "Unsupported scenario key: ${scenario}"
            ;;
    esac
done

log "=========================================="
log "All requested scenarios finished"
log "Archived results: ${SESSION_DIR}"
log "=========================================="
