#!/usr/bin/env bash

set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION_TAG="final2"
SEED=42
RUN_EXTRACT=1

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Rerun nginx random sampling for S3_high using the archived full-run snapshot,
replace the old sampling artifacts in results_final, and optionally refresh CSVs.

Options:
  --session-tag TAG   Results session tag (default: ${SESSION_TAG})
  --seed N            Seed for the S3 load generator and sampler (default: ${SEED})
  --skip-extract      Do not rerun scripts/extract_analysis_data.py afterwards
  --help              Show this help
EOF
}

fail() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

stop_nginx_containers() {
    docker stop nginx nginx_baseline nginx_default_baseline 2>/dev/null || true
    docker rm nginx nginx_baseline nginx_default_baseline 2>/dev/null || true
    while IFS= read -r container; do
        [[ -n "$container" ]] || continue
        docker stop "$container" 2>/dev/null || true
        docker rm "$container" 2>/dev/null || true
    done < <(docker ps -a --format '{{.Names}}' 2>/dev/null | grep -iE '(^nginx$|nginx)' || true)
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --session-tag)
            SESSION_TAG="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --skip-extract)
            RUN_EXTRACT=0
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

SCENARIO_DIR="${PROJECT_ROOT}/results_final/nginx/${SESSION_TAG}/S3_high"
SCENARIO_META="${SCENARIO_DIR}/scenario_meta.json"
RUN_DIR_ARCHIVE="${SCENARIO_DIR}/runs/test_results/nginx/run_01_full_no_pm"
BASELINE_DIR="${SCENARIO_DIR}/runs/baseline_results/nginx"
LOAD_SCRIPT="${PROJECT_ROOT}/scripts/load_scenario_high.sh"

[[ -f "$SCENARIO_META" ]] || fail "Missing scenario metadata: ${SCENARIO_META}"
[[ -d "$RUN_DIR_ARCHIVE" ]] || fail "Missing archived full run: ${RUN_DIR_ARCHIVE}"
[[ -x "$LOAD_SCRIPT" ]] || fail "Load script not executable: ${LOAD_SCRIPT}"

TIME_LIMIT_MINUTES="$(
python3 - "$SCENARIO_META" <<'PY'
import json
import sys
with open(sys.argv[1], "r", encoding="utf-8") as handle:
    data = json.load(handle)
print(int(data["sampling_time_limit_minutes"]))
PY
)"

OLD_SAMPLING_DIR_NAME="$(
python3 - "$SCENARIO_META" <<'PY'
import json
import sys
with open(sys.argv[1], "r", encoding="utf-8") as handle:
    data = json.load(handle)
print(data.get("artifacts", {}).get("sampling_dir", ""))
PY
)"

TMP_RUN_DIR="$(mktemp -d /tmp/nginx_s3_sampling.XXXXXX)"
LOAD_PID=""
MARKER_FILE="$(mktemp)"
NEW_SAMPLING_DIR=""
LOAD_LOG_PATH="${SCENARIO_DIR}/rerun_s3_sampling_load.log"

cleanup() {
    if [[ -n "$LOAD_PID" ]]; then
        kill -TERM "$LOAD_PID" 2>/dev/null || true
        wait "$LOAD_PID" 2>/dev/null || true
    fi
    stop_nginx_containers
    rm -f "$MARKER_FILE"
    rm -rf "$TMP_RUN_DIR"
}

trap cleanup EXIT

printf '[rerun] restoring clean sampling workspace from %s\n' "$RUN_DIR_ARCHIVE"
cp -a "${RUN_DIR_ARCHIVE}/." "$TMP_RUN_DIR/"

python3 - "$TMP_RUN_DIR" "${RUN_DIR_ARCHIVE}/agent_configuration.json" <<'PY'
import json
import sys
from pathlib import Path

tmp_run_dir = Path(sys.argv[1])
agent_configuration_path = Path(sys.argv[2])

with agent_configuration_path.open("r", encoding="utf-8") as handle:
    snapshot = json.load(handle)

(tmp_run_dir / "agent_configuration.json").write_text(
    json.dumps(snapshot, indent=2),
    encoding="utf-8",
)

for config_file in snapshot.get("config_files", []):
    raw_path = config_file.get("path")
    content = config_file.get("content")
    if not raw_path or content is None:
        continue

    path = Path(raw_path)
    parts = list(path.parts)
    if "deploy" in parts:
        deploy_index = parts.index("deploy")
        relative_path = Path(*parts[deploy_index + 1:])
    else:
        relative_path = Path(path.name)

    dest = tmp_run_dir / "deploy" / relative_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
PY

printf '[rerun] starting S3 load generator with seed %s\n' "$SEED"
: > "$LOAD_LOG_PATH"
"$LOAD_SCRIPT" "$SEED" >>"$LOAD_LOG_PATH" 2>&1 &
LOAD_PID=$!
sleep 5
kill -0 "$LOAD_PID" 2>/dev/null || fail "S3 load generator exited early"

printf '[rerun] running random sampling for %s minute(s)\n' "$TIME_LIMIT_MINUTES"
python3 "${PROJECT_ROOT}/runs/run_random_sampling.py" \
    --target nginx \
    --time-limit "$TIME_LIMIT_MINUTES" \
    --run-dir "$TMP_RUN_DIR" \
    --seed "$SEED"

kill -TERM "$LOAD_PID" 2>/dev/null || true
wait "$LOAD_PID" 2>/dev/null || true
LOAD_PID=""

NEW_SAMPLING_DIR="$(find "${PROJECT_ROOT}/runs/baseline_results/nginx" -maxdepth 1 -mindepth 1 -type d -name 'sampling_*' -newer "$MARKER_FILE" | sort | tail -n1)"
[[ -n "$NEW_SAMPLING_DIR" ]] || fail "Could not detect new sampling directory"

if [[ -n "$OLD_SAMPLING_DIR_NAME" && -d "${BASELINE_DIR}/${OLD_SAMPLING_DIR_NAME}" ]]; then
    BACKUP_DIR="${BASELINE_DIR}/backup_${OLD_SAMPLING_DIR_NAME}_$(date +%Y%m%d_%H%M%S)"
    printf '[rerun] backing up old sampling dir to %s\n' "$BACKUP_DIR"
    mv "${BASELINE_DIR}/${OLD_SAMPLING_DIR_NAME}" "$BACKUP_DIR"
fi

DEST_SAMPLING_DIR="${BASELINE_DIR}/$(basename "$NEW_SAMPLING_DIR")"
printf '[rerun] replacing sampling artifact with %s\n' "$DEST_SAMPLING_DIR"
mv "$NEW_SAMPLING_DIR" "$DEST_SAMPLING_DIR"

python3 - "$SCENARIO_META" "$(basename "$DEST_SAMPLING_DIR")" <<'PY'
import json
import sys
from pathlib import Path

meta_path = Path(sys.argv[1])
sampling_dir_name = sys.argv[2]

with meta_path.open("r", encoding="utf-8") as handle:
    data = json.load(handle)

data.setdefault("artifacts", {})["sampling_dir"] = sampling_dir_name

with meta_path.open("w", encoding="utf-8") as handle:
    json.dump(data, handle, indent=2)
    handle.write("\n")
PY

if [[ "$RUN_EXTRACT" -eq 1 ]]; then
    printf '[rerun] refreshing analysis_output via extract_analysis_data.py\n'
    python3 "${PROJECT_ROOT}/scripts/extract_analysis_data.py"
fi

printf '[rerun] done: %s\n' "$DEST_SAMPLING_DIR"
