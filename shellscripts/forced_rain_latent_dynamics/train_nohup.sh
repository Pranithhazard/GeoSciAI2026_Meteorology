#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="$ROOT/configs/rain_latent_forced_convgru_a5_nomix.yaml"
RESUME=""
DEVICE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --resume)
      RESUME="$2"
      shift 2
      ;;
    --device)
      DEVICE="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

cd "$ROOT"
RUN_NAME="$(poetry run python - <<'PY' "$CONFIG"
from pathlib import Path
import sys
import yaml
config_path = Path(sys.argv[1])
with config_path.open('r', encoding='utf-8') as handle:
    cfg = yaml.safe_load(handle)
print(cfg.get('run_name', 'unnamed_run'))
PY
)"
LOG_DIR="$ROOT/work/experiments/$RUN_NAME/logs"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_PATH="$LOG_DIR/train_${TIMESTAMP}.log"
PID_PATH="$LOG_DIR/train_${TIMESTAMP}.pid"
mkdir -p "$LOG_DIR"

CMD=(poetry run python scripts/train_forced_rain_latent_dynamics.py --config "$CONFIG")
if [[ -n "$RESUME" ]]; then
  CMD+=(--resume "$RESUME")
fi
if [[ -n "$DEVICE" ]]; then
  CMD+=(--device "$DEVICE")
fi

nohup "${CMD[@]}" > "$LOG_PATH" 2>&1 &
PID="$!"
printf '%s\n' "$PID" > "$PID_PATH"

echo "Started forced rain latent dynamics training in background"
echo "PID: $PID"
echo "Log: $LOG_PATH"
echo "PID file: $PID_PATH"
