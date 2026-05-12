#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="$ROOT/configs/lg0_a5_latent_ddpm_current_lrrain.yaml"
DEVICE=""
RESUME=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --device)
      DEVICE="$2"
      shift 2
      ;;
    --resume)
      RESUME="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

cd "$ROOT"
RUN_NAME=$(poetry run python - "$CONFIG" <<'PY'
import sys
import yaml
with open(sys.argv[1], "r", encoding="utf-8") as handle:
    print(yaml.safe_load(handle)["run_name"])
PY
)
LOG_DIR="$ROOT/work/experiments/${RUN_NAME}/logs"
mkdir -p "$LOG_DIR"
STAMP=$(date -u +"%Y%m%dT%H%M%SZ")
LOG_PATH="${LOG_DIR}/train_${STAMP}.log"

CMD=(bash "$ROOT/shellscripts/a5_latent_generative/train.sh" --config "$CONFIG")
if [[ -n "$DEVICE" ]]; then
  CMD+=(--device "$DEVICE")
fi
if [[ -n "$RESUME" ]]; then
  CMD+=(--resume "$RESUME")
fi

echo "Logging to ${LOG_PATH}"
nohup "${CMD[@]}" >"$LOG_PATH" 2>&1 &
echo $!
