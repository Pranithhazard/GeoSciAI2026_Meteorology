#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="$ROOT/configs/ld0_a5_resnet_current_lrrain.yaml"
CHECKPOINT=""
DEVICE=""
SAVE_ARRAYS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --checkpoint)
      CHECKPOINT="$2"
      shift 2
      ;;
    --device)
      DEVICE="$2"
      shift 2
      ;;
    --save-arrays)
      SAVE_ARRAYS=1
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -z "$CHECKPOINT" ]]; then
  echo "--checkpoint is required" >&2
  exit 1
fi

cd "$ROOT"
CMD=(poetry run python scripts/eval_latent_downscaler.py --config "$CONFIG" --checkpoint "$CHECKPOINT")
if [[ -n "$DEVICE" ]]; then
  CMD+=(--device "$DEVICE")
fi
if [[ "$SAVE_ARRAYS" -eq 1 ]]; then
  CMD+=(--save-arrays)
fi
"${CMD[@]}"
