#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="$ROOT/configs/lrmet_vae_sp10_beta1em2.yaml"
CHECKPOINT=""
DEVICE=""
SAVE_ARRAYS=false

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
      SAVE_ARRAYS=true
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
CMD=(poetry run python scripts/eval_lr_meteorology_vae.py --config "$CONFIG" --checkpoint "$CHECKPOINT")
if [[ -n "$DEVICE" ]]; then
  CMD+=(--device "$DEVICE")
fi
if [[ "$SAVE_ARRAYS" == true ]]; then
  CMD+=(--save-arrays)
fi
"${CMD[@]}"
