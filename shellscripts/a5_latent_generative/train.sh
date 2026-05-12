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
CMD=(poetry run python scripts/train_a5_latent_generator.py --config "$CONFIG")
if [[ -n "$DEVICE" ]]; then
  CMD+=(--device "$DEVICE")
fi
if [[ -n "$RESUME" ]]; then
  CMD+=(--resume "$RESUME")
fi

PYTHONPATH=src "${CMD[@]}"
