#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="$ROOT/configs/stage2b_latent_diffusion_a2_with_lrrain.yaml"
CHECKPOINT=""
DEVICE=""
GUIDANCE_SCALE=""
SAMPLING_STEPS=""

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
    --guidance-scale)
      GUIDANCE_SCALE="$2"
      shift 2
      ;;
    --sampling-steps)
      SAMPLING_STEPS="$2"
      shift 2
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
CMD=(poetry run python scripts/eval_latent_diffusion.py --config "$CONFIG" --checkpoint "$CHECKPOINT")
if [[ -n "$DEVICE" ]]; then
  CMD+=(--device "$DEVICE")
fi
if [[ -n "$GUIDANCE_SCALE" ]]; then
  CMD+=(--guidance-scale "$GUIDANCE_SCALE")
fi
if [[ -n "$SAMPLING_STEPS" ]]; then
  CMD+=(--sampling-steps "$SAMPLING_STEPS")
fi

"${CMD[@]}"
