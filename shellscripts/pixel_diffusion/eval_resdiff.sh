#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="$ROOT/configs/pixel_resdiff_v1.yaml"
CHECKPOINT=""
DEVICE=""
SAMPLER=""
SAMPLING_STEPS=""
NUM_SAMPLES=""
SAMPLING_SEED=""
SAMPLE_RESIDUAL_CLIP=""
RESIDUAL_SCALE=""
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
    --sampler)
      SAMPLER="$2"
      shift 2
      ;;
    --sampling-steps)
      SAMPLING_STEPS="$2"
      shift 2
      ;;
    --num-samples)
      NUM_SAMPLES="$2"
      shift 2
      ;;
    --sampling-seed)
      SAMPLING_SEED="$2"
      shift 2
      ;;
    --sample-residual-clip)
      SAMPLE_RESIDUAL_CLIP="$2"
      shift 2
      ;;
    --residual-scale)
      RESIDUAL_SCALE="$2"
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
CMD=(poetry run python scripts/eval_pixel_resdiff.py --config "$CONFIG" --checkpoint "$CHECKPOINT")
if [[ -n "$DEVICE" ]]; then
  CMD+=(--device "$DEVICE")
fi
if [[ -n "$SAMPLER" ]]; then
  CMD+=(--sampler "$SAMPLER")
fi
if [[ -n "$SAMPLING_STEPS" ]]; then
  CMD+=(--sampling-steps "$SAMPLING_STEPS")
fi
if [[ -n "$NUM_SAMPLES" ]]; then
  CMD+=(--num-samples "$NUM_SAMPLES")
fi
if [[ -n "$SAMPLING_SEED" ]]; then
  CMD+=(--sampling-seed "$SAMPLING_SEED")
fi
if [[ -n "$SAMPLE_RESIDUAL_CLIP" ]]; then
  CMD+=(--sample-residual-clip "$SAMPLE_RESIDUAL_CLIP")
fi
if [[ -n "$RESIDUAL_SCALE" ]]; then
  CMD+=(--residual-scale "$RESIDUAL_SCALE")
fi
if [[ "$SAVE_ARRAYS" == true ]]; then
  CMD+=(--save-arrays)
fi

"${CMD[@]}"
