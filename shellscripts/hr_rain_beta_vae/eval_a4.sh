#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CHECKPOINT="$ROOT/saved_models/betavae_hr_rain_topo_a4/best_jja_rmse.pt"
DEVICE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --checkpoint)
      CHECKPOINT="$2"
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
CMD=(poetry run python scripts/eval_hr_rain_beta_vae.py --config "$ROOT/configs/betavae_hr_rain_topo_a4.yaml" --checkpoint "$CHECKPOINT")
if [[ -n "$DEVICE" ]]; then
  CMD+=(--device "$DEVICE")
fi
cd "$ROOT"
"${CMD[@]}"
