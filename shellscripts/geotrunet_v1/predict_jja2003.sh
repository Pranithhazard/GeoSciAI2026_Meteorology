#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="${1:-$ROOT/configs/geotrunet_v1_t8_metonly.yaml}"
CHECKPOINT="${2:-$ROOT/saved_models/geotrunet_v1_t8_metonly/best_jja_rmse.pt}"
ENSEMBLE_SIZE="${3:-}"

cd "$ROOT"

if [[ -n "$ENSEMBLE_SIZE" ]]; then
  poetry run python scripts/predict_jja2003.py --config "$CONFIG" --checkpoint "$CHECKPOINT" --ensemble-size "$ENSEMBLE_SIZE"
else
  poetry run python scripts/predict_jja2003.py --config "$CONFIG" --checkpoint "$CHECKPOINT"
fi
