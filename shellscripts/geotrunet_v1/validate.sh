#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="${1:-$ROOT/configs/geotrunet_v1_t8_metonly.yaml}"
CHECKPOINT="${2:-$ROOT/saved_models/geotrunet_v1_t8_metonly/best_jja_rmse.pt}"

cd "$ROOT"
poetry run python scripts/validate_checkpoint.py --config "$CONFIG" --checkpoint "$CHECKPOINT"
