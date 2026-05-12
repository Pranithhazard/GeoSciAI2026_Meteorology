#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="$ROOT/configs/rain_latent_dyn_convgru_a5.yaml"
DEVICE=""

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
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

cd "$ROOT"
CMD=(poetry run python scripts/cache_rain_latents.py --config "$CONFIG")
if [[ -n "$DEVICE" ]]; then
  CMD+=(--device "$DEVICE")
fi
"${CMD[@]}"
