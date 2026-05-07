#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "$ROOT/shellscripts/hr_rain_beta_vae/train_nohup.sh" --config "$ROOT/configs/betavae_hr_rain_topo_a4.yaml" "$@"
