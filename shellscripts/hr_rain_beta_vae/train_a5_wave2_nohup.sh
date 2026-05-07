#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

bash shellscripts/hr_rain_beta_vae/train_nohup.sh \
  --config configs/repr_a5_vec100_plain_det.yaml \
  --device cuda:0
bash shellscripts/hr_rain_beta_vae/train_nohup.sh \
  --config configs/repr_a5_vec100_obs_det.yaml \
  --device cuda:1
bash shellscripts/hr_rain_beta_vae/train_nohup.sh \
  --config configs/repr_a5_vec100_plain_beta1em4.yaml \
  --device cuda:2
bash shellscripts/hr_rain_beta_vae/train_nohup.sh \
  --config configs/repr_a5_vec100_obs_beta1em4.yaml \
  --device cuda:3
