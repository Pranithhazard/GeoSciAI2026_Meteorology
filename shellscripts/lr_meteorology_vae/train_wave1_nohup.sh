#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

bash shellscripts/lr_meteorology_vae/train_nohup.sh --config configs/lrmet_vae_sp10_beta1em3.yaml --device cuda:0
bash shellscripts/lr_meteorology_vae/train_nohup.sh --config configs/lrmet_vae_sp10_beta1em2.yaml --device cuda:1
bash shellscripts/lr_meteorology_vae/train_nohup.sh --config configs/lrmet_vae_sp10_beta5em2.yaml --device cuda:2
bash shellscripts/lr_meteorology_vae/train_nohup.sh --config configs/lrmet_vae_sp10_beta1em1.yaml --device cuda:3
