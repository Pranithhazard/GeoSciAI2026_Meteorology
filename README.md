# GeoSciAI2026 Meteorology

Research code for GeoSciAI2026 precipitation and meteorology experiments.

The project started as a precipitation downscaling workspace and has evolved into a compact playground for:

- HR rain autoencoders and beta-VAEs
- latent representation learning
- LR meteorology state compression
- latent diffusion and pixel diffusion diagnostics
- future compact dynamics models

## Repository Layout

- `src/geosciai2026/`: core Python package
- `configs/`: experiment YAML configs
- `scripts/`: Python training/evaluation entrypoints
- `shellscripts/`: shell wrappers for launching runs
- `notebooks/`: visualization and inspection notebooks
- `tests/`: smoke tests and regression tests
- `sample_codes/`: original small reference/sample scripts

## Setup

Install dependencies with Poetry:

```bash
poetry install
```

Run tests:

```bash
poetry run ruff check src scripts tests
make test
```

## Common Commands

Train an HR-rain beta-VAE:

```bash
bash shellscripts/hr_rain_beta_vae/train_nohup.sh \
  --config configs/repr_a5_sp10_obs_beta1em2.yaml \
  --device cuda:0
```

Evaluate an HR-rain beta-VAE:

```bash
bash shellscripts/hr_rain_beta_vae/eval.sh \
  --config configs/repr_a5_sp10_obs_beta1em2.yaml \
  --checkpoint saved_models/repr_a5_sp10_obs_beta1em2/best_jja_rmse.pt \
  --device cuda:0
```

Train the LR meteorology VAE beta sweep:

```bash
bash shellscripts/lr_meteorology_vae/train_wave1_nohup.sh
```

Evaluate an LR meteorology VAE:

```bash
bash shellscripts/lr_meteorology_vae/eval.sh \
  --config configs/lrmet_vae_sp10_beta1em3.yaml \
  --checkpoint saved_models/lrmet_vae_sp10_beta1em3/best_jja_rmse.pt \
  --device cuda:0 \
  --save-arrays
```

## Outputs

- experiment logs/metrics: `work/experiments/<run_name>/`
- checkpoints: `saved_models/<run_name>/`
- notebooks can be used for visual inspection after training

## Notes

This is an active research codebase. Some branches are retained because they produced useful negative results, not because they are recommended final models.
