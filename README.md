# GeoSciAI2026

PyTorch-first research workspace for the GeoSciAI2026 precipitation downscaling challenge.

## Layout

- `data/lr_data/`, `data/hr_data/`: challenge data kept in-place under `data/`.
- `sample_codes/`: organizer-provided reference scripts kept untouched.
- `cGAN-main/`: bundled TensorFlow/Keras Harris-style reference code.
- `papers/`: bundled paper PDFs.
- `docs/`: markdown documentation, context, brainstorming, and setup notes.
- `notebooks/`: exploratory Jupyter notebooks.
- `work/`: generated figures, logs, metrics, and experiment outputs.
- `saved_models/`: saved checkpoints and weight files.
- `src/geosciai2026/`: new local Python package for data, models, training, and eval.
- `scripts/`: runnable project Python entrypoints.
- `shellscripts/`: shell wrappers for training, validation, and prediction runs.
- `configs/`: YAML experiment configs.
- `tests/`: smoke tests for the local PyTorch stack.

## First useful commands

```bash
make check-gpu
make visualize-data
make test
```

## Training flow

You can use either the Makefile or the shell wrappers.

```bash
make train
make validate
make predict
```

```bash
bash shellscripts/train_wgangp.sh
bash shellscripts/validate_checkpoint.sh
bash shellscripts/predict_jja2003.sh
```

The shell wrappers are useful when you want to swap configs or checkpoints on the fly:

```bash
bash shellscripts/train_wgangp.sh configs/wgangp_v1.yaml
bash shellscripts/train_wgangp.sh configs/wgangp_v1.yaml saved_models/wgangp_v1/last.pt
bash shellscripts/validate_checkpoint.sh configs/wgangp_v1.yaml saved_models/wgangp_v1/best_jja_rmse.pt
bash shellscripts/predict_jja2003.sh configs/wgangp_v1.yaml saved_models/wgangp_v1/best_jja_rmse.pt 16
```

Generated experiment outputs are written to `work/experiments/<run_name>/`.
Saved checkpoints are written to `saved_models/<run_name>/`.
