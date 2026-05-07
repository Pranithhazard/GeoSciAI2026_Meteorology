# GeoSciAI2026 Dev Setup

This directory now contains a minimal standalone devcontainer and Python project setup for the GeoSciAI2026 precipitation downscaling project.

## Files

- `.devcontainer/devcontainer.json`: VS Code Dev Containers configuration with NVIDIA GPU access.
- `.devcontainer/Dockerfile`: lightweight Python 3.11 container image with Poetry installed.
- `pyproject.toml`: Python dependencies for PyTorch-based research, notebooks, linting, and tests.
- `.dockerignore`: keeps large data and artifacts out of image builds.
- `Makefile`: a few common local commands.

## Recommended standalone repo layout

A practical starting point for the new standalone repository is:

```text
GeoSciAI2026/
  .devcontainer/
  configs/
  notebooks/
  scripts/
  src/geosciai2026/
  tests/
  .dockerignore
  Makefile
  pyproject.toml
  README-dev.md
```

Keep large datasets outside git. If you want them inside the repo directory on the server, use a `data/` directory and keep it ignored.

## Using this in a standalone project

1. Copy the following into the root of the new standalone repository:
   - `.devcontainer/`
   - `pyproject.toml`
   - `.dockerignore`
   - `Makefile`
   - `README-dev.md`
2. Open the new repository in VS Code.
3. Run `Dev Containers: Reopen in Container`.
4. Let the post-create step run `poetry install --with dev --no-root`.
5. Verify the environment with `make check-gpu`.

## Expected host requirements

The host server needs:

- NVIDIA drivers installed
- NVIDIA Container Toolkit configured for Docker
- VS Code Remote Containers / Dev Containers workflow available

This container assumes GPU passthrough comes from the host. It does not install host drivers.

## Common commands

Use the `Makefile` for the most common tasks:

```bash
make install
make check-gpu
make lab
make lint
make format
make test
```

## Notes on framework choice

The bundled Harris-style reference code in `cGAN-main/` is TensorFlow/Keras-based. This standalone environment is intentionally PyTorch-first.

That means:

- use the Harris code mainly as an architectural and loss-design reference
- do not expect the current standalone environment to run `cGAN-main/` unchanged
- if you later need to execute the original TensorFlow code directly, make that a separate legacy environment

## First practical milestone

A sensible first implementation sequence is:

1. load and validate all `.npz` files
2. compute train-only normalization statistics
3. implement a deterministic baseline
4. add a conditional WGAN-GP model
5. track validation RMSE on 1998, especially JJA 1998

## Quick sanity checks after container build

```bash
make check-gpu
poetry run python -c "import numpy as np; import torch; print(np.__version__); print(torch.__version__)"
poetry run python -c "import numpy as np; x=np.load('lr_data/rain_1994_10x10.npz'); print(x.files, x[x.files[0]].shape)"
```
