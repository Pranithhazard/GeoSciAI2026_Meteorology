from __future__ import annotations

from pathlib import Path

import torch
from torch import optim
from torch.utils.data import DataLoader

from geosciai2026.config import load_config
from geosciai2026.data.lr_meteorology_autoencoder import (
    DEFAULT_LR_MET_DYNAMIC_VARS,
    prepare_lr_meteorology_autoencoder_datasets,
    validate_lr_met_dynamic_vars,
)
from geosciai2026.eval.lr_meteorology_autoencoder import evaluate_lr_meteorology_autoencoder
from geosciai2026.models.lr_meteorology_beta_vae import LRMeteorologyBetaVAE
from geosciai2026.training.lr_meteorology_vae_loss import LRMeteorologyVAELoss


def test_lr_meteorology_autoencoder_data_pipeline_shapes() -> None:
    config = load_config("configs/lrmet_vae_sp10_beta1em2.yaml")
    _, manifests, _, datasets = prepare_lr_meteorology_autoencoder_datasets(config, root=Path("."))

    assert len(manifests["train"]) == 5844
    assert len(manifests["val"]) == 1460
    assert len(manifests["val_jja"]) == 368
    assert datasets["train"].dynamic_vars == DEFAULT_LR_MET_DYNAMIC_VARS

    sample = datasets["train"][0]
    assert sample["x_lr_met"].shape == (6, 10, 10)
    assert sample["z_lr"].shape == (1, 10, 10)
    assert sample["x_lr_met"].dtype == torch.float32
    assert sample["z_lr"].dtype == torch.float32


def test_lr_meteorology_dynamic_vars_can_include_rain() -> None:
    assert validate_lr_met_dynamic_vars(["rain", "temp"]) == ("rain", "temp")


def test_lr_meteorology_beta_vae_forward_shapes() -> None:
    model = LRMeteorologyBetaVAE(
        in_channels=6,
        latent_channels=1,
        latent_hw=(10, 10),
        decoder_use_lr_topography=True,
    )
    x = torch.randn(2, 6, 10, 10)
    z_lr = torch.rand(2, 1, 10, 10)
    output = model(x, z_lr)

    assert output["mu"].shape == (2, 1, 10, 10)
    assert output["logvar"].shape == (2, 1, 10, 10)
    assert output["z"].shape == (2, 1, 10, 10)
    assert output["reconstruction"].shape == (2, 6, 10, 10)


def test_lr_meteorology_vae_loss_is_finite() -> None:
    output = {
        "reconstruction": torch.randn(4, 6, 10, 10),
        "mu": torch.zeros(4, 1, 10, 10),
        "logvar": torch.zeros(4, 1, 10, 10),
    }
    batch = {"x_lr_met": torch.randn(4, 6, 10, 10)}
    loss_fn = LRMeteorologyVAELoss(use_kl=True, beta=1.0e-2, beta_warmup_epochs=20)
    losses = loss_fn(output, batch, epoch=0)

    assert torch.isfinite(losses["total_loss"])
    assert torch.isfinite(losses["reconstruction_loss"])
    assert torch.isfinite(losses["kl_loss"])


def test_lr_meteorology_vae_smoke_step_and_eval() -> None:
    model = LRMeteorologyBetaVAE(in_channels=6, latent_channels=1, latent_hw=(10, 10))
    optimizer = optim.AdamW(model.parameters(), lr=1.0e-4)
    loss_fn = LRMeteorologyVAELoss(use_kl=True, beta=1.0e-2, beta_warmup_epochs=20)
    batch = {
        "x_lr_met": torch.randn(4, 6, 10, 10),
        "z_lr": torch.rand(4, 1, 10, 10),
        "year": torch.tensor([1998, 1998, 1998, 1998]),
        "timestep": torch.tensor([604, 605, 606, 607]),
    }

    output = model(batch["x_lr_met"], batch["z_lr"])
    losses = loss_fn(output, batch, epoch=0)
    losses["total_loss"].backward()
    optimizer.step()

    loader = DataLoader([batch], batch_size=None)
    metrics = evaluate_lr_meteorology_autoencoder(
        model,
        loader,
        device=torch.device("cpu"),
        jja_slice=slice(604, 972),
        dynamic_vars=DEFAULT_LR_MET_DYNAMIC_VARS,
    )
    assert metrics["full"]["rmse"] >= 0.0
    assert metrics["jja"]["rmse"] >= 0.0
    assert "temp" in metrics["full"]["per_variable"]
