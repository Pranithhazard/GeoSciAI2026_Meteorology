from __future__ import annotations

from pathlib import Path

import torch
from torch import optim
from torch.utils.data import DataLoader

from geosciai2026.config import load_config, save_config_copy
from geosciai2026.data.latent_prior import prepare_latent_prior_datasets
from geosciai2026.eval.latent_prior import evaluate_latent_prior
from geosciai2026.models import DeterministicLatentRegressor, GaussianLatentPriorNet, HRRainBetaVAE
from geosciai2026.models.latent_prior_net import load_frozen_stage1_backbone
from geosciai2026.training.checkpointing import save_checkpoint
from geosciai2026.training.engine import make_grad_scaler
from geosciai2026.training.latent_prior_loss import LatentPriorLoss


def _write_stage1_backbone(tmp_path: Path, *, decoder_use_hr_topography: bool) -> tuple[Path, Path]:
    config = {
        "run_name": "tmp_stage1",
        "model": {
            "family": "hr_rain_beta_vae",
            "base_channels": 32,
            "latent_channels": 8,
            "latent_hw": [7, 7],
            "dropout": 0.1,
            "decoder_use_hr_topography": decoder_use_hr_topography,
            "amount_log_max": 6.0,
        },
        "training": {
            "kl": {"use_kl": True},
        },
    }
    config_path = tmp_path / "stage1.yaml"
    save_config_copy(config, config_path)

    model = HRRainBetaVAE(
        use_kl=True,
        decoder_use_hr_topography=decoder_use_hr_topography,
    )
    checkpoint_path = tmp_path / "stage1.pt"
    save_checkpoint(
        checkpoint_path,
        generator=model,
        critic=None,
        optimizer_g=None,
        optimizer_c=None,
        epoch=0,
        metrics={"val_jja_rmse": 0.0},
        config=config,
        normalization_stats={},
    )
    return config_path, checkpoint_path


def test_latent_prior_dataset_shapes() -> None:
    config = load_config("configs/stage2_latent_regressor_a2.yaml")
    _, manifests, _, datasets = prepare_latent_prior_datasets(config, root=Path("."))
    assert len(manifests["train"]) == 5816
    assert len(manifests["val"]) == 1453
    assert len(manifests["val_jja"]) == 368
    sample = datasets["train"][0]
    assert sample["x_lr"].shape == (8, 7, 10, 10)
    assert sample["timestep"].item() == 7

    config_lr = load_config("configs/stage2_cvae_prior_a2_with_lrrain.yaml")
    _, _, _, datasets_lr = prepare_latent_prior_datasets(config_lr, root=Path("."))
    sample_lr = datasets_lr["train"][0]
    assert sample_lr["x_lr"].shape == (8, 8, 10, 10)


def test_load_frozen_stage1_backbone_freezes_params(tmp_path: Path) -> None:
    config_path, checkpoint_path = _write_stage1_backbone(tmp_path, decoder_use_hr_topography=True)
    stage2_config = {
        "model": {
            "stage1_backbone_config": str(config_path),
            "stage1_backbone_checkpoint": str(checkpoint_path),
        }
    }
    backbone, _, _ = load_frozen_stage1_backbone(
        stage2_config, root=tmp_path, device=torch.device("cpu")
    )
    assert backbone.decoder_use_hr_topography is True
    assert backbone.latent_channels == 8
    assert backbone.latent_hw == (7, 7)
    assert all(not p.requires_grad for p in backbone.parameters())

    rain = torch.rand(2, 1, 50, 50)
    mu_q, logvar_q = backbone.encode_posterior(rain)
    assert mu_q.shape == (2, 8, 7, 7)
    assert logvar_q.shape == (2, 8, 7, 7)


def test_deterministic_latent_prior_step_is_finite(tmp_path: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config_path, checkpoint_path = _write_stage1_backbone(tmp_path, decoder_use_hr_topography=True)
    stage2_config = {
        "model": {
            "stage1_backbone_config": str(config_path),
            "stage1_backbone_checkpoint": str(checkpoint_path),
        }
    }
    backbone, _, _ = load_frozen_stage1_backbone(stage2_config, root=tmp_path, device=device)
    model = DeterministicLatentRegressor(lr_channels=7, prior_use_hr_topography=True).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1.0e-4)
    scaler = make_grad_scaler(device, False)
    loss_fn = LatentPriorLoss(
        prior_variant="deterministic",
        occurrence_positive_weight=4.0,
        loss_weights={
            "latent": 10.0,
            "latent_kl": 0.0,
            "latent_mean": 0.0,
            "occurrence": 4.0,
            "amount": 2.0,
            "raw": 100.0,
            "log": 10.0,
        },
    )

    rain = torch.rand(2, 1, 50, 50, device=device)
    batch = {
        "x_lr": torch.randn(2, 8, 7, 10, 10, device=device),
        "z_hr": torch.rand(2, 1, 50, 50, device=device),
        "y_hr": rain,
        "wet_target": (rain >= 0.1).float(),
        "amount_target_log": torch.log1p(rain),
        "year": torch.full((2,), 1998, device=device),
        "timestep": torch.tensor([7, 8], device=device),
    }
    mu_q, logvar_q = backbone.encode_posterior(batch["y_hr"])
    optimizer.zero_grad(set_to_none=True)
    prior_output = model(batch["x_lr"], batch["z_hr"])
    decoded = backbone.decode_latent(prior_output["z_hat"], z_hr=batch["z_hr"])
    losses = loss_fn(prior_output, {"mu_q": mu_q, "logvar_q": logvar_q}, decoded, batch)
    scaler.scale(losses["total_loss"]).backward()
    scaler.step(optimizer)
    scaler.update()

    assert prior_output["z_hat"].shape == (2, 8, 7, 7)
    assert torch.isfinite(losses["total_loss"])
    assert torch.isfinite(losses["latent_loss"])


def test_gaussian_latent_prior_eval_is_finite(tmp_path: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config_path, checkpoint_path = _write_stage1_backbone(tmp_path, decoder_use_hr_topography=False)
    stage2_config = {
        "model": {
            "stage1_backbone_config": str(config_path),
            "stage1_backbone_checkpoint": str(checkpoint_path),
        }
    }
    backbone, _, _ = load_frozen_stage1_backbone(stage2_config, root=tmp_path, device=device)
    model = GaussianLatentPriorNet(lr_channels=7, prior_use_hr_topography=False).to(device)

    rain = torch.rand(2, 1, 50, 50, device=device)
    batch = {
        "x_lr": torch.randn(2, 8, 7, 10, 10, device=device),
        "z_hr": torch.rand(2, 1, 50, 50, device=device),
        "y_hr": rain,
        "wet_target": (rain >= 0.1).float(),
        "amount_target_log": torch.log1p(rain),
        "year": torch.full((2,), 1998, device=device),
        "timestep": torch.tensor([604, 605], device=device),
    }
    loader = DataLoader([{k: v.detach().cpu() for k, v in batch.items()}], batch_size=None)
    metrics = evaluate_latent_prior(
        model,
        backbone,
        loader,
        device=device,
        amp_enabled=False,
        wet_threshold=0.1,
        prior_variant="gaussian",
        prior_use_hr_topography=False,
    )
    output = model(batch["x_lr"], sample_prior=True)
    assert output["mu_p"].shape == (2, 8, 7, 7)
    assert output["logvar_p"].shape == (2, 8, 7, 7)
    assert output["z_p"].shape == (2, 8, 7, 7)
    assert metrics["full"]["rmse"] >= 0.0
    assert metrics["jja"]["latent_mean_error"] >= 0.0
