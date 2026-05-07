from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from geosciai2026.config import save_config_copy
from geosciai2026.eval.latent_diffusion import evaluate_latent_diffusion
from geosciai2026.models import ConditionalLatentDiffusionModel, HRRainBetaVAE
from geosciai2026.models.latent_prior_net import load_frozen_stage1_backbone
from geosciai2026.training.checkpointing import save_checkpoint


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


def test_latent_diffusion_conditioner_and_q_sample_shapes(tmp_path: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config_path, checkpoint_path = _write_stage1_backbone(tmp_path, decoder_use_hr_topography=True)
    stage2_config = {
        "model": {
            "stage1_backbone_config": str(config_path),
            "stage1_backbone_checkpoint": str(checkpoint_path),
        }
    }
    backbone, _, _ = load_frozen_stage1_backbone(stage2_config, root=tmp_path, device=device)
    model = ConditionalLatentDiffusionModel(
        lr_channels=8,
        prior_use_hr_topography=True,
        latent_channels=backbone.latent_channels,
        latent_hw=backbone.latent_hw,
        diffusion_num_train_timesteps=32,
    ).to(device)

    x_lr = torch.randn(2, 8, 8, 10, 10, device=device)
    z_hr = torch.rand(2, 1, 50, 50, device=device)
    y_hr = torch.rand(2, 1, 50, 50, device=device)
    mu_q, _ = backbone.encode_posterior(y_hr)
    mu_q_scaled = model.scale_latent(mu_q)
    cond = model.condition(x_lr, z_hr)
    assert cond.shape == (2, 32, 7, 7)

    noise = torch.randn_like(mu_q_scaled)
    t = torch.randint(0, model.schedule.num_train_timesteps, (2,), device=device)
    z_t = model.schedule.q_sample(mu_q_scaled, t, noise)
    out = model(z_t, t, x_lr, z_hr)
    assert z_t.shape == (2, 8, 7, 7)
    assert out["eps_hat"].shape == (2, 8, 7, 7)
    assert torch.isfinite(out["eps_hat"]).all()


def test_stage2_conditioner_accepts_a4_latent_grid() -> None:
    from geosciai2026.models.latent_diffusion_conditioner import LatentDiffusionConditioner

    model = LatentDiffusionConditioner(
        lr_channels=8,
        prior_use_hr_topography=True,
        latent_hw=(10, 10),
        cond_channels=16,
        latent_feature_channels=16,
    )
    x_lr = torch.randn(2, 8, 8, 10, 10)
    z_hr = torch.rand(2, 1, 50, 50)
    cond = model(x_lr, z_hr)
    assert cond.shape == (2, 16, 10, 10)
    assert torch.isfinite(cond).all()


def test_latent_scaling_round_trip_preserves_shape_and_value() -> None:
    model = ConditionalLatentDiffusionModel(
        lr_channels=7,
        prior_use_hr_topography=False,
        latent_scaling_enabled=True,
        latent_scale_factor=2.5,
    )
    latent = torch.randn(3, 8, 7, 7)
    scaled = model.scale_latent(latent)
    restored = model.unscale_latent(scaled)
    assert scaled.shape == latent.shape
    assert restored.shape == latent.shape
    assert torch.allclose(restored, latent, atol=1.0e-6)


def test_latent_diffusion_sampling_is_finite(tmp_path: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config_path, checkpoint_path = _write_stage1_backbone(tmp_path, decoder_use_hr_topography=False)
    stage2_config = {
        "model": {
            "stage1_backbone_config": str(config_path),
            "stage1_backbone_checkpoint": str(checkpoint_path),
        }
    }
    backbone, _, _ = load_frozen_stage1_backbone(stage2_config, root=tmp_path, device=device)
    model = ConditionalLatentDiffusionModel(
        lr_channels=7,
        prior_use_hr_topography=False,
        latent_channels=backbone.latent_channels,
        latent_hw=backbone.latent_hw,
        diffusion_num_train_timesteps=24,
        guidance_scale=1.5,
        latent_scaling_enabled=True,
        latent_scale_factor=1.75,
    ).to(device)

    x_lr = torch.randn(2, 8, 7, 10, 10, device=device)
    sampled = model.sample_latent(x_lr, guidance_scale=1.5, sampling_steps=6, seed=123)
    assert sampled["z_sample"].shape == (2, 8, 7, 7)
    assert sampled["z_sample_scaled"].shape == (2, 8, 7, 7)
    assert torch.isfinite(sampled["z_sample"]).all()
    assert torch.isfinite(sampled["z_sample_scaled"]).all()


def test_evaluate_latent_diffusion_is_finite_and_deterministic(tmp_path: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config_path, checkpoint_path = _write_stage1_backbone(tmp_path, decoder_use_hr_topography=True)
    stage2_config = {
        "model": {
            "stage1_backbone_config": str(config_path),
            "stage1_backbone_checkpoint": str(checkpoint_path),
        }
    }
    backbone, _, _ = load_frozen_stage1_backbone(stage2_config, root=tmp_path, device=device)
    model = ConditionalLatentDiffusionModel(
        lr_channels=8,
        prior_use_hr_topography=True,
        latent_channels=backbone.latent_channels,
        latent_hw=backbone.latent_hw,
        diffusion_num_train_timesteps=16,
        latent_scaling_enabled=True,
        latent_scale_factor=1.5,
    ).to(device)

    rain = torch.rand(2, 1, 50, 50, device=device)
    batch = {
        "x_lr": torch.randn(2, 8, 8, 10, 10, device=device),
        "z_hr": torch.rand(2, 1, 50, 50, device=device),
        "y_hr": rain,
        "wet_target": (rain >= 0.1).float(),
        "amount_target_log": torch.log1p(rain),
        "year": torch.full((2,), 1998, device=device),
        "timestep": torch.tensor([604, 605], device=device),
    }
    loader = DataLoader([{k: v.detach().cpu() for k, v in batch.items()}], batch_size=None)
    metrics_a = evaluate_latent_diffusion(
        model,
        backbone,
        loader,
        device=device,
        amp_enabled=False,
        wet_threshold=0.1,
        prior_use_hr_topography=True,
        guidance_scale=1.0,
        sampling_steps=5,
        sampling_seed=123,
    )
    metrics_b = evaluate_latent_diffusion(
        model,
        backbone,
        loader,
        device=device,
        amp_enabled=False,
        wet_threshold=0.1,
        prior_use_hr_topography=True,
        guidance_scale=1.0,
        sampling_steps=5,
        sampling_seed=123,
    )
    assert metrics_a["full"]["rmse"] >= 0.0
    assert metrics_a["jja"]["latent_mean_error"] >= 0.0
    assert metrics_a["jja"]["latent_mean_error_scaled"] >= 0.0
    assert metrics_a["full"]["posterior_decode_rmse"] >= 0.0
    assert metrics_a["full"]["rmse"] == metrics_b["full"]["rmse"]
    assert (
        metrics_a["jja"]["latent_mean_error_scaled"]
        == metrics_b["jja"]["latent_mean_error_scaled"]
    )
