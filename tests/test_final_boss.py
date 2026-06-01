from __future__ import annotations

import numpy as np
import torch

from geosciai2026.data.final_boss import (
    LatentStats,
    RainTransformStats,
    denormalize_latent_tensor,
    denormalize_lograin_tensor,
    normalize_lograin_np,
)
from geosciai2026.eval.final_boss import summarize_rain
from geosciai2026.models.final_boss_autoencoder import FinalBossRainAutoencoder
from geosciai2026.models.final_boss_latent import (
    ConditionalLatentCore,
    FinalBossDeterministicLatent,
    FinalBossLatentBridge,
    FinalBossLatentDDPM,
)


def test_final_boss_lograin_transform_round_trip() -> None:
    rain = np.asarray([[0.0, 1.0], [4.0, 10.0]], dtype=np.float32)
    stats = RainTransformStats(mean=float(np.log1p(rain).mean()), std=float(np.log1p(rain).std()))
    norm = normalize_lograin_np(rain, stats)
    restored = denormalize_lograin_tensor(torch.from_numpy(norm), stats)
    assert torch.allclose(restored, torch.from_numpy(rain), atol=1.0e-5)


def test_final_boss_saturating_autoencoder_shapes_and_bounds() -> None:
    model = FinalBossRainAutoencoder(
        variant="saturating",
        latent_channels=8,
        base_channels=8,
        hidden_channels=16,
        saturation_bound=5.0,
    )
    x = torch.randn(2, 1, 50, 50)
    topo = torch.randn(2, 1, 50, 50)
    output = model(x, topo)
    assert output["recon_norm"].shape == (2, 1, 50, 50)
    assert output["mu"].shape == (2, 8, 10, 10)
    assert torch.isfinite(output["recon_norm"]).all()
    assert float(output["mu"].abs().max()) <= 5.0 + 1.0e-5


def test_final_boss_vae_autoencoder_shapes() -> None:
    model = FinalBossRainAutoencoder(
        variant="vae",
        latent_channels=4,
        base_channels=8,
        hidden_channels=16,
    )
    output = model(torch.randn(2, 1, 50, 50), torch.randn(2, 1, 50, 50))
    assert output["mu"].shape == (2, 4, 10, 10)
    assert output["logvar"].shape == (2, 4, 10, 10)
    assert torch.isfinite(output["z"]).all()


def test_final_boss_deterministic_latent_is_finite() -> None:
    model = FinalBossDeterministicLatent(
        condition_channels=8,
        latent_channels=8,
        hidden_channels=16,
        num_blocks=2,
    )
    output = model(torch.randn(3, 8, 10, 10))
    assert output["latent_norm"].shape == (3, 8, 10, 10)
    assert torch.isfinite(output["latent_norm"]).all()


def test_final_boss_ddpm_loss_and_sampling_are_finite() -> None:
    core = ConditionalLatentCore(
        condition_channels=8,
        latent_channels=8,
        hidden_channels=16,
        time_embed_dim=32,
        num_blocks=2,
    )
    model = FinalBossLatentDDPM(core, num_train_timesteps=8)
    target = torch.randn(2, 8, 10, 10)
    condition = torch.randn(2, 8, 10, 10)
    output = model(target, condition, event_weight=torch.ones(2))
    assert torch.isfinite(output["loss"])
    sample = model.sample(condition, sampling_steps=4)
    assert sample.shape == (2, 8, 10, 10)
    assert torch.isfinite(sample).all()


def test_final_boss_bridge_loss_and_sampling_are_finite() -> None:
    core = ConditionalLatentCore(
        condition_channels=8,
        latent_channels=8,
        latent_inputs=2,
        hidden_channels=16,
        time_embed_dim=32,
        num_blocks=2,
    )
    model = FinalBossLatentBridge(core, num_train_steps=8, sigma_coef=0.1)
    source = torch.randn(2, 8, 10, 10)
    target = torch.randn(2, 8, 10, 10)
    condition = torch.randn(2, 8, 10, 10)
    output = model(source, target, condition, event_weight=torch.ones(2))
    assert torch.isfinite(output["loss"])
    sample = model.sample(source, condition, sampling_steps=4)
    assert sample.shape == (2, 8, 10, 10)
    assert torch.isfinite(sample).all()
    deterministic = model.sample(source, condition, sampling_steps=4, integrator="euler")
    assert torch.isfinite(deterministic).all()


def test_final_boss_latent_denormalization() -> None:
    stats = LatentStats(mean=2.0, std=0.5)
    latent = denormalize_latent_tensor(torch.zeros(1, 8, 10, 10), stats)
    assert torch.allclose(latent, torch.full_like(latent, 2.0))


def test_final_boss_metrics_are_finite_for_dry_fields() -> None:
    prediction = np.zeros((2, 1, 50, 50), dtype=np.float32)
    target = np.zeros((2, 1, 50, 50), dtype=np.float32)
    metrics = summarize_rain(prediction, target)
    assert all(np.isfinite(value) for value in metrics.values())
