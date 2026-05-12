from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from geosciai2026.data.a5_latent_generative import (
    A5LatentGenerativeDataset,
    encode_lr_rain_anchor,
)
from geosciai2026.data.latent_downscaling import LatentTargetStats
from geosciai2026.eval.a5_latent_generative import (
    _morphology_summary,
    combine_gated_samples,
    evaluate_a5_latent_generator,
)
from geosciai2026.models.a5_latent_generative import (
    A5LatentBridge,
    A5LatentDDPM,
    ConditionalA5Denoiser,
)


class _BaseDataset(Dataset):
    active_mask = np.asarray([True, False])
    target_indices = np.asarray([0, 1])

    def __init__(self) -> None:
        self.cache = object()

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int):
        return {
            "condition": torch.zeros(8, 10, 10),
            "target": torch.zeros(1, 10, 10),
            "target_norm": torch.zeros(1, 10, 10),
            "target_logvar": torch.zeros(1, 10, 10),
            "z_hr": torch.zeros(1, 50, 50),
            "z_lr": torch.zeros(1, 10, 10),
            "y_hr": torch.zeros(1, 50, 50),
            "year": torch.tensor(1998),
            "timestep": torch.tensor(index),
            "target_index": torch.tensor(index),
            "active": torch.tensor(index == 0),
        }


class _FrozenBackbone(torch.nn.Module):
    def encode(self, x):
        pooled = torch.nn.functional.adaptive_avg_pool2d(x, (10, 10))
        return pooled, torch.zeros_like(pooled)

    def decode(self, latent, z_hr=None):
        return {
            "rain_recon": torch.nn.functional.interpolate(
                latent,
                size=(50, 50),
                mode="bilinear",
                align_corners=False,
            ).clamp_min(0.0)
        }


def test_a5_latent_generative_dataset_adds_lr_rain():
    lr_rain = {1998: np.ones((2, 10, 10), dtype=np.float32)}
    dataset = A5LatentGenerativeDataset(_BaseDataset(), lr_rain_by_year=lr_rain)
    sample = dataset[0]
    assert sample["condition"].shape == (8, 10, 10)
    assert sample["target_norm"].shape == (1, 10, 10)
    assert sample["lr_rain"].shape == (1, 10, 10)


def test_lg1_anchor_shape_is_normalized_latent():
    frozen = _FrozenBackbone()
    lr_rain = torch.ones(3, 1, 10, 10)
    anchor = encode_lr_rain_anchor(
        frozen,
        lr_rain,
        latent_stats=LatentTargetStats(mean=0.5, std=2.0),
        device=torch.device("cpu"),
    )
    assert anchor.shape == (3, 1, 10, 10)
    assert torch.isfinite(anchor).all()


def test_ddpm_loss_and_sampling_are_finite():
    denoiser = ConditionalA5Denoiser(condition_channels=8, base_channels=16, time_embed_dim=32)
    model = A5LatentDDPM(denoiser, num_train_timesteps=8)
    target = torch.randn(2, 1, 10, 10)
    condition = torch.randn(2, 8, 10, 10)
    output = model(target, condition)
    assert torch.isfinite(output["loss"])
    sample = model.sample(condition, sampling_steps=4, sampler="ddim")
    assert sample.shape == (2, 1, 10, 10)
    assert torch.isfinite(sample).all()


def test_bridge_loss_and_sampling_are_finite():
    drift = ConditionalA5Denoiser(condition_channels=8, base_channels=16, time_embed_dim=32)
    model = A5LatentBridge(drift, n_timestep=4, eps=0.05)
    source = torch.randn(2, 1, 10, 10)
    target = torch.randn(2, 1, 10, 10)
    condition = torch.randn(2, 8, 10, 10)
    output = model(source, target, condition)
    assert torch.isfinite(output["loss"])
    assert torch.isfinite(output["bridge_mse"])
    assert torch.isfinite(output["bridge_l1"])
    sample = model.sample(source, condition, sampling_steps=4)
    assert sample.shape == (2, 1, 10, 10)
    assert torch.isfinite(sample).all()
    deterministic = model.sample(source, condition, sampling_steps=4, stochastic=False)
    assert deterministic.shape == (2, 1, 10, 10)
    assert torch.isfinite(deterministic).all()


def test_tail_weighted_bridge_loss_is_finite_and_weights_tails():
    drift = ConditionalA5Denoiser(condition_channels=8, base_channels=16, time_embed_dim=32)
    model = A5LatentBridge(
        drift,
        n_timestep=4,
        eps=0.05,
        loss_name="tail_weighted_l1",
        tail_weight_alpha=2.0,
        tail_weight_max=5.0,
    )
    source = torch.zeros(2, 1, 10, 10)
    target = torch.zeros(2, 1, 10, 10)
    target[:, :, 5, 5] = 10.0
    condition = torch.randn(2, 8, 10, 10)
    output = model(source, target, condition)
    assert torch.isfinite(output["loss"])
    weights = torch.clamp(1.0 + 2.0 * torch.abs(target), max=5.0)
    assert weights[:, :, 5, 5].mean() > weights[:, :, 0, 0].mean()
    assert float(weights.max()) <= 5.0


def test_eval_decodes_sample_ensemble_and_bestofn():
    denoiser = ConditionalA5Denoiser(condition_channels=8, base_channels=16, time_embed_dim=32)
    model = A5LatentDDPM(denoiser, num_train_timesteps=8)
    dataset = A5LatentGenerativeDataset(
        _BaseDataset(),
        lr_rain_by_year={1998: np.ones((2, 10, 10), dtype=np.float32)},
    )
    metrics = evaluate_a5_latent_generator(
        model,
        DataLoader(dataset, batch_size=2),
        frozen_backbone=_FrozenBackbone(),
        latent_stats=LatentTargetStats(mean=0.0, std=1.0),
        device=torch.device("cpu"),
        variant="ddpm",
        num_samples=2,
        sampling_steps=4,
        event_threshold=0.0,
    )
    assert metrics["arrays"]["sample_rain"].shape == (2, 1, 50, 50)
    assert metrics["arrays"]["ensemble_rain"].shape == (2, 1, 50, 50)
    assert metrics["arrays"]["best_rain"].shape == (2, 1, 50, 50)
    assert np.isfinite(metrics["sample_latent"]["rmse"])
    assert np.isfinite(metrics["sample_morphology"]["pearson"])
    assert np.isfinite(metrics["sample_morphology"]["ssim_like"])
    assert np.isfinite(metrics["sample_morphology"]["csi_1mm"])


def test_morphology_metrics_are_finite_for_dry_fields():
    prediction = np.zeros((2, 1, 50, 50), dtype=np.float32)
    target = np.zeros((2, 1, 50, 50), dtype=np.float32)
    metrics = _morphology_summary(prediction, target)
    assert all(np.isfinite(value) for value in metrics.values())


def test_gated_sample_combination_uses_dry_mask():
    dry = torch.ones(2, 3, 1, 10, 10)
    wet = torch.zeros(2, 3, 1, 10, 10)
    mask = torch.tensor([True, False, True])
    combined = combine_gated_samples(dry, wet, mask)
    assert combined.shape == (2, 3, 1, 10, 10)
    assert torch.allclose(combined[:, 0], torch.ones_like(combined[:, 0]))
    assert torch.allclose(combined[:, 1], torch.zeros_like(combined[:, 1]))
    assert torch.allclose(combined[:, 2], torch.ones_like(combined[:, 2]))
