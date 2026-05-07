from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from geosciai2026.data import (
    GeoSciTensorDataset,
    PixelResidualDataset,
    RainEventDataset,
    RainTransformStats,
    SplitTensors,
    compute_rain_mass_threshold,
    denormalize_lograin,
    normalize_lograin,
    standardize_residual,
    unstandardize_residual,
)
from geosciai2026.eval.pixel_diffusion import evaluate_pixel_resdiff, residual_target_from_batch
from geosciai2026.models import PixelBaseUNet, PixelResidualDiffusionModel


def _dummy_dataset(*, channels: int = 8, samples: int = 3) -> GeoSciTensorDataset:
    rain = torch.rand(samples, 1, 50, 50)
    tensors = SplitTensors(
        x_lr=torch.randn(samples, 8, channels, 10, 10),
        z_hr=torch.randn(samples, 1, 50, 50),
        years=torch.full((samples,), 1998, dtype=torch.long),
        timesteps=torch.arange(604, 604 + samples, dtype=torch.long),
        y_hr=rain,
        wet_target=(rain >= 0.1).float(),
        amount_target_log=torch.log1p(rain),
    )
    return GeoSciTensorDataset(tensors)


def test_pixel_rain_transform_round_trip() -> None:
    stats = RainTransformStats(
        lograin_mean=0.25,
        lograin_std=0.75,
        residual_mean=-0.1,
        residual_std=1.5,
    )
    rain = torch.rand(2, 1, 8, 8) * 12.0
    restored = denormalize_lograin(normalize_lograin(rain, stats), stats)
    residual = torch.randn(2, 1, 8, 8)
    residual_restored = unstandardize_residual(standardize_residual(residual, stats), stats)
    assert torch.allclose(restored, rain, atol=1.0e-5)
    assert torch.allclose(residual_restored, residual, atol=1.0e-6)


def test_pixel_residual_dataset_cache_shapes(tmp_path: Path) -> None:
    dataset = _dummy_dataset()
    base_s = np.zeros((len(dataset), 1, 50, 50), dtype=np.float32)
    target_s = np.ones((len(dataset), 1, 50, 50), dtype=np.float32)
    cache_path = tmp_path / "train.npz"
    np.savez_compressed(cache_path, base_s=base_s, target_s=target_s)
    residual_dataset = PixelResidualDataset(dataset, cache_path)
    item = residual_dataset[0]
    assert item["base_s"].shape == (1, 50, 50)
    assert item["target_s"].shape == (1, 50, 50)
    assert item["residual"].shape == (1, 50, 50)
    assert torch.allclose(item["residual"], torch.ones(1, 50, 50))


def test_pixel_base_and_resdiff_shapes_are_finite() -> None:
    base = PixelBaseUNet(lr_channels=8, temporal_window=8, base_channels=16)
    model = PixelResidualDiffusionModel(
        lr_channels=8,
        temporal_window=8,
        base_channels=16,
        time_embed_dim=64,
        diffusion_num_train_timesteps=16,
    )
    x_lr = torch.randn(2, 8, 8, 10, 10)
    z_hr = torch.randn(2, 1, 50, 50)
    base_s = base(x_lr, z_hr)["base_s"]
    residual = torch.randn_like(base_s)
    timesteps = torch.randint(0, model.schedule.num_train_timesteps, (2,))
    noise = torch.randn_like(residual)
    residual_t = model.schedule.q_sample(residual, timesteps, noise)
    eps_hat = model(residual_t, timesteps, x_lr=x_lr, z_hr=z_hr, base_s=base_s)["eps_hat"]
    sampled = model.sample_residual(
        x_lr=x_lr,
        z_hr=z_hr,
        base_s=base_s,
        sampler="ddim",
        sampling_steps=4,
        seed=123,
    )
    assert base_s.shape == (2, 1, 50, 50)
    assert eps_hat.shape == (2, 1, 50, 50)
    assert sampled["residual_std"].shape == (2, 1, 50, 50)
    assert torch.isfinite(eps_hat).all()
    assert torch.isfinite(sampled["residual_std"]).all()


def test_pixel_resdiff_eval_is_deterministic(tmp_path: Path) -> None:
    dataset = _dummy_dataset(samples=2)
    stats = RainTransformStats(lograin_mean=0.0, lograin_std=1.0)
    target_s = normalize_lograin(dataset.y_hr, stats).numpy().astype(np.float32)
    base_s = np.zeros_like(target_s)
    cache_path = tmp_path / "val.npz"
    np.savez_compressed(cache_path, base_s=base_s, target_s=target_s)
    residual_dataset = PixelResidualDataset(dataset, cache_path)
    loader = DataLoader(residual_dataset, batch_size=2)
    model = PixelResidualDiffusionModel(
        lr_channels=8,
        temporal_window=8,
        base_channels=16,
        time_embed_dim=64,
        diffusion_num_train_timesteps=12,
    )
    metrics_a = evaluate_pixel_resdiff(
        model,
        loader,
        device=torch.device("cpu"),
        stats=stats,
        wet_threshold=0.1,
        sampler="ddim",
        sampling_steps=4,
        num_samples=2,
        sampling_seed=123,
        jja_slice=slice(604, 972),
    )
    metrics_b = evaluate_pixel_resdiff(
        model,
        loader,
        device=torch.device("cpu"),
        stats=stats,
        wet_threshold=0.1,
        sampler="ddim",
        sampling_steps=4,
        num_samples=2,
        sampling_seed=123,
        jja_slice=slice(604, 972),
    )
    batch = next(iter(loader))
    residual_target = residual_target_from_batch(batch, stats)
    assert metrics_a["full"]["rmse"] == metrics_b["full"]["rmse"]
    assert residual_target.shape == (2, 1, 50, 50)
    assert torch.isfinite(residual_target).all()


def test_rain_event_filter_preserves_full_field_shapes() -> None:
    dataset = _dummy_dataset(samples=6)
    threshold = compute_rain_mass_threshold(dataset, top_fraction=0.5)
    event_dataset = RainEventDataset(dataset, threshold=threshold)
    item = event_dataset[0]
    assert 1 <= len(event_dataset) <= len(dataset)
    assert item["x_lr"].shape == (8, 8, 10, 10)
    assert item["z_hr"].shape == (1, 50, 50)
    assert item["y_hr"].shape == (1, 50, 50)


def test_event_unet_training_step_is_finite() -> None:
    dataset = _dummy_dataset(samples=4)
    threshold = compute_rain_mass_threshold(dataset, top_fraction=0.5)
    event_dataset = RainEventDataset(dataset, threshold=threshold)
    batch = next(iter(DataLoader(event_dataset, batch_size=2)))
    stats = RainTransformStats(lograin_mean=0.0, lograin_std=1.0)
    model = PixelBaseUNet(lr_channels=8, temporal_window=8, base_channels=16)
    pred_s = model(batch["x_lr"], batch["z_hr"])["base_s"]
    target_s = normalize_lograin(batch["y_hr"], stats)
    weights = torch.where(batch["y_hr"] >= 0.1, torch.full_like(target_s, 4.0), 1.0)
    loss = (torch.nn.functional.huber_loss(pred_s, target_s, reduction="none") * weights).mean()
    loss.backward()
    assert pred_s.shape == (2, 1, 50, 50)
    assert torch.isfinite(loss)
