from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader

from geosciai2026.config import load_config
from geosciai2026.data.latent_downscaling import (
    LatentDownscalingDataset,
    LatentDownscalingInputs,
    compute_latent_target_stats,
    compute_normalized_latent_abs_threshold,
    make_event_balanced_sampler,
    valid_condition_target_indices,
)
from geosciai2026.data.rain_latent_dynamics import RainLatentCache
from geosciai2026.eval.latent_downscaling import (
    evaluate_latent_downscaler,
    flatten_latent_downscaling_metrics,
    save_latent_downscaling_preview,
)
from geosciai2026.models.hr_rain_beta_vae import HRRainBetaVAE
from geosciai2026.models.latent_downscaler import LatentDownscalingResNet

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from train_latent_downscaler import _latent_losses  # noqa: E402


def _cache(n: int = 20) -> RainLatentCache:
    rng = np.random.default_rng(123)
    y_hr = np.abs(rng.normal(size=(n, 1, 50, 50))).astype(np.float32)
    y_hr[::3] += 3.0
    return RainLatentCache(
        mu=rng.normal(size=(n, 1, 10, 10)).astype(np.float32),
        logvar=np.zeros((n, 1, 10, 10), dtype=np.float32),
        z_hr=rng.normal(size=(n, 1, 50, 50)).astype(np.float32),
        y_hr=y_hr,
        year=np.full(n, 1998, dtype=np.int64),
        timestep=np.arange(n, dtype=np.int64),
    )


def _inputs(cache: RainLatentCache, channels: int = 7) -> LatentDownscalingInputs:
    rng = np.random.default_rng(456)
    return LatentDownscalingInputs(
        met=rng.normal(size=(cache.mu.shape[0], channels, 10, 10)).astype(np.float32),
        z_lr=rng.normal(size=(cache.mu.shape[0], 1, 10, 10)).astype(np.float32),
        dynamic_vars=tuple(f"var{idx}" for idx in range(channels)),
    )


def test_valid_condition_windows_do_not_cross_years() -> None:
    cache = _cache(12)
    assert valid_condition_target_indices(cache, history_length=4).tolist() == list(range(3, 12))
    cache.year[6:] = 1999
    indices = valid_condition_target_indices(cache, history_length=4)
    assert 6 not in indices


def test_latent_downscaling_dataset_shapes_and_sampler() -> None:
    cache = _cache()
    stats = compute_latent_target_stats(cache)
    threshold = float(np.quantile(cache.y_hr.reshape(cache.y_hr.shape[0], -1).sum(axis=1), 0.75))
    dataset = LatentDownscalingDataset(
        cache,
        _inputs(cache, channels=7),
        history_length=4,
        latent_stats=stats,
        include_topography=True,
        event_threshold=threshold,
    )
    sample = dataset[0]
    assert sample["condition"].shape == (29, 10, 10)
    assert sample["target"].shape == (1, 10, 10)
    assert sample["target_norm"].shape == (1, 10, 10)
    assert sample["z_hr"].shape == (1, 50, 50)
    assert dataset.active_mask.any()

    sampler = make_event_balanced_sampler(dataset, event_fraction=0.5)
    assert sampler.num_samples == len(dataset)


def test_latent_downscaler_model_and_loss_are_finite() -> None:
    model = LatentDownscalingResNet(input_channels=8, latent_channels=1, base_channels=16)
    condition = torch.randn(4, 8, 10, 10)
    target = torch.randn(4, 1, 10, 10)
    output = model(condition)
    assert output["latent_norm"].shape == target.shape
    loss = torch.mean(torch.abs(output["latent_norm"] - target))
    assert torch.isfinite(loss)


def test_tail_weighted_latent_loss_emphasizes_large_targets() -> None:
    prediction = torch.zeros(1, 1, 1, 3)
    target = torch.tensor([[[[0.1, 1.0, 5.0]]]])
    losses = _latent_losses(
        prediction,
        target,
        {
            "name": "tail_weighted_l1",
            "tail_weight_mode": "abs_target",
            "tail_weight_alpha": 2.0,
            "tail_weight_max": 4.0,
        },
    )
    plain = torch.mean(torch.abs(prediction - target))
    weights = torch.clamp(1.0 + 2.0 * torch.abs(target), max=4.0)
    expected = torch.mean(weights * torch.abs(prediction - target))
    assert torch.allclose(losses["latent_l1"], plain)
    assert torch.allclose(losses["weighted_latent_l1"], expected)
    assert losses["weighted_latent_l1"] > losses["latent_l1"]
    assert float(weights.max()) == 4.0


def test_ld1_configs_are_current_lrrain_tail_weighted() -> None:
    for path, alpha in (
        ("configs/ld1_a5_resnet_current_lrrain_tailalpha2.yaml", 2.0),
        ("configs/ld1_a5_resnet_current_lrrain_tailalpha4.yaml", 4.0),
    ):
        config = load_config(path)
        assert config["data"]["include_lr_rain"] is True
        assert config["data"]["include_lr_topography"] is True
        assert config["model"]["condition_history_length"] == 1
        assert config["model"]["input_channels"] == 8
        assert config["training"]["loss"]["name"] == "tail_weighted_l1"
        assert config["training"]["loss"]["tail_weight_alpha"] == alpha


def test_latent_downscaling_eval_and_preview(tmp_path) -> None:
    cache = _cache()
    stats = compute_latent_target_stats(cache)
    tail_abs_threshold = compute_normalized_latent_abs_threshold(cache, stats, quantile=0.95)
    threshold = float(np.quantile(cache.y_hr.reshape(cache.y_hr.shape[0], -1).sum(axis=1), 0.75))
    dataset = LatentDownscalingDataset(
        cache,
        _inputs(cache, channels=7),
        history_length=1,
        latent_stats=stats,
        include_topography=True,
        event_threshold=threshold,
    )
    loader = DataLoader(dataset, batch_size=4)
    model = LatentDownscalingResNet(input_channels=8, latent_channels=1, base_channels=16)
    optimizer = optim.AdamW(model.parameters(), lr=1.0e-4)
    batch = next(iter(loader))
    output = model(batch["condition"])
    loss = torch.mean(torch.abs(output["latent_norm"] - batch["target_norm"]))
    loss.backward()
    optimizer.step()

    frozen = HRRainBetaVAE(
        latent_channels=1,
        latent_hw=(10, 10),
        decoder_use_hr_topography=True,
        use_kl=True,
        use_observable_head=True,
    )
    metrics = evaluate_latent_downscaler(
        model,
        loader,
        frozen_backbone=frozen,
        latent_stats=stats,
        device=torch.device("cpu"),
        jja_slice=slice(0, 20),
        event_threshold=threshold,
        tail_abs_threshold=tail_abs_threshold,
    )
    flat = flatten_latent_downscaling_metrics(metrics)
    assert np.isfinite(flat["val_jja_latent_l1"])
    assert np.isfinite(flat["val_event_jja_tail_latent_l1"])
    assert metrics["arrays"]["pred_rain"].shape[1:] == (1, 50, 50)

    preview = tmp_path / "preview.png"
    save_latent_downscaling_preview(
        model,
        dataset[0],
        frozen_backbone=frozen,
        latent_stats=stats,
        device=torch.device("cpu"),
        path=preview,
        epoch=0,
        val_metric=float(flat["val_jja_latent_l1"]),
    )
    assert preview.exists()
