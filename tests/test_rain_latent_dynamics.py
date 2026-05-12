from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from geosciai2026.data.forced_rain_latent_dynamics import (
    ForcedRainLatentInputs,
    ForcedRainLatentWindowDataset,
)
from geosciai2026.data.rain_latent_dynamics import (
    RainLatentCache,
    RainLatentWindowDataset,
    load_rain_latent_cache,
    save_rain_latent_cache,
    valid_window_target_indices,
)
from geosciai2026.eval.forced_rain_latent_dynamics import (
    evaluate_forced_rain_latent_dynamics,
    rollout_forced_rain_latent_dynamics,
)
from geosciai2026.eval.rain_latent_dynamics import (
    evaluate_rain_latent_dynamics,
    rollout_rain_latent_dynamics,
)
from geosciai2026.models.forced_rain_latent_dynamics import (
    ForcedConvGRURainLatentDynamics,
)
from geosciai2026.models.hr_rain_beta_vae import HRRainBetaVAE
from geosciai2026.models.rain_latent_dynamics import (
    ConvGRURainLatentDynamics,
    LinearRainLatentDynamics,
    PersistenceRainLatentDynamics,
)


def _cache(n: int = 16) -> RainLatentCache:
    rng = np.random.default_rng(123)
    return RainLatentCache(
        mu=rng.normal(size=(n, 1, 10, 10)).astype(np.float32),
        logvar=np.zeros((n, 1, 10, 10), dtype=np.float32),
        z_hr=rng.normal(size=(n, 1, 50, 50)).astype(np.float32),
        y_hr=np.abs(rng.normal(size=(n, 1, 50, 50))).astype(np.float32),
        year=np.full(n, 1998, dtype=np.int64),
        timestep=np.arange(n, dtype=np.int64),
    )


def test_rain_latent_cache_round_trip_and_windows(tmp_path) -> None:
    cache = _cache()
    path = tmp_path / "train.npz"
    save_rain_latent_cache(path, cache)
    loaded = load_rain_latent_cache(path)
    assert loaded.mu.shape == (16, 1, 10, 10)
    indices = valid_window_target_indices(loaded, history_length=8)
    assert indices.tolist() == list(range(8, 16))

    broken = _cache()
    broken.year[10:] = 1999
    indices = valid_window_target_indices(broken, history_length=8)
    assert 10 not in indices


def test_rain_latent_window_dataset_shapes() -> None:
    dataset = RainLatentWindowDataset(_cache(), history_length=8)
    sample = dataset[0]
    assert sample["history"].shape == (8, 1, 10, 10)
    assert sample["target"].shape == (1, 10, 10)
    assert sample["z_hr"].shape == (1, 50, 50)
    assert sample["y_hr"].shape == (1, 50, 50)


def test_rain_latent_dynamics_model_shapes_and_finite_loss() -> None:
    history = torch.randn(4, 8, 1, 10, 10)
    target = torch.randn(4, 1, 10, 10)
    models = [
        PersistenceRainLatentDynamics(),
        LinearRainLatentDynamics(history_length=8, latent_channels=1, latent_hw=(10, 10)),
        ConvGRURainLatentDynamics(latent_channels=1, hidden_channels=8),
    ]
    for model in models:
        pred = model(history)
        assert pred.shape == target.shape
        loss = torch.mean((pred - target) ** 2)
        assert torch.isfinite(loss)


def test_rain_latent_eval_and_rollout_are_finite() -> None:
    dataset = RainLatentWindowDataset(_cache(20), history_length=8)
    loader = DataLoader(dataset, batch_size=4)
    model = PersistenceRainLatentDynamics()
    frozen = HRRainBetaVAE(
        latent_channels=1,
        latent_hw=(10, 10),
        decoder_use_hr_topography=True,
        use_kl=True,
        use_observable_head=True,
    )
    metrics = evaluate_rain_latent_dynamics(
        model,
        loader,
        frozen_backbone=frozen,
        device=torch.device("cpu"),
        jja_slice=slice(0, 20),
    )
    assert np.isfinite(metrics["full_latent"]["rmse"])
    assert metrics["arrays"]["pred_rain"].shape[1:] == (1, 50, 50)

    rollouts = rollout_rain_latent_dynamics(
        model,
        dataset,
        frozen_backbone=frozen,
        device=torch.device("cpu"),
        horizons=(1, 2, 4),
        max_windows=4,
    )
    assert "1" in rollouts
    assert np.isfinite(rollouts["1"]["latent"]["rmse"])


def _forced_inputs(cache: RainLatentCache, channels: int = 6) -> ForcedRainLatentInputs:
    rng = np.random.default_rng(456)
    return ForcedRainLatentInputs(
        met=rng.normal(size=(cache.mu.shape[0], channels, 10, 10)).astype(np.float32),
        z_lr=rng.normal(size=(cache.mu.shape[0], 1, 10, 10)).astype(np.float32),
        dynamic_vars=tuple(f"var{idx}" for idx in range(channels)),
    )


def test_forced_rain_latent_dataset_shapes_and_mixup_scope() -> None:
    cache = _cache(20)
    inputs = _forced_inputs(cache, channels=6)
    dataset = ForcedRainLatentWindowDataset(
        cache,
        inputs,
        history_length=8,
        include_topography=True,
        include_rain_history=True,
        event_weight_threshold=cache.y_hr.reshape(cache.y_hr.shape[0], -1).sum(axis=1).mean(),
        event_weight_alpha=3.0,
        sr_mixup={
            "enabled": True,
            "p_mix": 1.0,
            "n_candidates": 4,
            "lambda_min": 0.7,
            "seed": 123,
        },
    )
    sample = dataset[0]
    assert sample["met_history"].shape == (8, 7, 10, 10)
    assert sample["rain_history"].shape == (8, 1, 10, 10)
    assert sample["target"].shape == (1, 10, 10)
    assert sample["z_lr"].shape == (1, 10, 10)
    assert sample["event_weight"].ndim == 0

    plain = ForcedRainLatentWindowDataset(
        cache,
        inputs,
        history_length=8,
        include_topography=False,
        include_rain_history=True,
    )
    mixed = dataset[0]
    plain_sample = plain[0]
    assert not torch.allclose(mixed["met_history"][:, :6], plain_sample["met_history"])
    assert torch.allclose(mixed["rain_history"], plain_sample["rain_history"])
    assert torch.allclose(mixed["target"], plain_sample["target"])


def test_forced_rain_latent_model_residual_direct_and_met_only() -> None:
    met = torch.randn(4, 8, 7, 10, 10)
    rain = torch.randn(4, 8, 1, 10, 10)
    residual_model = ForcedConvGRURainLatentDynamics(
        met_channels=7,
        latent_channels=1,
        hidden_channels=8,
        include_rain_history=True,
        prediction_mode="residual",
    )
    direct_model = ForcedConvGRURainLatentDynamics(
        met_channels=7,
        latent_channels=1,
        hidden_channels=8,
        include_rain_history=True,
        prediction_mode="direct",
    )
    met_only = ForcedConvGRURainLatentDynamics(
        met_channels=7,
        latent_channels=1,
        hidden_channels=8,
        include_rain_history=False,
        prediction_mode="direct",
    )
    assert residual_model(met, rain).shape == (4, 1, 10, 10)
    assert direct_model(met, rain).shape == (4, 1, 10, 10)
    assert met_only(met).shape == (4, 1, 10, 10)
    assert torch.isfinite(torch.mean((residual_model(met, rain) - rain[:, -1]) ** 2))


def test_forced_rain_latent_eval_and_rollout_are_finite() -> None:
    cache = _cache(20)
    dataset = ForcedRainLatentWindowDataset(
        cache,
        _forced_inputs(cache, channels=6),
        history_length=8,
        include_topography=True,
        include_rain_history=True,
    )
    loader = DataLoader(dataset, batch_size=4)
    model = ForcedConvGRURainLatentDynamics(
        met_channels=7,
        latent_channels=1,
        hidden_channels=8,
        include_rain_history=True,
    )
    frozen = HRRainBetaVAE(
        latent_channels=1,
        latent_hw=(10, 10),
        decoder_use_hr_topography=True,
        use_kl=True,
        use_observable_head=True,
    )
    metrics = evaluate_forced_rain_latent_dynamics(
        model,
        loader,
        frozen_backbone=frozen,
        device=torch.device("cpu"),
        jja_slice=slice(0, 20),
        event_threshold=None,
    )
    assert np.isfinite(metrics["full_latent"]["rmse"])
    assert metrics["arrays"]["pred_rain"].shape[1:] == (1, 50, 50)

    rollouts = rollout_forced_rain_latent_dynamics(
        model,
        dataset,
        frozen_backbone=frozen,
        device=torch.device("cpu"),
        horizons=(1, 2, 4),
        max_windows=4,
    )
    assert "1" in rollouts
    assert np.isfinite(rollouts["1"]["latent"]["rmse"])
