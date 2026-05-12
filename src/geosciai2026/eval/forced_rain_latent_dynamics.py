from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from geosciai2026.data.constants import JJA_1998_SLICE
from geosciai2026.eval.hr_rain_autoencoder import summarize_reconstruction_metrics
from geosciai2026.eval.rain_latent_dynamics import (
    _observable_summary,
    flatten_eval_metrics,
    summarize_latent_metrics,
)


def _decode_latents(frozen_backbone, latent: torch.Tensor, z_hr: torch.Tensor) -> torch.Tensor:
    decoded = frozen_backbone.decode(latent, z_hr=z_hr)
    return decoded["rain_recon"]


def _predict(model, batch: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    met_history = batch["met_history"].to(device)
    rain_history = batch["rain_history"].to(device)
    return model(met_history, rain_history)


def _rain_mass_mask(rain: np.ndarray, threshold: float | None) -> np.ndarray:
    if threshold is None:
        return np.ones(rain.shape[0], dtype=bool)
    mass = rain.reshape(rain.shape[0], -1).sum(axis=1)
    return mass >= float(threshold)


def evaluate_forced_rain_latent_dynamics(
    model,
    loader: DataLoader,
    *,
    frozen_backbone,
    device: torch.device,
    wet_threshold: float = 0.1,
    jja_slice: slice = JJA_1998_SLICE,
    event_threshold: float | None = None,
) -> dict[str, Any]:
    model.eval()
    frozen_backbone.eval()
    pred_latents: list[np.ndarray] = []
    true_latents: list[np.ndarray] = []
    pred_rains: list[np.ndarray] = []
    true_mu_rains: list[np.ndarray] = []
    true_rains: list[np.ndarray] = []
    years: list[np.ndarray] = []
    timesteps: list[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            target = batch["target"].to(device)
            z_hr = batch["z_hr"].to(device)
            y_hr = batch["y_hr"].to(device)
            pred = _predict(model, batch, device)
            pred_rain = _decode_latents(frozen_backbone, pred, z_hr)
            true_mu_rain = _decode_latents(frozen_backbone, target, z_hr)

            pred_latents.append(pred.detach().cpu().numpy())
            true_latents.append(target.detach().cpu().numpy())
            pred_rains.append(pred_rain.detach().cpu().numpy())
            true_mu_rains.append(true_mu_rain.detach().cpu().numpy())
            true_rains.append(y_hr.detach().cpu().numpy())
            years.append(batch["year"].numpy())
            timesteps.append(batch["timestep"].numpy())

    pred_latent = np.concatenate(pred_latents, axis=0)
    true_latent = np.concatenate(true_latents, axis=0)
    pred_rain_np = np.concatenate(pred_rains, axis=0)
    true_mu_rain_np = np.concatenate(true_mu_rains, axis=0)
    true_rain_np = np.concatenate(true_rains, axis=0)
    year = np.concatenate(years).astype(np.int64, copy=False)
    timestep = np.concatenate(timesteps).astype(np.int64, copy=False)
    jja_mask = (year == 1998) & (timestep >= jja_slice.start) & (timestep < jja_slice.stop)
    event_mask = _rain_mass_mask(true_rain_np, event_threshold)
    event_jja_mask = event_mask & jja_mask

    pred_rain_t = torch.from_numpy(pred_rain_np)
    true_rain_t = torch.from_numpy(true_rain_np)
    result: dict[str, Any] = {
        "full_latent": summarize_latent_metrics(pred_latent, true_latent),
        "jja_latent": summarize_latent_metrics(pred_latent[jja_mask], true_latent[jja_mask]),
        "event_latent": summarize_latent_metrics(pred_latent[event_mask], true_latent[event_mask]),
        "event_jja_latent": summarize_latent_metrics(
            pred_latent[event_jja_mask],
            true_latent[event_jja_mask],
        ),
        "full_rain": summarize_reconstruction_metrics(
            pred_rain_np,
            true_rain_np,
            wet_threshold=wet_threshold,
        ),
        "jja_rain": summarize_reconstruction_metrics(
            pred_rain_np[jja_mask],
            true_rain_np[jja_mask],
            wet_threshold=wet_threshold,
        ),
        "event_rain": summarize_reconstruction_metrics(
            pred_rain_np[event_mask],
            true_rain_np[event_mask],
            wet_threshold=wet_threshold,
        ),
        "event_jja_rain": summarize_reconstruction_metrics(
            pred_rain_np[event_jja_mask],
            true_rain_np[event_jja_mask],
            wet_threshold=wet_threshold,
        ),
        "full_rain_vs_true_mu_decode": summarize_reconstruction_metrics(
            pred_rain_np,
            true_mu_rain_np,
            wet_threshold=wet_threshold,
        ),
        "jja_rain_vs_true_mu_decode": summarize_reconstruction_metrics(
            pred_rain_np[jja_mask],
            true_mu_rain_np[jja_mask],
            wet_threshold=wet_threshold,
        ),
        "observables_full": _observable_summary(pred_rain_t, true_rain_t),
        "observables_jja": _observable_summary(pred_rain_t[jja_mask], true_rain_t[jja_mask]),
        "arrays": {
            "pred_latent": pred_latent,
            "true_latent": true_latent,
            "pred_rain": pred_rain_np,
            "true_mu_rain": true_mu_rain_np,
            "true_rain": true_rain_np,
            "year": year,
            "timestep": timestep,
        },
    }
    return result


def flatten_forced_eval_metrics(
    metrics: dict[str, Any],
    *,
    persistence_metrics: dict[str, Any] | None = None,
) -> dict[str, float]:
    row = flatten_eval_metrics(metrics, persistence_metrics=persistence_metrics)
    for split, prefix in (
        ("event_latent", "val_event_latent"),
        ("event_jja_latent", "val_event_jja_latent"),
    ):
        for key, value in metrics[split].items():
            row[f"{prefix}_{key}"] = float(value)
    for split, prefix in (
        ("event_rain", "val_event_rain"),
        ("event_jja_rain", "val_event_jja_rain"),
    ):
        for key, value in metrics[split].items():
            row[f"{prefix}_{key}"] = float(value)
    return row


def rollout_forced_rain_latent_dynamics(
    model,
    dataset,
    *,
    frozen_backbone,
    device: torch.device,
    horizons: tuple[int, ...] = (1, 2, 4, 8),
    max_windows: int | None = None,
    wet_threshold: float = 0.1,
) -> dict[str, Any]:
    model.eval()
    frozen_backbone.eval()
    cache = dataset.cache
    inputs = dataset.inputs
    starts = dataset.target_indices
    if max_windows is not None:
        starts = starts[: int(max_windows)]

    results: dict[str, Any] = {}
    with torch.no_grad():
        for horizon in horizons:
            pred_latents: list[np.ndarray] = []
            true_latents: list[np.ndarray] = []
            pred_rains: list[np.ndarray] = []
            true_rains: list[np.ndarray] = []
            years: list[int] = []
            timesteps: list[int] = []
            for target_index in starts:
                target_index = int(target_index)
                final_index = target_index + int(horizon) - 1
                if final_index >= cache.mu.shape[0]:
                    continue
                if cache.year[final_index] != cache.year[target_index]:
                    continue
                if cache.timestep[final_index] != cache.timestep[target_index] + int(horizon) - 1:
                    continue
                rain_history = torch.from_numpy(
                    cache.mu[target_index - dataset.history_length : target_index]
                ).unsqueeze(0).to(device)
                pred = None
                for step in range(int(horizon)):
                    current_target = target_index + step
                    current_start = current_target - dataset.history_length
                    met_history_np = inputs.met[current_start:current_target]
                    if dataset.include_topography:
                        topo_history = np.repeat(
                            inputs.z_lr[current_target][None, ...],
                            dataset.history_length,
                            axis=0,
                        )
                        met_history_np = np.concatenate([met_history_np, topo_history], axis=1)
                    met_history = torch.from_numpy(met_history_np).unsqueeze(0).to(device)
                    pred = model(met_history, rain_history)
                    rain_history = torch.cat([rain_history[:, 1:], pred.unsqueeze(1)], dim=1)
                assert pred is not None
                z_hr = torch.from_numpy(cache.z_hr[final_index]).unsqueeze(0).to(device)
                rain = _decode_latents(frozen_backbone, pred, z_hr)
                pred_latents.append(pred.detach().cpu().numpy())
                true_latents.append(cache.mu[final_index : final_index + 1])
                pred_rains.append(rain.detach().cpu().numpy())
                true_rains.append(cache.y_hr[final_index : final_index + 1])
                years.append(int(cache.year[final_index]))
                timesteps.append(int(cache.timestep[final_index]))
            if not pred_latents:
                continue
            pred_latent_np = np.concatenate(pred_latents, axis=0)
            true_latent_np = np.concatenate(true_latents, axis=0)
            pred_rain_np = np.concatenate(pred_rains, axis=0)
            true_rain_np = np.concatenate(true_rains, axis=0)
            results[str(horizon)] = {
                "latent": summarize_latent_metrics(pred_latent_np, true_latent_np),
                "rain": summarize_reconstruction_metrics(
                    pred_rain_np,
                    true_rain_np,
                    wet_threshold=wet_threshold,
                ),
                "arrays": {
                    "pred_latent": pred_latent_np[:16],
                    "true_latent": true_latent_np[:16],
                    "pred_rain": pred_rain_np[:16],
                    "true_rain": true_rain_np[:16],
                    "year": np.asarray(years[:16], dtype=np.int64),
                    "timestep": np.asarray(timesteps[:16], dtype=np.int64),
                },
            }
    return results
