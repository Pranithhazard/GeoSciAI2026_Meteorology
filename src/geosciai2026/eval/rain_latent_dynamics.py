from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from geosciai2026.data.constants import JJA_1998_SLICE
from geosciai2026.data.rain_observables import (
    RAIN_OBSERVABLE_NAMES,
    compute_rain_observables,
)
from geosciai2026.eval.hr_rain_autoencoder import summarize_reconstruction_metrics


def _corr(prediction: np.ndarray, target: np.ndarray) -> float:
    pred = prediction.reshape(prediction.shape[0], -1)
    truth = target.reshape(target.shape[0], -1)
    pred_flat = pred.reshape(-1)
    truth_flat = truth.reshape(-1)
    if float(pred_flat.std()) <= 1.0e-12 or float(truth_flat.std()) <= 1.0e-12:
        return float("nan")
    return float(np.corrcoef(pred_flat, truth_flat)[0, 1])


def summarize_latent_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    diff = prediction - target
    return {
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "mae": float(np.mean(np.abs(diff))),
        "corr": _corr(prediction, target),
    }


def _observable_summary(
    pred_rain: torch.Tensor,
    true_rain: torch.Tensor,
) -> dict[str, dict[str, float]]:
    pred_obs = compute_rain_observables(pred_rain).detach().cpu().numpy()
    true_obs = compute_rain_observables(true_rain).detach().cpu().numpy()
    result: dict[str, dict[str, float]] = {}
    for index, name in enumerate(RAIN_OBSERVABLE_NAMES):
        pred = pred_obs[:, index]
        truth = true_obs[:, index]
        diff = pred - truth
        corr = float("nan")
        if float(pred.std()) > 1.0e-12 and float(truth.std()) > 1.0e-12:
            corr = float(np.corrcoef(pred, truth)[0, 1])
        result[name] = {
            "mae": float(np.mean(np.abs(diff))),
            "rmse": float(np.sqrt(np.mean(diff**2))),
            "corr": corr,
        }
    return result


def _flat_observable_metrics(prefix: str, metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    flat: dict[str, float] = {}
    for name, values in metrics.items():
        safe_name = name.replace(" ", "_")
        flat[f"{prefix}_{safe_name}_mae"] = float(values["mae"])
        flat[f"{prefix}_{safe_name}_rmse"] = float(values["rmse"])
        flat[f"{prefix}_{safe_name}_corr"] = float(values["corr"])
    return flat


def _decode_latents(frozen_backbone, latent: torch.Tensor, z_hr: torch.Tensor) -> torch.Tensor:
    decoded = frozen_backbone.decode(latent, z_hr=z_hr)
    return decoded["rain_recon"]


def evaluate_rain_latent_dynamics(
    model,
    loader: DataLoader,
    *,
    frozen_backbone,
    device: torch.device,
    wet_threshold: float = 0.1,
    jja_slice: slice = JJA_1998_SLICE,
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
            history = batch["history"].to(device)
            target = batch["target"].to(device)
            z_hr = batch["z_hr"].to(device)
            y_hr = batch["y_hr"].to(device)
            pred = model(history)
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

    pred_rain_t = torch.from_numpy(pred_rain_np)
    true_rain_t = torch.from_numpy(true_rain_np)
    result: dict[str, Any] = {
        "full_latent": summarize_latent_metrics(pred_latent, true_latent),
        "jja_latent": summarize_latent_metrics(pred_latent[jja_mask], true_latent[jja_mask]),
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


def flatten_eval_metrics(
    metrics: dict[str, Any],
    *,
    persistence_metrics: dict[str, Any] | None = None,
) -> dict[str, float]:
    row: dict[str, float] = {}
    for split, prefix in (("full_latent", "val_full_latent"), ("jja_latent", "val_jja_latent")):
        for key, value in metrics[split].items():
            row[f"{prefix}_{key}"] = float(value)
    for split, prefix in (("full_rain", "val_full_rain"), ("jja_rain", "val_jja_rain")):
        for key, value in metrics[split].items():
            row[f"{prefix}_{key}"] = float(value)
    for split, prefix in (
        ("full_rain_vs_true_mu_decode", "val_full_pred_vs_mu_decode"),
        ("jja_rain_vs_true_mu_decode", "val_jja_pred_vs_mu_decode"),
    ):
        row[f"{prefix}_rmse"] = float(metrics[split]["rmse"])
    row.update(_flat_observable_metrics("val_full_obs", metrics["observables_full"]))
    row.update(_flat_observable_metrics("val_jja_obs", metrics["observables_jja"]))

    if persistence_metrics is not None:
        pers_full = float(persistence_metrics["full_latent"]["rmse"])
        pers_jja = float(persistence_metrics["jja_latent"]["rmse"])
        row["val_full_latent_skill_vs_persistence"] = 1.0 - row["val_full_latent_rmse"] / max(
            pers_full, 1.0e-12
        )
        row["val_jja_latent_skill_vs_persistence"] = 1.0 - row["val_jja_latent_rmse"] / max(
            pers_jja, 1.0e-12
        )
    else:
        row["val_full_latent_skill_vs_persistence"] = float("nan")
        row["val_jja_latent_skill_vs_persistence"] = float("nan")
    return row


def rollout_rain_latent_dynamics(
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
                final_index = int(target_index) + int(horizon) - 1
                if final_index >= cache.mu.shape[0]:
                    continue
                if cache.year[final_index] != cache.year[target_index]:
                    continue
                if cache.timestep[final_index] != cache.timestep[target_index] + int(horizon) - 1:
                    continue
                history = torch.from_numpy(
                    cache.mu[target_index - dataset.history_length : target_index]
                ).unsqueeze(0).to(device)
                for _ in range(int(horizon)):
                    pred = model(history)
                    history = torch.cat([history[:, 1:], pred.unsqueeze(1)], dim=1)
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
