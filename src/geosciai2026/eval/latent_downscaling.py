from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from geosciai2026.data.constants import JJA_1998_SLICE
from geosciai2026.data.latent_downscaling import LatentTargetStats, denormalize_latent_tensor
from geosciai2026.eval.hr_rain_autoencoder import summarize_reconstruction_metrics
from geosciai2026.eval.rain_latent_dynamics import (
    _observable_summary,
    flatten_eval_metrics,
    summarize_latent_metrics,
)


def _decode_latents(frozen_backbone, latent: torch.Tensor, z_hr: torch.Tensor) -> torch.Tensor:
    decoded = frozen_backbone.decode(latent, z_hr=z_hr)
    return decoded["rain_recon"]


def _predict_latent(
    model,
    batch: dict[str, torch.Tensor],
    *,
    latent_stats: LatentTargetStats,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    condition = batch["condition"].to(device)
    pred_norm = model(condition)["latent_norm"]
    pred = denormalize_latent_tensor(pred_norm, latent_stats)
    return pred_norm, pred


def _latent_l1(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(prediction - target)))


def _rain_mass_mask(rain: np.ndarray, threshold: float | None) -> np.ndarray:
    if threshold is None:
        return np.ones(rain.shape[0], dtype=bool)
    mass = rain.reshape(rain.shape[0], -1).sum(axis=1)
    return mass >= float(threshold)


def _latent_summary(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    result = summarize_latent_metrics(prediction, target)
    result["l1"] = _latent_l1(prediction, target)
    return result


def _tail_latent_summary(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    tail_abs_threshold: float | None,
) -> dict[str, float]:
    if tail_abs_threshold is None:
        return _latent_summary(prediction, target)
    mask = np.abs(target) >= float(tail_abs_threshold)
    if not mask.any():
        return {"rmse": float("nan"), "mae": float("nan"), "corr": float("nan"), "l1": float("nan")}
    pred_tail = prediction[mask].reshape(-1, 1, 1, 1)
    target_tail = target[mask].reshape(-1, 1, 1, 1)
    return _latent_summary(pred_tail, target_tail)


def evaluate_latent_downscaler(
    model,
    loader: DataLoader,
    *,
    frozen_backbone,
    latent_stats: LatentTargetStats,
    device: torch.device,
    wet_threshold: float = 0.1,
    jja_slice: slice = JJA_1998_SLICE,
    event_threshold: float | None = None,
    tail_abs_threshold: float | None = None,
) -> dict[str, Any]:
    model.eval()
    frozen_backbone.eval()
    pred_latents: list[np.ndarray] = []
    true_latents: list[np.ndarray] = []
    pred_latent_norms: list[np.ndarray] = []
    true_latent_norms: list[np.ndarray] = []
    pred_rains: list[np.ndarray] = []
    true_mu_rains: list[np.ndarray] = []
    true_rains: list[np.ndarray] = []
    years: list[np.ndarray] = []
    timesteps: list[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            target = batch["target"].to(device)
            target_norm = batch["target_norm"].to(device)
            z_hr = batch["z_hr"].to(device)
            y_hr = batch["y_hr"].to(device)
            pred_norm, pred = _predict_latent(
                model,
                batch,
                latent_stats=latent_stats,
                device=device,
            )
            pred_rain = _decode_latents(frozen_backbone, pred, z_hr)
            true_mu_rain = _decode_latents(frozen_backbone, target, z_hr)

            pred_latents.append(pred.detach().cpu().numpy())
            true_latents.append(target.detach().cpu().numpy())
            pred_latent_norms.append(pred_norm.detach().cpu().numpy())
            true_latent_norms.append(target_norm.detach().cpu().numpy())
            pred_rains.append(pred_rain.detach().cpu().numpy())
            true_mu_rains.append(true_mu_rain.detach().cpu().numpy())
            true_rains.append(y_hr.detach().cpu().numpy())
            years.append(batch["year"].numpy())
            timesteps.append(batch["timestep"].numpy())

    pred_latent = np.concatenate(pred_latents, axis=0)
    true_latent = np.concatenate(true_latents, axis=0)
    pred_latent_norm = np.concatenate(pred_latent_norms, axis=0)
    true_latent_norm = np.concatenate(true_latent_norms, axis=0)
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
        "full_latent": _latent_summary(pred_latent_norm, true_latent_norm),
        "jja_latent": _latent_summary(pred_latent_norm[jja_mask], true_latent_norm[jja_mask]),
        "event_latent": _latent_summary(
            pred_latent_norm[event_mask],
            true_latent_norm[event_mask],
        ),
        "event_jja_latent": _latent_summary(
            pred_latent_norm[event_jja_mask],
            true_latent_norm[event_jja_mask],
        ),
        "full_tail_latent": _tail_latent_summary(
            pred_latent_norm,
            true_latent_norm,
            tail_abs_threshold=tail_abs_threshold,
        ),
        "jja_tail_latent": _tail_latent_summary(
            pred_latent_norm[jja_mask],
            true_latent_norm[jja_mask],
            tail_abs_threshold=tail_abs_threshold,
        ),
        "event_tail_latent": _tail_latent_summary(
            pred_latent_norm[event_mask],
            true_latent_norm[event_mask],
            tail_abs_threshold=tail_abs_threshold,
        ),
        "event_jja_tail_latent": _tail_latent_summary(
            pred_latent_norm[event_jja_mask],
            true_latent_norm[event_jja_mask],
            tail_abs_threshold=tail_abs_threshold,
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
            "pred_latent_norm": pred_latent_norm,
            "true_latent_norm": true_latent_norm,
            "pred_rain": pred_rain_np,
            "true_mu_rain": true_mu_rain_np,
            "true_rain": true_rain_np,
            "year": year,
            "timestep": timestep,
        },
    }
    return result


def flatten_latent_downscaling_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    row = flatten_eval_metrics(metrics, persistence_metrics=None)
    for split, prefix in (
        ("event_latent", "val_event_latent"),
        ("event_jja_latent", "val_event_jja_latent"),
        ("full_tail_latent", "val_full_tail_latent"),
        ("jja_tail_latent", "val_jja_tail_latent"),
        ("event_tail_latent", "val_event_tail_latent"),
        ("event_jja_tail_latent", "val_event_jja_tail_latent"),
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


def choose_preview_index(dataset) -> int:
    rain = dataset.cache.y_hr[dataset.target_indices]
    rain_mass = rain.reshape(rain.shape[0], -1).sum(axis=1)
    return int(np.argmax(rain_mass))


def save_latent_downscaling_preview(
    model,
    sample: dict[str, torch.Tensor],
    *,
    frozen_backbone,
    latent_stats: LatentTargetStats,
    device: torch.device,
    path: str | Path,
    epoch: int,
    val_metric: float,
) -> None:
    model.eval()
    frozen_backbone.eval()
    batch = {
        key: value.unsqueeze(0) if torch.is_tensor(value) and value.ndim >= 1 else value
        for key, value in sample.items()
    }
    with torch.no_grad():
        target = batch["target"].to(device)
        z_hr = batch["z_hr"].to(device)
        y_hr = batch["y_hr"].to(device)
        pred_norm, pred = _predict_latent(
            model,
            batch,
            latent_stats=latent_stats,
            device=device,
        )
        pred_rain = _decode_latents(frozen_backbone, pred, z_hr)

    true_latent = target[0, 0].detach().cpu().numpy()
    pred_latent = pred[0, 0].detach().cpu().numpy()
    true_rain = y_hr[0, 0].detach().cpu().numpy()
    decoded_rain = pred_rain[0, 0].detach().cpu().numpy()
    latent_vmin = float(min(true_latent.min(), pred_latent.min()))
    latent_vmax = float(max(true_latent.max(), pred_latent.max()))
    rain_vmin = 0.0
    rain_vmax = float(max(true_rain.max(), decoded_rain.max(), 1.0e-6))
    year = int(sample["year"].item())
    timestep = int(sample["timestep"].item())

    fig, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
    panels = [
        ("True A5 mu", true_latent, "viridis", latent_vmin, latent_vmax),
        ("Predicted A5 mu", pred_latent, "viridis", latent_vmin, latent_vmax),
        ("True HR rain", true_rain, "Blues", rain_vmin, rain_vmax),
        ("Decoded prediction", decoded_rain, "Blues", rain_vmin, rain_vmax),
    ]
    for ax, (title, array, cmap, vmin, vmax) in zip(axes, panels, strict=True):
        im = ax.imshow(array, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        fig.colorbar(im, ax=ax, shrink=0.75)
    fig.suptitle(
        f"epoch={epoch} | year={year}, t={timestep} | val_jja_latent_l1={val_metric:.4f}"
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)
