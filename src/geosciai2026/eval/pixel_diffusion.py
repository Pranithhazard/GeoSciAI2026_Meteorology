from __future__ import annotations

from typing import Any

import numpy as np
import torch

from geosciai2026.data.pixel_diffusion import (
    RainTransformStats,
    denormalize_lograin,
    normalize_lograin,
    standardize_residual,
    unstandardize_residual,
)

from .hr_rain_autoencoder import summarize_reconstruction_metrics


def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(np.float32, copy=False)


def _move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device):
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def _log_rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.log1p(prediction) - np.log1p(target)) ** 2)))


def _extra_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pred = prediction[:, 0]
    truth = target[:, 0]
    out = {"log_rmse": _log_rmse(prediction, target)}
    for q in (95.0, 99.0, 99.5):
        key = str(q).replace(".", "_")
        out[f"p{key}_bias"] = float(np.percentile(pred, q) - np.percentile(truth, q))
    for threshold in (1.0, 5.0):
        mask = truth > threshold
        if bool(mask.any()):
            out[f"heavy_rmse_gt_{threshold:g}"] = float(
                np.sqrt(np.mean((pred[mask] - truth[mask]) ** 2))
            )
        else:
            out[f"heavy_rmse_gt_{threshold:g}"] = float("nan")
    return out


def summarize_pixel_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    wet_threshold: float,
) -> dict[str, float]:
    metrics = summarize_reconstruction_metrics(
        prediction,
        target,
        wet_threshold=wet_threshold,
    )
    metrics.update(_extra_metrics(prediction, target))
    return metrics


def evaluate_pixel_base(
    model,
    loader,
    *,
    device: torch.device,
    stats: RainTransformStats,
    wet_threshold: float,
    jja_slice: slice,
) -> dict[str, Any]:
    model.eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    years: list[np.ndarray] = []
    timesteps: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch_to_device(batch, device)
            base_s = model(batch["x_lr"], batch["z_hr"])["base_s"]
            rain = denormalize_lograin(base_s, stats)
            predictions.append(_to_numpy(rain))
            targets.append(_to_numpy(batch["y_hr"]))
            years.append(_to_numpy(batch["year"]))
            timesteps.append(_to_numpy(batch["timestep"]))
    prediction = np.concatenate(predictions, axis=0)
    target = np.concatenate(targets, axis=0)
    year = np.concatenate(years, axis=0).astype(np.int64, copy=False)
    timestep = np.concatenate(timesteps, axis=0).astype(np.int64, copy=False)
    jja_mask = (
        (year == 1998) & (timestep >= int(jja_slice.start)) & (timestep < int(jja_slice.stop))
    )
    return {
        "full": summarize_pixel_metrics(prediction, target, wet_threshold=wet_threshold),
        "jja": summarize_pixel_metrics(
            prediction[jja_mask],
            target[jja_mask],
            wet_threshold=wet_threshold,
        ),
        "arrays": {
            "prediction": prediction,
            "target": target,
            "year": year,
            "timestep": timestep,
        },
    }


def evaluate_pixel_resdiff(
    model,
    loader,
    *,
    device: torch.device,
    stats: RainTransformStats,
    wet_threshold: float,
    sampler: str,
    sampling_steps: int,
    num_samples: int,
    sampling_seed: int | None,
    residual_scale: float = 1.0,
    jja_slice: slice,
) -> dict[str, Any]:
    model.eval()
    sample_predictions: list[np.ndarray] = []
    mean_predictions: list[np.ndarray] = []
    base_predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    residual_samples: list[np.ndarray] = []
    years: list[np.ndarray] = []
    timesteps: list[np.ndarray] = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            batch = _move_batch_to_device(batch, device)
            samples = []
            residuals = []
            for sample_idx in range(int(num_samples)):
                seed = None
                if sampling_seed is not None:
                    seed = int(sampling_seed) + batch_idx * int(num_samples) + sample_idx
                sampled = model.sample_residual(
                    x_lr=batch["x_lr"],
                    z_hr=batch["z_hr"],
                    base_s=batch["base_s"],
                    sampler=sampler,
                    sampling_steps=sampling_steps,
                    seed=seed,
                )
                residual_std = sampled["residual_std"]
                residual = unstandardize_residual(residual_std, stats) * float(residual_scale)
                rain = denormalize_lograin(batch["base_s"] + residual, stats)
                samples.append(rain)
                residuals.append(residual)

            stacked = torch.stack(samples, dim=0)
            residual_stack = torch.stack(residuals, dim=0)
            base_rain = denormalize_lograin(batch["base_s"], stats)
            sample_predictions.append(_to_numpy(stacked[0]))
            mean_predictions.append(_to_numpy(stacked.mean(dim=0)))
            base_predictions.append(_to_numpy(base_rain))
            residual_samples.append(_to_numpy(residual_stack[0]))
            targets.append(_to_numpy(batch["y_hr"]))
            years.append(_to_numpy(batch["year"]))
            timesteps.append(_to_numpy(batch["timestep"]))

    first_sample = np.concatenate(sample_predictions, axis=0)
    ensemble_mean = np.concatenate(mean_predictions, axis=0)
    base = np.concatenate(base_predictions, axis=0)
    target = np.concatenate(targets, axis=0)
    residual = np.concatenate(residual_samples, axis=0)
    year = np.concatenate(years, axis=0).astype(np.int64, copy=False)
    timestep = np.concatenate(timesteps, axis=0).astype(np.int64, copy=False)
    jja_mask = (
        (year == 1998) & (timestep >= int(jja_slice.start)) & (timestep < int(jja_slice.stop))
    )
    return {
        "full": summarize_pixel_metrics(first_sample, target, wet_threshold=wet_threshold),
        "jja": summarize_pixel_metrics(
            first_sample[jja_mask],
            target[jja_mask],
            wet_threshold=wet_threshold,
        ),
        "ensemble_full": summarize_pixel_metrics(
            ensemble_mean,
            target,
            wet_threshold=wet_threshold,
        ),
        "ensemble_jja": summarize_pixel_metrics(
            ensemble_mean[jja_mask],
            target[jja_mask],
            wet_threshold=wet_threshold,
        ),
        "base_full": summarize_pixel_metrics(base, target, wet_threshold=wet_threshold),
        "base_jja": summarize_pixel_metrics(
            base[jja_mask],
            target[jja_mask],
            wet_threshold=wet_threshold,
        ),
        "arrays": {
            "sample_prediction": first_sample,
            "ensemble_prediction": ensemble_mean,
            "base_prediction": base,
            "target": target,
            "residual_sample": residual,
            "year": year,
            "timestep": timestep,
        },
    }


def residual_target_from_batch(
    batch: dict[str, torch.Tensor],
    stats: RainTransformStats,
) -> torch.Tensor:
    residual = normalize_lograin(batch["y_hr"], stats) - batch["base_s"]
    return standardize_residual(residual, stats)
