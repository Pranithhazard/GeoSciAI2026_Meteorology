from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from geosciai2026.data.final_boss import (
    LatentStats,
    RainTransformStats,
    denormalize_latent_tensor,
    denormalize_lograin_tensor,
)


def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(np.float32, copy=False)


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def occurrence_scores(
    prediction: np.ndarray, target: np.ndarray, threshold: float
) -> dict[str, float]:
    pred_wet = prediction >= float(threshold)
    true_wet = target >= float(threshold)
    hits = float(np.logical_and(pred_wet, true_wet).sum())
    false = float(np.logical_and(pred_wet, ~true_wet).sum())
    miss = float(np.logical_and(~pred_wet, true_wet).sum())
    precision = hits / max(hits + false, 1.0)
    recall = hits / max(hits + miss, 1.0)
    f1 = 0.0 if precision + recall <= 0.0 else 2.0 * precision * recall / (precision + recall)
    csi = hits / max(hits + false + miss, 1.0)
    return {
        f"precision_{threshold:g}mm": precision,
        f"recall_{threshold:g}mm": recall,
        f"f1_{threshold:g}mm": f1,
        f"csi_{threshold:g}mm": csi,
    }


def _safe_corr(prediction: np.ndarray, target: np.ndarray) -> float:
    pred = prediction.reshape(prediction.shape[0], -1)
    true = target.reshape(target.shape[0], -1)
    values: list[float] = []
    for pred_row, true_row in zip(pred, true, strict=False):
        pred_std = float(pred_row.std())
        true_std = float(true_row.std())
        if pred_std <= 1.0e-8 or true_std <= 1.0e-8:
            values.append(1.0 if np.allclose(pred_row, true_row) else 0.0)
        else:
            values.append(float(np.corrcoef(pred_row, true_row)[0, 1]))
    return float(np.mean(values)) if values else 0.0


def _ssim_like(prediction: np.ndarray, target: np.ndarray) -> float:
    pred = prediction.reshape(prediction.shape[0], -1).astype(np.float64, copy=False)
    true = target.reshape(target.shape[0], -1).astype(np.float64, copy=False)
    values: list[float] = []
    for pred_row, true_row in zip(pred, true, strict=False):
        data_range = max(float(true_row.max() - true_row.min()), 1.0)
        c1 = (0.01 * data_range) ** 2
        c2 = (0.03 * data_range) ** 2
        mu_x = float(pred_row.mean())
        mu_y = float(true_row.mean())
        var_x = float(pred_row.var())
        var_y = float(true_row.var())
        cov = float(np.mean((pred_row - mu_x) * (true_row - mu_y)))
        denom = (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
        values.append(
            0.0 if denom <= 0.0 else float(((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / denom)
        )
    return float(np.mean(values)) if values else 0.0


def _centroid_error(prediction: np.ndarray, target: np.ndarray) -> float:
    pred = prediction[:, 0]
    true = target[:, 0]
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, pred.shape[-2], dtype=np.float64),
        np.linspace(0.0, 1.0, pred.shape[-1], dtype=np.float64),
        indexing="ij",
    )
    errors: list[float] = []
    for pred_field, true_field in zip(pred, true, strict=False):
        pred_mass = float(pred_field.sum())
        true_mass = float(true_field.sum())
        if pred_mass <= 1.0e-8 and true_mass <= 1.0e-8:
            errors.append(0.0)
        elif pred_mass <= 1.0e-8 or true_mass <= 1.0e-8:
            errors.append(float(np.sqrt(2.0)))
        else:
            px = float((pred_field * xx).sum() / pred_mass)
            py = float((pred_field * yy).sum() / pred_mass)
            tx = float((true_field * xx).sum() / true_mass)
            ty = float((true_field * yy).sum() / true_mass)
            errors.append(float(np.hypot(px - tx, py - ty)))
    return float(np.mean(errors)) if errors else 0.0


def summarize_rain(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pred = prediction.astype(np.float32, copy=False)
    true = target.astype(np.float32, copy=False)
    diff = pred - true
    result = {
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "mae": float(np.mean(np.abs(diff))),
        "wet_fraction_bias": float((pred >= 0.1).mean() - (true >= 0.1).mean()),
        "total_rain_bias": float(
            np.mean(
                pred.reshape(pred.shape[0], -1).sum(axis=1)
                - true.reshape(true.shape[0], -1).sum(axis=1)
            )
        ),
        "max_rain_bias": float(pred.max(axis=(1, 2, 3)).mean() - true.max(axis=(1, 2, 3)).mean()),
        "p95_bias": float(np.percentile(pred, 95) - np.percentile(true, 95)),
        "p99_bias": float(np.percentile(pred, 99) - np.percentile(true, 99)),
        "pearson": _safe_corr(pred, true),
        "ssim_like": _ssim_like(pred, true),
        "centroid_error": _centroid_error(pred, true),
    }
    for threshold in (0.1, 1.0, 5.0):
        result.update(occurrence_scores(pred, true, threshold))
    return result


def summarize_latent(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    diff = prediction - target
    return {
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "mae": float(np.mean(np.abs(diff))),
        "corr": _safe_corr(prediction, target),
    }


@torch.no_grad()
def evaluate_final_boss_autoencoder(
    model,
    loader: DataLoader,
    *,
    device: torch.device,
    rain_stats: RainTransformStats,
) -> dict[str, Any]:
    model.eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    latents: list[np.ndarray] = []
    years: list[np.ndarray] = []
    timesteps: list[np.ndarray] = []
    for batch in loader:
        batch = _move_batch(batch, device)
        output = model(batch["x_lograin_norm"], batch["z_hr"], sample_posterior=False)
        pred_rain = denormalize_lograin_tensor(output["recon_norm"], rain_stats)
        predictions.append(_to_numpy(pred_rain))
        targets.append(_to_numpy(batch["y_hr"]))
        latents.append(_to_numpy(output["mu"]))
        years.append(_to_numpy(batch["year"]).astype(np.int64, copy=False))
        timesteps.append(_to_numpy(batch["timestep"]).astype(np.int64, copy=False))
    arrays = {
        "prediction": np.concatenate(predictions, axis=0),
        "target": np.concatenate(targets, axis=0),
        "latent": np.concatenate(latents, axis=0),
        "year": np.concatenate(years, axis=0),
        "timestep": np.concatenate(timesteps, axis=0),
    }
    jja_mask = (arrays["year"] == 1998) & (arrays["timestep"] >= 604) & (arrays["timestep"] < 972)
    return {
        "full": summarize_rain(arrays["prediction"], arrays["target"]),
        "jja": summarize_rain(arrays["prediction"][jja_mask], arrays["target"][jja_mask]),
        "arrays": arrays,
    }


@torch.no_grad()
def decode_final_boss_latent(
    autoencoder,
    latent_norm: torch.Tensor,
    z_hr: torch.Tensor,
    *,
    latent_stats: LatentStats,
    rain_stats: RainTransformStats,
) -> torch.Tensor:
    latent = denormalize_latent_tensor(latent_norm, latent_stats)
    return denormalize_lograin_tensor(autoencoder.decode(latent, z_hr=z_hr), rain_stats)


def select_best_sample(samples: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    errors = torch.mean(torch.abs(samples - target.unsqueeze(0)), dim=(2, 3, 4))
    best = torch.argmin(errors, dim=0)
    return samples[best, torch.arange(target.shape[0], device=target.device)]


@torch.no_grad()
def sample_final_boss_latent_model(
    model,
    batch: dict[str, torch.Tensor],
    *,
    variant: str,
    source_mode: str,
    num_samples: int,
    sampling_steps: int,
    device: torch.device,
    seed: int = 123,
    sampler: str = "ddim",
    eta: float = 0.0,
    si_integrator: str = "em",
    si_sigma_sample: float | None = None,
    deterministic_source_model=None,
) -> torch.Tensor:
    condition = batch["condition"].to(device)
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    if variant == "deterministic":
        sample = model(condition)["latent_norm"]
        return sample.unsqueeze(0).repeat(int(num_samples), 1, 1, 1, 1)
    if variant == "si":
        if source_mode == "fg_anchor":
            if deterministic_source_model is None:
                raise ValueError("deterministic_source_model is required for fg_anchor")
            source = deterministic_source_model(condition)["latent_norm"]
        else:
            source = batch["lr_anchor_norm"].to(device)
    samples: list[torch.Tensor] = []
    for _ in range(int(num_samples)):
        if variant == "ddpm":
            sample = model.sample(
                condition,
                sampling_steps=int(sampling_steps),
                sampler=sampler,
                eta=float(eta),
                generator=generator,
            )
        elif variant == "si":
            sample = model.sample(
                source,
                condition,
                sampling_steps=int(sampling_steps),
                integrator=si_integrator,
                sigma_sample=si_sigma_sample,
                generator=generator,
            )
        else:
            raise ValueError(f"Unsupported final-boss latent variant: {variant}")
        samples.append(sample)
    return torch.stack(samples, dim=0)


@torch.no_grad()
def evaluate_final_boss_latent_model(
    model,
    loader: DataLoader,
    *,
    autoencoder,
    latent_stats: LatentStats,
    rain_stats: RainTransformStats,
    device: torch.device,
    variant: str,
    source_mode: str = "lr_anchor",
    num_samples: int = 16,
    sampling_steps: int = 50,
    seed: int = 123,
    sampler: str = "ddim",
    eta: float = 0.0,
    si_integrator: str = "em",
    si_sigma_sample: float | None = None,
    deterministic_source_model=None,
) -> dict[str, Any]:
    model.eval()
    autoencoder.eval()
    if deterministic_source_model is not None:
        deterministic_source_model.eval()
    sample_latents: list[np.ndarray] = []
    ensemble_latents: list[np.ndarray] = []
    best_latents: list[np.ndarray] = []
    true_latents: list[np.ndarray] = []
    sample_rains: list[np.ndarray] = []
    ensemble_rains: list[np.ndarray] = []
    best_rains: list[np.ndarray] = []
    true_rains: list[np.ndarray] = []
    years: list[np.ndarray] = []
    timesteps: list[np.ndarray] = []
    diversity_sum = 0.0
    diversity_count = 0
    for batch_index, batch in enumerate(loader):
        batch = _move_batch(batch, device)
        target = batch["target_norm"]
        samples = sample_final_boss_latent_model(
            model,
            batch,
            variant=variant,
            source_mode=source_mode,
            num_samples=num_samples,
            sampling_steps=sampling_steps,
            device=device,
            seed=seed + batch_index * 1009,
            sampler=sampler,
            eta=eta,
            si_integrator=si_integrator,
            si_sigma_sample=si_sigma_sample,
            deterministic_source_model=deterministic_source_model,
        )
        if num_samples > 1:
            batch_diversity = torch.std(samples, dim=0, unbiased=False).mean()
            batch_size = int(samples.shape[1])
            diversity_sum += float(batch_diversity.detach().cpu()) * batch_size
            diversity_count += batch_size
        ensemble = samples.mean(dim=0)
        best = select_best_sample(samples, target)
        sample_rain = decode_final_boss_latent(
            autoencoder,
            samples[0],
            batch["z_hr"],
            latent_stats=latent_stats,
            rain_stats=rain_stats,
        )
        ensemble_rain = decode_final_boss_latent(
            autoencoder,
            ensemble,
            batch["z_hr"],
            latent_stats=latent_stats,
            rain_stats=rain_stats,
        )
        best_rain = decode_final_boss_latent(
            autoencoder,
            best,
            batch["z_hr"],
            latent_stats=latent_stats,
            rain_stats=rain_stats,
        )
        sample_latents.append(_to_numpy(samples[0]))
        ensemble_latents.append(_to_numpy(ensemble))
        best_latents.append(_to_numpy(best))
        true_latents.append(_to_numpy(target))
        sample_rains.append(_to_numpy(sample_rain))
        ensemble_rains.append(_to_numpy(ensemble_rain))
        best_rains.append(_to_numpy(best_rain))
        true_rains.append(_to_numpy(batch["y_hr"]))
        years.append(_to_numpy(batch["year"]).astype(np.int64, copy=False))
        timesteps.append(_to_numpy(batch["timestep"]).astype(np.int64, copy=False))
    arrays = {
        "sample_latent": np.concatenate(sample_latents, axis=0),
        "ensemble_latent": np.concatenate(ensemble_latents, axis=0),
        "best_latent": np.concatenate(best_latents, axis=0),
        "true_latent": np.concatenate(true_latents, axis=0),
        "sample_rain": np.concatenate(sample_rains, axis=0),
        "ensemble_rain": np.concatenate(ensemble_rains, axis=0),
        "best_rain": np.concatenate(best_rains, axis=0),
        "true_rain": np.concatenate(true_rains, axis=0),
        "year": np.concatenate(years, axis=0),
        "timestep": np.concatenate(timesteps, axis=0),
    }
    result: dict[str, Any] = {"arrays": arrays}
    for key in ("sample", "ensemble", "best"):
        result[f"{key}_latent"] = summarize_latent(arrays[f"{key}_latent"], arrays["true_latent"])
        result[f"{key}_rain"] = summarize_rain(arrays[f"{key}_rain"], arrays["true_rain"])
    if num_samples > 1:
        result["latent_diversity"] = diversity_sum / max(diversity_count, 1)
    else:
        result["latent_diversity"] = 0.0
    return result
