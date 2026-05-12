from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from geosciai2026.data.a5_latent_generative import encode_lr_rain_anchor
from geosciai2026.data.latent_downscaling import LatentTargetStats, denormalize_latent_tensor
from geosciai2026.eval.hr_rain_autoencoder import summarize_reconstruction_metrics
from geosciai2026.eval.rain_latent_dynamics import (
    _observable_summary,
    flatten_eval_metrics,
    summarize_latent_metrics,
)


def _decode_latents(frozen_backbone, latent_norm: torch.Tensor, z_hr: torch.Tensor, stats):
    latent = denormalize_latent_tensor(latent_norm, stats)
    return frozen_backbone.decode(latent, z_hr=z_hr)["rain_recon"]


def _rain_mass_mask(rain: np.ndarray, threshold: float | None) -> np.ndarray:
    if threshold is None:
        return np.ones(rain.shape[0], dtype=bool)
    mass = rain.reshape(rain.shape[0], -1).sum(axis=1)
    return mass >= float(threshold)


def _latent_l1(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(prediction - target)))


def _latent_summary(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    if prediction.shape[0] == 0:
        return {"rmse": 0.0, "mae": 0.0, "corr": 0.0, "l1": 0.0}
    result = summarize_latent_metrics(prediction, target)
    result["l1"] = _latent_l1(prediction, target)
    return result


def _safe_corr(prediction: np.ndarray, target: np.ndarray) -> float:
    pred = prediction.reshape(prediction.shape[0], -1)
    true = target.reshape(target.shape[0], -1)
    values: list[float] = []
    for pred_row, true_row in zip(pred, true, strict=False):
        pred_std = float(np.std(pred_row))
        true_std = float(np.std(true_row))
        if pred_std <= 1.0e-8 or true_std <= 1.0e-8:
            values.append(1.0 if np.allclose(pred_row, true_row) else 0.0)
        else:
            values.append(float(np.corrcoef(pred_row, true_row)[0, 1]))
    return float(np.mean(values)) if values else 0.0


def _global_ssim_like(prediction: np.ndarray, target: np.ndarray) -> float:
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
        cov_xy = float(np.mean((pred_row - mu_x) * (true_row - mu_y)))
        denom = (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
        if denom <= 0.0:
            values.append(1.0 if np.allclose(pred_row, true_row) else 0.0)
        else:
            values.append(float(((2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)) / denom))
    return float(np.mean(values)) if values else 0.0


def _csi(prediction: np.ndarray, target: np.ndarray, threshold: float) -> float:
    pred_wet = prediction >= float(threshold)
    true_wet = target >= float(threshold)
    hits = np.logical_and(pred_wet, true_wet).sum()
    misses = np.logical_and(~pred_wet, true_wet).sum()
    false_alarms = np.logical_and(pred_wet, ~true_wet).sum()
    denom = hits + misses + false_alarms
    return float(hits / denom) if denom > 0 else 1.0


def _centroid_error(prediction: np.ndarray, target: np.ndarray) -> float:
    pred = prediction[:, 0]
    true = target[:, 0]
    height, width = pred.shape[-2:]
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, height, dtype=np.float64),
        np.linspace(0.0, 1.0, width, dtype=np.float64),
        indexing="ij",
    )
    errors: list[float] = []
    for pred_field, true_field in zip(pred, true, strict=False):
        pred_mass = float(pred_field.sum())
        true_mass = float(true_field.sum())
        if pred_mass <= 1.0e-8 and true_mass <= 1.0e-8:
            errors.append(0.0)
            continue
        if pred_mass <= 1.0e-8 or true_mass <= 1.0e-8:
            errors.append(float(np.sqrt(2.0)))
            continue
        pred_x = float((pred_field * xx).sum() / pred_mass)
        pred_y = float((pred_field * yy).sum() / pred_mass)
        true_x = float((true_field * xx).sum() / true_mass)
        true_y = float((true_field * yy).sum() / true_mass)
        errors.append(float(np.hypot(pred_x - true_x, pred_y - true_y)))
    return float(np.mean(errors)) if errors else 0.0


def _morphology_summary(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    if prediction.shape[0] == 0:
        return {
            "pearson": 0.0,
            "ssim_like": 0.0,
            "csi_1mm": 0.0,
            "csi_5mm": 0.0,
            "centroid_error": 0.0,
            "rain_mass_bias": 0.0,
        }
    return {
        "pearson": _safe_corr(prediction, target),
        "ssim_like": _global_ssim_like(prediction, target),
        "csi_1mm": _csi(prediction, target, 1.0),
        "csi_5mm": _csi(prediction, target, 5.0),
        "centroid_error": _centroid_error(prediction, target),
        "rain_mass_bias": float(
            np.mean(
                prediction.reshape(prediction.shape[0], -1).sum(axis=1)
                - target.reshape(target.shape[0], -1).sum(axis=1)
            )
        ),
    }


def _best_indices(samples: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    errors = torch.mean(torch.abs(samples - target.unsqueeze(0)), dim=(2, 3, 4))
    return torch.argmin(errors, dim=0)


def _select_best(samples: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    best = _best_indices(samples, target)
    return samples[best, torch.arange(target.shape[0], device=target.device)]


def combine_gated_samples(
    dry_samples: torch.Tensor,
    wet_samples: torch.Tensor,
    dry_mask: torch.Tensor,
) -> torch.Tensor:
    dry_mask_view = dry_mask.to(dtype=torch.bool, device=dry_samples.device).view(1, -1, 1, 1, 1)
    return torch.where(dry_mask_view, dry_samples, wet_samples)


@torch.no_grad()
def sample_a5_latent_generator(
    model,
    batch: dict[str, torch.Tensor],
    *,
    frozen_backbone,
    latent_stats: LatentTargetStats,
    device: torch.device,
    variant: str,
    num_samples: int,
    sampling_steps: int,
    sampler: str = "ddim",
    eta: float = 0.0,
    bridge_stochastic: bool = True,
    seed: int = 123,
    x0_clip: float | None = None,
) -> torch.Tensor:
    condition = batch["condition"].to(device)
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    samples: list[torch.Tensor] = []
    if variant == "bridge":
        source = encode_lr_rain_anchor(
            frozen_backbone,
            batch["lr_rain"],
            latent_stats=latent_stats,
            device=device,
        )
    else:
        source = None
    for _ in range(int(num_samples)):
        if variant == "bridge":
            assert source is not None
            sample = model.sample(
                source,
                condition,
                sampling_steps=int(sampling_steps),
                stochastic=bridge_stochastic,
                generator=generator,
            )
        else:
            sample = model.sample(
                condition,
                sampling_steps=int(sampling_steps),
                sampler=sampler,
                eta=float(eta),
                x0_clip=x0_clip,
                generator=generator,
            )
        samples.append(sample.detach())
    return torch.stack(samples, dim=0)


def summarize_a5_generative_arrays(
    arrays: dict[str, np.ndarray],
    *,
    wet_threshold: float = 0.1,
    event_threshold: float | None = None,
) -> dict[str, Any]:
    event_mask = _rain_mass_mask(arrays["true_rain"], event_threshold)
    result: dict[str, Any] = {"arrays": arrays}
    for pred_key, prefix in (
        ("sample", "sample"),
        ("ensemble", "ensemble"),
        ("best", "bestofn"),
    ):
        latent = (
            arrays[f"{pred_key}_latent_norm"]
            if pred_key != "best"
            else arrays["best_latent_norm"]
        )
        rain = arrays[f"{pred_key}_rain"] if pred_key != "best" else arrays["best_rain"]
        result[f"{prefix}_latent"] = _latent_summary(latent, arrays["true_latent_norm"])
        result[f"{prefix}_rain"] = summarize_reconstruction_metrics(
            rain,
            arrays["true_rain"],
            wet_threshold=wet_threshold,
        )
        result[f"{prefix}_morphology"] = _morphology_summary(rain, arrays["true_rain"])
        result[f"event_{prefix}_latent"] = _latent_summary(
            latent[event_mask],
            arrays["true_latent_norm"][event_mask],
        )
        result[f"event_{prefix}_rain"] = summarize_reconstruction_metrics(
            rain[event_mask],
            arrays["true_rain"][event_mask],
            wet_threshold=wet_threshold,
        )
        result[f"event_{prefix}_morphology"] = _morphology_summary(
            rain[event_mask],
            arrays["true_rain"][event_mask],
        )
        result[f"{prefix}_observables"] = _observable_summary(
            torch.from_numpy(rain),
            torch.from_numpy(arrays["true_rain"]),
        )
    result["true_mu_rain"] = summarize_reconstruction_metrics(
        arrays["true_mu_rain"],
        arrays["true_rain"],
        wet_threshold=wet_threshold,
    )
    result["true_mu_morphology"] = _morphology_summary(
        arrays["true_mu_rain"],
        arrays["true_rain"],
    )
    return result


def evaluate_a5_latent_generator(
    model,
    loader: DataLoader,
    *,
    frozen_backbone,
    latent_stats: LatentTargetStats,
    device: torch.device,
    variant: str,
    num_samples: int = 16,
    sampling_steps: int = 50,
    sampler: str = "ddim",
    eta: float = 0.0,
    bridge_stochastic: bool = True,
    seed: int = 123,
    wet_threshold: float = 0.1,
    event_threshold: float | None = None,
    x0_clip: float | None = None,
) -> dict[str, Any]:
    model.eval()
    frozen_backbone.eval()
    sample_latents: list[np.ndarray] = []
    mean_latents: list[np.ndarray] = []
    best_latents: list[np.ndarray] = []
    true_latents: list[np.ndarray] = []
    sample_rains: list[np.ndarray] = []
    mean_rains: list[np.ndarray] = []
    best_rains: list[np.ndarray] = []
    true_mu_rains: list[np.ndarray] = []
    true_rains: list[np.ndarray] = []
    lr_rains: list[np.ndarray] = []
    years: list[np.ndarray] = []
    timesteps: list[np.ndarray] = []

    for batch_index, batch in enumerate(loader):
        target_norm = batch["target_norm"].to(device)
        z_hr = batch["z_hr"].to(device)
        y_hr = batch["y_hr"].to(device)
        samples = sample_a5_latent_generator(
            model,
            batch,
            frozen_backbone=frozen_backbone,
            latent_stats=latent_stats,
            device=device,
            variant=variant,
            num_samples=num_samples,
            sampling_steps=sampling_steps,
            sampler=sampler,
            eta=eta,
            bridge_stochastic=bridge_stochastic,
            seed=seed + batch_index * 1009,
            x0_clip=x0_clip,
        )
        sample = samples[0]
        ensemble = samples.mean(dim=0)
        best = _select_best(samples, target_norm)
        sample_rain = _decode_latents(frozen_backbone, sample, z_hr, latent_stats)
        ensemble_rain = _decode_latents(frozen_backbone, ensemble, z_hr, latent_stats)
        best_rain = _decode_latents(frozen_backbone, best, z_hr, latent_stats)
        true_mu_rain = _decode_latents(frozen_backbone, target_norm, z_hr, latent_stats)

        sample_latents.append(sample.detach().cpu().numpy())
        mean_latents.append(ensemble.detach().cpu().numpy())
        best_latents.append(best.detach().cpu().numpy())
        true_latents.append(target_norm.detach().cpu().numpy())
        sample_rains.append(sample_rain.detach().cpu().numpy())
        mean_rains.append(ensemble_rain.detach().cpu().numpy())
        best_rains.append(best_rain.detach().cpu().numpy())
        true_mu_rains.append(true_mu_rain.detach().cpu().numpy())
        true_rains.append(y_hr.detach().cpu().numpy())
        lr_rains.append(batch["lr_rain"].numpy())
        years.append(batch["year"].numpy())
        timesteps.append(batch["timestep"].numpy())

    arrays = {
        "sample_latent_norm": np.concatenate(sample_latents, axis=0),
        "ensemble_latent_norm": np.concatenate(mean_latents, axis=0),
        "best_latent_norm": np.concatenate(best_latents, axis=0),
        "true_latent_norm": np.concatenate(true_latents, axis=0),
        "sample_rain": np.concatenate(sample_rains, axis=0),
        "ensemble_rain": np.concatenate(mean_rains, axis=0),
        "best_rain": np.concatenate(best_rains, axis=0),
        "true_mu_rain": np.concatenate(true_mu_rains, axis=0),
        "true_rain": np.concatenate(true_rains, axis=0),
        "lr_rain": np.concatenate(lr_rains, axis=0),
        "year": np.concatenate(years).astype(np.int64, copy=False),
        "timestep": np.concatenate(timesteps).astype(np.int64, copy=False),
    }
    return summarize_a5_generative_arrays(
        arrays,
        wet_threshold=wet_threshold,
        event_threshold=event_threshold,
    )


def flatten_a5_latent_generative_metrics(
    split: str,
    metrics: dict[str, Any],
) -> dict[str, float]:
    row: dict[str, float] = {}
    for name in ("sample", "ensemble", "bestofn"):
        for key, value in metrics[f"{name}_latent"].items():
            row[f"{split}_{name}_latent_{key}"] = float(value)
        for key, value in metrics[f"{name}_rain"].items():
            row[f"{split}_{name}_rain_{key}"] = float(value)
        for key, value in metrics[f"{name}_morphology"].items():
            row[f"{split}_{name}_morphology_{key}"] = float(value)
        for key, value in metrics[f"event_{name}_latent"].items():
            row[f"{split}_event_{name}_latent_{key}"] = float(value)
        for key, value in metrics[f"event_{name}_rain"].items():
            row[f"{split}_event_{name}_rain_{key}"] = float(value)
        for key, value in metrics[f"event_{name}_morphology"].items():
            row[f"{split}_event_{name}_morphology_{key}"] = float(value)
        row.update(
            {
                f"{split}_{k}": v
                for k, v in flatten_eval_metrics(
                    {
                        "full_latent": metrics[f"{name}_latent"],
                        "jja_latent": metrics[f"{name}_latent"],
                        "full_rain": metrics[f"{name}_rain"],
                        "jja_rain": metrics[f"{name}_rain"],
                        "full_rain_vs_true_mu_decode": metrics[f"{name}_rain"],
                        "jja_rain_vs_true_mu_decode": metrics[f"{name}_rain"],
                        "observables_full": metrics[f"{name}_observables"],
                        "observables_jja": metrics[f"{name}_observables"],
                    },
                    persistence_metrics=None,
                ).items()
                if "_obs_" in k
            }
        )
    row[f"{split}_true_mu_rain_rmse"] = float(metrics["true_mu_rain"]["rmse"])
    for key, value in metrics["true_mu_morphology"].items():
        row[f"{split}_true_mu_morphology_{key}"] = float(value)
    return row


def save_a5_generative_preview(
    metrics: dict[str, Any],
    *,
    path: str | Path,
    title: str,
    max_rows: int = 4,
) -> None:
    arrays = metrics["arrays"]
    count = min(int(max_rows), arrays["true_rain"].shape[0])
    fig, axes = plt.subplots(count, 8, figsize=(22, 3.1 * count), constrained_layout=True)
    if count == 1:
        axes = axes[None, :]
    columns = [
        ("LR rain", "lr_rain"),
        ("True HR rain", "true_rain"),
        ("Decoded true latent", "true_mu_rain"),
        ("Generated sample", "sample_rain"),
        ("Ensemble mean", "ensemble_rain"),
        ("Best-of-N", "best_rain"),
        ("True latent", "true_latent_norm"),
        ("Generated latent", "sample_latent_norm"),
    ]
    for row in range(count):
        for col, (label, key) in enumerate(columns):
            ax = axes[row, col]
            field = arrays[key][row, 0]
            cmap = "viridis" if "latent" in key else "Blues"
            im = ax.imshow(field, origin="lower", cmap=cmap)
            year = int(arrays["year"][row])
            timestep = int(arrays["timestep"][row])
            ax.set_title(f"{label}\nyear={year}, t={timestep}", fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle(title)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
