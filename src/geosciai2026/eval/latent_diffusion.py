from __future__ import annotations

from typing import Any

import numpy as np
import torch

from geosciai2026.data.constants import JJA_1998_SLICE

from .hr_rain_autoencoder import summarize_reconstruction_metrics


def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(np.float32, copy=False)


def _move_batch_to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def evaluate_latent_diffusion(
    diffusion_model,
    frozen_backbone,
    loader,
    *,
    device: torch.device,
    amp_enabled: bool,
    wet_threshold: float,
    prior_use_hr_topography: bool,
    guidance_scale: float,
    sampling_steps: int,
    sampling_seed: int | None = None,
    jja_slice: slice = JJA_1998_SLICE,
) -> dict[str, Any]:
    del amp_enabled
    diffusion_model.eval()

    posterior_predictions: list[np.ndarray] = []
    diffusion_predictions: list[np.ndarray] = []
    posterior_occurrence: list[np.ndarray] = []
    diffusion_occurrence: list[np.ndarray] = []
    posterior_amount: list[np.ndarray] = []
    diffusion_amount: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    years: list[np.ndarray] = []
    timesteps: list[np.ndarray] = []
    latent_targets: list[np.ndarray] = []
    latent_predictions: list[np.ndarray] = []
    latent_targets_scaled: list[np.ndarray] = []
    latent_predictions_scaled: list[np.ndarray] = []

    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            batch = _move_batch_to_device(batch, device)
            mu_q, logvar_q = frozen_backbone.encode_posterior(batch["y_hr"])
            del logvar_q
            posterior_decoded = frozen_backbone.decode_latent(mu_q, z_hr=batch["z_hr"])

            sampled = diffusion_model.sample_latent(
                batch["x_lr"],
                batch["z_hr"] if prior_use_hr_topography else None,
                guidance_scale=guidance_scale,
                sampling_steps=sampling_steps,
                seed=None if sampling_seed is None else int(sampling_seed + batch_index),
            )
            latent_target_scaled = diffusion_model.scale_latent(mu_q)
            latent_prediction = sampled["z_sample"]
            latent_prediction_scaled = sampled["z_sample_scaled"]
            diffusion_decoded = frozen_backbone.decode_latent(latent_prediction, z_hr=batch["z_hr"])

            posterior_predictions.append(_to_numpy(posterior_decoded["rain_recon"]))
            diffusion_predictions.append(_to_numpy(diffusion_decoded["rain_recon"]))
            posterior_occurrence.append(_to_numpy(posterior_decoded["occ_prob"]))
            diffusion_occurrence.append(_to_numpy(diffusion_decoded["occ_prob"]))
            posterior_amount.append(_to_numpy(posterior_decoded["amount_raw"]))
            diffusion_amount.append(_to_numpy(diffusion_decoded["amount_raw"]))
            targets.append(_to_numpy(batch["y_hr"]))
            years.append(_to_numpy(batch["year"]))
            timesteps.append(_to_numpy(batch["timestep"]))
            latent_targets.append(_to_numpy(mu_q))
            latent_predictions.append(_to_numpy(latent_prediction))
            latent_targets_scaled.append(_to_numpy(latent_target_scaled))
            latent_predictions_scaled.append(_to_numpy(latent_prediction_scaled))

    posterior_prediction = np.concatenate(posterior_predictions, axis=0)
    diffusion_prediction = np.concatenate(diffusion_predictions, axis=0)
    target = np.concatenate(targets, axis=0)
    year = np.concatenate(years, axis=0).astype(np.int64, copy=False)
    timestep = np.concatenate(timesteps, axis=0).astype(np.int64, copy=False)
    latent_target = np.concatenate(latent_targets, axis=0)
    latent_prediction = np.concatenate(latent_predictions, axis=0)
    latent_target_scaled = np.concatenate(latent_targets_scaled, axis=0)
    latent_prediction_scaled = np.concatenate(latent_predictions_scaled, axis=0)

    jja_mask = (
        (year == 1998) & (timestep >= int(jja_slice.start)) & (timestep < int(jja_slice.stop))
    )

    full = summarize_reconstruction_metrics(
        diffusion_prediction,
        target,
        wet_threshold=wet_threshold,
    )
    jja = summarize_reconstruction_metrics(
        diffusion_prediction[jja_mask],
        target[jja_mask],
        wet_threshold=wet_threshold,
    )
    posterior_full = summarize_reconstruction_metrics(
        posterior_prediction,
        target,
        wet_threshold=wet_threshold,
    )
    posterior_jja = summarize_reconstruction_metrics(
        posterior_prediction[jja_mask],
        target[jja_mask],
        wet_threshold=wet_threshold,
    )

    full["latent_mean_error"] = float(np.sqrt(np.mean((latent_prediction - latent_target) ** 2)))
    jja["latent_mean_error"] = float(
        np.sqrt(np.mean((latent_prediction[jja_mask] - latent_target[jja_mask]) ** 2))
    )
    full["latent_mean_error_scaled"] = float(
        np.sqrt(np.mean((latent_prediction_scaled - latent_target_scaled) ** 2))
    )
    jja["latent_mean_error_scaled"] = float(
        np.sqrt(
            np.mean((latent_prediction_scaled[jja_mask] - latent_target_scaled[jja_mask]) ** 2)
        )
    )
    full["posterior_decode_rmse"] = float(posterior_full["rmse"])
    jja["posterior_decode_rmse"] = float(posterior_jja["rmse"])

    return {
        "full": full,
        "jja": jja,
        "posterior": {
            "full": posterior_full,
            "jja": posterior_jja,
        },
        "arrays": {
            "posterior_prediction": posterior_prediction,
            "diffusion_prediction": diffusion_prediction,
            "posterior_occurrence_prob": np.concatenate(posterior_occurrence, axis=0),
            "diffusion_occurrence_prob": np.concatenate(diffusion_occurrence, axis=0),
            "posterior_amount_raw": np.concatenate(posterior_amount, axis=0),
            "diffusion_amount_raw": np.concatenate(diffusion_amount, axis=0),
            "target": target,
            "year": year,
            "timestep": timestep,
            "latent_target": latent_target,
            "latent_prediction": latent_prediction,
            "latent_target_scaled": latent_target_scaled,
            "latent_prediction_scaled": latent_prediction_scaled,
        },
    }
