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


def evaluate_latent_prior(
    prior_model,
    frozen_backbone,
    loader,
    *,
    device: torch.device,
    amp_enabled: bool,
    wet_threshold: float,
    prior_variant: str,
    prior_use_hr_topography: bool,
    jja_slice: slice = JJA_1998_SLICE,
) -> dict[str, Any]:
    del amp_enabled
    prior_model.eval()
    posterior_predictions: list[np.ndarray] = []
    prior_predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    years: list[np.ndarray] = []
    timesteps: list[np.ndarray] = []
    posterior_occurrence: list[np.ndarray] = []
    prior_occurrence: list[np.ndarray] = []
    posterior_amount: list[np.ndarray] = []
    prior_amount: list[np.ndarray] = []
    latent_targets: list[np.ndarray] = []
    latent_predictions: list[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            batch = _move_batch_to_device(batch, device)
            mu_q, logvar_q = frozen_backbone.encode_posterior(batch["y_hr"])
            posterior_decoded = frozen_backbone.decode_latent(mu_q, z_hr=batch["z_hr"])

            prior_output = prior_model(
                batch["x_lr"],
                batch["z_hr"] if prior_use_hr_topography else None,
                **({"sample_prior": False} if prior_variant == "gaussian" else {}),
            )
            latent_prediction = (
                prior_output["z_hat"] if prior_variant == "deterministic" else prior_output["mu_p"]
            )
            prior_decoded = frozen_backbone.decode_latent(latent_prediction, z_hr=batch["z_hr"])

            posterior_predictions.append(_to_numpy(posterior_decoded["rain_recon"]))
            prior_predictions.append(_to_numpy(prior_decoded["rain_recon"]))
            posterior_occurrence.append(_to_numpy(posterior_decoded["occ_prob"]))
            prior_occurrence.append(_to_numpy(prior_decoded["occ_prob"]))
            posterior_amount.append(_to_numpy(posterior_decoded["amount_raw"]))
            prior_amount.append(_to_numpy(prior_decoded["amount_raw"]))
            targets.append(_to_numpy(batch["y_hr"]))
            years.append(_to_numpy(batch["year"]))
            timesteps.append(_to_numpy(batch["timestep"]))
            latent_targets.append(_to_numpy(mu_q))
            latent_predictions.append(_to_numpy(latent_prediction))

    posterior_prediction = np.concatenate(posterior_predictions, axis=0)
    prior_prediction = np.concatenate(prior_predictions, axis=0)
    target = np.concatenate(targets, axis=0)
    year = np.concatenate(years, axis=0).astype(np.int64, copy=False)
    timestep = np.concatenate(timesteps, axis=0).astype(np.int64, copy=False)
    latent_target = np.concatenate(latent_targets, axis=0)
    latent_prediction = np.concatenate(latent_predictions, axis=0)
    jja_mask = (
        (year == 1998) & (timestep >= int(jja_slice.start)) & (timestep < int(jja_slice.stop))
    )

    full = summarize_reconstruction_metrics(prior_prediction, target, wet_threshold=wet_threshold)
    jja = summarize_reconstruction_metrics(
        prior_prediction[jja_mask],
        target[jja_mask],
        wet_threshold=wet_threshold,
    )
    full["latent_mean_error"] = float(np.sqrt(np.mean((latent_prediction - latent_target) ** 2)))
    jja["latent_mean_error"] = float(
        np.sqrt(np.mean((latent_prediction[jja_mask] - latent_target[jja_mask]) ** 2))
    )

    return {
        "full": full,
        "jja": jja,
        "arrays": {
            "posterior_prediction": posterior_prediction,
            "prior_prediction": prior_prediction,
            "posterior_occurrence_prob": np.concatenate(posterior_occurrence, axis=0),
            "prior_occurrence_prob": np.concatenate(prior_occurrence, axis=0),
            "posterior_amount_raw": np.concatenate(posterior_amount, axis=0),
            "prior_amount_raw": np.concatenate(prior_amount, axis=0),
            "target": target,
            "year": year,
            "timestep": timestep,
            "latent_target": latent_target,
            "latent_prediction": latent_prediction,
        },
    }
