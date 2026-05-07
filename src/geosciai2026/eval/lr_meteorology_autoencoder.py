from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader


def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


def _move_batch_to_device(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def _corrcoef(prediction: np.ndarray, target: np.ndarray) -> float:
    pred_flat = prediction.reshape(-1)
    target_flat = target.reshape(-1)
    if float(pred_flat.std()) < 1.0e-12 or float(target_flat.std()) < 1.0e-12:
        return float("nan")
    return float(np.corrcoef(pred_flat, target_flat)[0, 1])


def summarize_lr_meteorology_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    dynamic_vars: tuple[str, ...],
) -> dict[str, object]:
    diff = prediction - target
    metrics: dict[str, object] = {
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "mae": float(np.mean(np.abs(diff))),
        "corr": _corrcoef(prediction, target),
    }
    per_variable: dict[str, dict[str, float]] = {}
    for index, name in enumerate(dynamic_vars):
        pred_var = prediction[:, index]
        target_var = target[:, index]
        var_diff = pred_var - target_var
        per_variable[name] = {
            "rmse": float(np.sqrt(np.mean(var_diff**2))),
            "mae": float(np.mean(np.abs(var_diff))),
            "corr": _corrcoef(pred_var, target_var),
        }
    metrics["per_variable"] = per_variable
    return metrics


@torch.no_grad()
def evaluate_lr_meteorology_autoencoder(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    amp_enabled: bool = False,
    jja_slice: slice,
    dynamic_vars: tuple[str, ...],
    save_arrays: bool = True,
) -> dict[str, object]:
    model.eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    mus: list[np.ndarray] = []
    logvars: list[np.ndarray] = []
    years: list[np.ndarray] = []
    timesteps: list[np.ndarray] = []

    for batch in loader:
        batch = _move_batch_to_device(batch, device)
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=bool(amp_enabled and device.type == "cuda"),
        ):
            output = model(batch["x_lr_met"], batch["z_lr"], sample_posterior=False)
        predictions.append(_to_numpy(output["reconstruction"]))
        targets.append(_to_numpy(batch["x_lr_met"]))
        mus.append(_to_numpy(output["mu"]))
        logvars.append(_to_numpy(output["logvar"]))
        years.append(_to_numpy(batch["year"]))
        timesteps.append(_to_numpy(batch["timestep"]))

    prediction = np.concatenate(predictions, axis=0)
    target = np.concatenate(targets, axis=0)
    mu = np.concatenate(mus, axis=0)
    logvar = np.concatenate(logvars, axis=0)
    year = np.concatenate(years, axis=0)
    timestep = np.concatenate(timesteps, axis=0)
    jja_mask = (year == 1998) & (timestep >= jja_slice.start) & (timestep < jja_slice.stop)
    if not np.any(jja_mask):
        jja_mask = np.ones_like(year, dtype=bool)

    kl = -0.5 * (1.0 + logvar - mu**2 - np.exp(logvar))
    kl_per_sample = kl.sum(axis=(1, 2, 3))
    result: dict[str, object] = {
        "full": summarize_lr_meteorology_metrics(
            prediction,
            target,
            dynamic_vars=dynamic_vars,
        ),
        "jja": summarize_lr_meteorology_metrics(
            prediction[jja_mask],
            target[jja_mask],
            dynamic_vars=dynamic_vars,
        ),
        "latent": {
            "kl_mean": float(np.mean(kl_per_sample)),
            "kl_std": float(np.std(kl_per_sample)),
            "posterior_std_mean": float(np.mean(np.exp(0.5 * logvar))),
            "mu_mean": float(np.mean(mu)),
            "mu_std": float(np.std(mu)),
        },
    }
    if save_arrays:
        result["arrays"] = {
            "prediction": prediction,
            "target": target,
            "mu": mu,
            "logvar": logvar,
            "year": year,
            "timestep": timestep,
        }
    else:
        result["arrays"] = {}
    return result
