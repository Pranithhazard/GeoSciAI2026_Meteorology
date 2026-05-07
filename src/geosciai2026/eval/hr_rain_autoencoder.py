from __future__ import annotations

from typing import Any

import numpy as np
import torch

from geosciai2026.data.constants import JJA_1998_SLICE
from geosciai2026.data.rain_observables import (
    RainObservableStats,
    compute_rain_observables,
    denormalize_rain_observables,
    observable_stats_from_any,
)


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


def _occurrence_scores(pred_wet: np.ndarray, true_wet: np.ndarray) -> dict[str, float]:
    tp = float(np.logical_and(pred_wet, true_wet).sum())
    fp = float(np.logical_and(pred_wet, np.logical_not(true_wet)).sum())
    fn = float(np.logical_and(np.logical_not(pred_wet), true_wet).sum())
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    f1 = 0.0 if precision + recall <= 0.0 else 2.0 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def summarize_reconstruction_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    wet_threshold: float,
) -> dict[str, float]:
    pred = prediction[:, 0]
    truth = target[:, 0]
    rmse = float(np.sqrt(np.mean((pred - truth) ** 2)))
    pred_wet = pred >= wet_threshold
    truth_wet = truth >= wet_threshold
    occ = _occurrence_scores(pred_wet, truth_wet)
    return {
        "rmse": rmse,
        "wet_fraction_bias": float(pred_wet.mean() - truth_wet.mean()),
        "max_rain_bias": float(pred.max(axis=(1, 2)).mean() - truth.max(axis=(1, 2)).mean()),
        "p95_bias": float(np.percentile(pred, 95) - np.percentile(truth, 95)),
        "p99_bias": float(np.percentile(pred, 99) - np.percentile(truth, 99)),
        "occurrence_precision": occ["precision"],
        "occurrence_recall": occ["recall"],
        "occurrence_f1": occ["f1"],
    }


def summarize_observable_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    names: tuple[str, ...],
) -> dict[str, dict[str, float]]:
    metrics: dict[str, dict[str, float]] = {}
    for index, name in enumerate(names):
        pred = prediction[:, index]
        truth = target[:, index]
        diff = pred - truth
        pred_std = float(np.std(pred))
        truth_std = float(np.std(truth))
        if pred_std <= 1.0e-12 or truth_std <= 1.0e-12:
            corr = float("nan")
        else:
            corr = float(np.corrcoef(pred, truth)[0, 1])
        metrics[name] = {
            "mae": float(np.mean(np.abs(diff))),
            "rmse": float(np.sqrt(np.mean(diff**2))),
            "corr": corr,
        }
    return metrics


def evaluate_hr_rain_autoencoder(
    model,
    loader,
    *,
    device: torch.device,
    amp_enabled: bool,
    wet_threshold: float,
    jja_slice: slice = JJA_1998_SLICE,
    observable_stats: RainObservableStats | dict[str, object] | None = None,
) -> dict[str, Any]:
    del amp_enabled
    obs_stats = None if observable_stats is None else observable_stats_from_any(observable_stats)
    model.eval()
    predictions: list[np.ndarray] = []
    occurrence_probs: list[np.ndarray] = []
    amount_raws: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    years: list[np.ndarray] = []
    timesteps: list[np.ndarray] = []
    observable_predictions: list[np.ndarray] = []
    observable_targets: list[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            batch = _move_batch_to_device(batch, device)
            output = model(batch["x_hr_rain"], batch["z_hr"], sample_posterior=False)
            predictions.append(_to_numpy(output["rain_recon"]))
            occurrence_probs.append(_to_numpy(output["occ_prob"]))
            amount_raws.append(_to_numpy(output["amount_raw"]))
            targets.append(_to_numpy(batch["x_hr_rain"]))
            years.append(_to_numpy(batch["year"]))
            timesteps.append(_to_numpy(batch["timestep"]))
            if obs_stats is not None and "observable_pred_norm" in output:
                pred = denormalize_rain_observables(output["observable_pred_norm"], obs_stats)
                target = compute_rain_observables(
                    batch["x_hr_rain"],
                    wet_threshold=obs_stats.wet_threshold,
                    dry_mass_threshold=obs_stats.dry_mass_threshold,
                )
                observable_predictions.append(_to_numpy(pred))
                observable_targets.append(_to_numpy(target))

    prediction = np.concatenate(predictions, axis=0)
    occurrence_prob = np.concatenate(occurrence_probs, axis=0)
    amount_raw = np.concatenate(amount_raws, axis=0)
    target = np.concatenate(targets, axis=0)
    year = np.concatenate(years, axis=0).astype(np.int64, copy=False)
    timestep = np.concatenate(timesteps, axis=0).astype(np.int64, copy=False)
    jja_mask = (
        (year == 1998) & (timestep >= int(jja_slice.start)) & (timestep < int(jja_slice.stop))
    )

    result: dict[str, Any] = {
        "full": summarize_reconstruction_metrics(prediction, target, wet_threshold=wet_threshold),
        "jja": summarize_reconstruction_metrics(
            prediction[jja_mask],
            target[jja_mask],
            wet_threshold=wet_threshold,
        ),
        "arrays": {
            "prediction": prediction,
            "occurrence_prob": occurrence_prob,
            "amount_raw": amount_raw,
            "target": target,
            "year": year,
            "timestep": timestep,
        },
    }
    if observable_predictions:
        observable_prediction = np.concatenate(observable_predictions, axis=0)
        observable_target = np.concatenate(observable_targets, axis=0)
        result["observables_full"] = summarize_observable_metrics(
            observable_prediction,
            observable_target,
            names=obs_stats.names,
        )
        result["observables_jja"] = summarize_observable_metrics(
            observable_prediction[jja_mask],
            observable_target[jja_mask],
            names=obs_stats.names,
        )
        result["arrays"]["observable_prediction"] = observable_prediction
        result["arrays"]["observable_target"] = observable_target
    return result
