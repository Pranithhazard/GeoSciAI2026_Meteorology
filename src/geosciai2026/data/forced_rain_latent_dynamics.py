from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import LR_DYNAMIC_VARS
from .io import LoadedGeoSciData, load_geosciai_data
from .lr_meteorology_autoencoder import DEFAULT_LR_MET_DYNAMIC_VARS, validate_lr_met_dynamic_vars
from .normalization import (
    NormalizationStats,
    compute_normalization_stats,
    normalize_lr_dynamic,
    normalize_lr_topography,
)
from .rain_latent_dynamics import (
    RainLatentCache,
    cache_path_for_split,
    load_rain_latent_cache,
    valid_window_target_indices,
)


@dataclass(slots=True)
class ForcedRainLatentInputs:
    met: np.ndarray
    z_lr: np.ndarray
    dynamic_vars: tuple[str, ...]


def _resolve_repo_relative_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _dynamic_vars_from_config(config: dict[str, Any]) -> tuple[str, ...]:
    data_cfg = config.get("data", {})
    dynamic_vars = data_cfg.get("dynamic_vars", DEFAULT_LR_MET_DYNAMIC_VARS)
    if bool(data_cfg.get("include_lr_rain", False)) and "rain" not in dynamic_vars:
        dynamic_vars = ("rain", *tuple(dynamic_vars))
    return validate_lr_met_dynamic_vars(dynamic_vars)


def build_forced_inputs_for_cache(
    cache: RainLatentCache,
    loaded: LoadedGeoSciData,
    stats: NormalizationStats,
    *,
    dynamic_vars: tuple[str, ...],
) -> ForcedRainLatentInputs:
    dynamic_vars = validate_lr_met_dynamic_vars(dynamic_vars)
    met = np.empty((cache.mu.shape[0], len(dynamic_vars), 10, 10), dtype=np.float32)
    for index, (year, timestep) in enumerate(zip(cache.year, cache.timestep, strict=True)):
        for channel, var in enumerate(dynamic_vars):
            if var not in LR_DYNAMIC_VARS:
                raise ValueError(f"Unknown LR dynamic variable: {var}")
            array = loaded.lr_dynamic_by_year[int(year)][var][int(timestep)]
            met[index, channel] = normalize_lr_dynamic(var, array, stats)

    topo = normalize_lr_topography(loaded.lr_topography, stats).astype(np.float32, copy=False)
    z_lr = np.repeat(topo[None, None, :, :], cache.mu.shape[0], axis=0)
    return ForcedRainLatentInputs(met=met, z_lr=z_lr, dynamic_vars=dynamic_vars)


def compute_rain_mass_threshold(cache: RainLatentCache, *, quantile: float = 0.75) -> float:
    rain_mass = cache.y_hr.reshape(cache.y_hr.shape[0], -1).sum(axis=1)
    return float(np.quantile(rain_mass, float(quantile)))


def event_weights_for_cache(
    cache: RainLatentCache,
    *,
    threshold: float,
    alpha: float,
) -> np.ndarray:
    rain_mass = cache.y_hr.reshape(cache.y_hr.shape[0], -1).sum(axis=1)
    return (1.0 + float(alpha) * (rain_mass >= float(threshold)).astype(np.float32)).astype(
        np.float32,
        copy=False,
    )


class ForcedRainLatentWindowDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        cache: RainLatentCache,
        inputs: ForcedRainLatentInputs,
        *,
        history_length: int,
        include_topography: bool = True,
        include_rain_history: bool = True,
        event_weight_threshold: float | None = None,
        event_weight_alpha: float = 0.0,
        sr_mixup: dict[str, Any] | None = None,
    ) -> None:
        self.cache = cache
        self.inputs = inputs
        self.history_length = int(history_length)
        self.include_topography = bool(include_topography)
        self.include_rain_history = bool(include_rain_history)
        self.target_indices = valid_window_target_indices(cache, self.history_length)
        self.event_weight_threshold = event_weight_threshold
        self.event_weight_alpha = float(event_weight_alpha)
        if event_weight_threshold is None:
            self.event_weights = np.ones(cache.mu.shape[0], dtype=np.float32)
        else:
            self.event_weights = event_weights_for_cache(
                cache,
                threshold=float(event_weight_threshold),
                alpha=self.event_weight_alpha,
            )
        self.sr_mixup = sr_mixup or {}
        self._rng = np.random.default_rng(int(self.sr_mixup.get("seed", 42)))

    def __len__(self) -> int:
        return int(self.target_indices.shape[0])

    def _sample_mixup_partner(
        self,
        met_history: np.ndarray,
        self_index: int,
    ) -> tuple[np.ndarray, float]:
        candidates = int(self.sr_mixup.get("n_candidates", 20))
        beta_alpha = float(self.sr_mixup.get("beta_alpha", 8.0))
        beta_beta = float(self.sr_mixup.get("beta_beta", 2.0))
        lambda_min = float(self.sr_mixup.get("lambda_min", 0.7))
        candidate_positions = self._rng.integers(0, len(self), size=max(candidates, 1))
        best_pos = int(candidate_positions[0])
        best_dist = float("inf")
        for pos in candidate_positions:
            pos_int = int(pos)
            if pos_int == self_index and len(self) > 1:
                continue
            target_index = int(self.target_indices[pos_int])
            start = target_index - self.history_length
            candidate = self.inputs.met[start:target_index]
            dist = float(np.mean((met_history - candidate) ** 2))
            if dist < best_dist:
                best_dist = dist
                best_pos = pos_int
        partner_target = int(self.target_indices[best_pos])
        partner_start = partner_target - self.history_length
        partner_met = self.inputs.met[partner_start:partner_target]
        lam = float(self._rng.beta(beta_alpha, beta_beta))
        lam = max(lam, lambda_min)
        return partner_met, lam

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        target_index = int(self.target_indices[index])
        start = target_index - self.history_length
        met_history = self.inputs.met[start:target_index].copy()

        if bool(self.sr_mixup.get("enabled", False)):
            p_mix = float(self.sr_mixup.get("p_mix", 0.5))
            if float(self._rng.random()) < p_mix:
                partner_met, lam = self._sample_mixup_partner(met_history, index)
                met_history = lam * met_history + (1.0 - lam) * partner_met

        if self.include_topography:
            topo_history = np.repeat(
                self.inputs.z_lr[target_index][None, ...],
                self.history_length,
                axis=0,
            )
            met_history = np.concatenate([met_history, topo_history], axis=1)

        item = {
            "met_history": torch.from_numpy(met_history.astype(np.float32, copy=False)),
            "target": torch.from_numpy(self.cache.mu[target_index]),
            "target_logvar": torch.from_numpy(self.cache.logvar[target_index]),
            "z_hr": torch.from_numpy(self.cache.z_hr[target_index]),
            "z_lr": torch.from_numpy(self.inputs.z_lr[target_index]),
            "y_hr": torch.from_numpy(self.cache.y_hr[target_index]),
            "year": torch.tensor(int(self.cache.year[target_index]), dtype=torch.long),
            "timestep": torch.tensor(int(self.cache.timestep[target_index]), dtype=torch.long),
            "target_index": torch.tensor(target_index, dtype=torch.long),
            "event_weight": torch.tensor(
                float(self.event_weights[target_index]),
                dtype=torch.float32,
            ),
        }
        # Always provide rain history to the batch. Met-only models ignore it internally,
        # but evaluation and persistence-skill baselines still need the last rain latent.
        item["rain_history"] = torch.from_numpy(self.cache.mu[start:target_index])
        return item


def load_forced_rain_latent_datasets(
    config: dict[str, Any],
    *,
    root: Path,
) -> tuple[dict[str, RainLatentCache], dict[str, ForcedRainLatentWindowDataset], dict[str, Any]]:
    paths_cfg = config["paths"]
    split_cfg = config["split"]
    model_cfg = config["model"]
    data_cfg = config.get("data", {})
    train_years = tuple(int(v) for v in split_cfg.get("train_years", [1994, 1995, 1996, 1997]))
    dynamic_vars = _dynamic_vars_from_config(config)
    history_length = int(model_cfg.get("history_length", 8))
    include_topography = bool(data_cfg.get("include_lr_topography", True))
    include_rain_history = bool(model_cfg.get("include_rain_history", True))

    data_root = _resolve_repo_relative_path(root, str(paths_cfg["data_root"]))
    loaded = load_geosciai_data(data_root, include_hidden_eval=False)
    stats = compute_normalization_stats(loaded, train_years=train_years)
    caches = {
        split: load_rain_latent_cache(cache_path_for_split(config, split, root=root))
        for split in ("train", "val", "val_jja")
        if cache_path_for_split(config, split, root=root).exists()
    }
    if "train" not in caches:
        raise FileNotFoundError(
            "Rain latent train cache is required before forced dynamics training"
        )

    event_cfg = config.get("event_weighting", {})
    event_threshold = compute_rain_mass_threshold(
        caches["train"],
        quantile=float(event_cfg.get("threshold_quantile", 0.75)),
    )
    event_alpha = (
        float(event_cfg.get("alpha", 3.0)) if bool(event_cfg.get("enabled", False)) else 0.0
    )

    datasets: dict[str, ForcedRainLatentWindowDataset] = {}
    for split, cache in caches.items():
        inputs = build_forced_inputs_for_cache(cache, loaded, stats, dynamic_vars=dynamic_vars)
        sr_mixup = config.get("sr_mixup", {}) if split == "train" else {}
        datasets[split] = ForcedRainLatentWindowDataset(
            cache,
            inputs,
            history_length=history_length,
            include_topography=include_topography,
            include_rain_history=include_rain_history,
            event_weight_threshold=event_threshold,
            event_weight_alpha=event_alpha,
            sr_mixup=sr_mixup,
        )

    metadata = {
        "dynamic_vars": dynamic_vars,
        "include_lr_topography": include_topography,
        "include_rain_history": include_rain_history,
        "event_weight_threshold": event_threshold,
        "event_weight_alpha": event_alpha,
        "met_channels_per_step": len(dynamic_vars) + int(include_topography),
    }
    return caches, datasets, metadata
