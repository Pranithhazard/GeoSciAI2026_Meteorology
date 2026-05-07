from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import LR_CHANNEL_ORDER, LR_DYNAMIC_VARS
from .io import LoadedGeoSciData


@dataclass(slots=True)
class ScalarStats:
    mean: float
    std: float

    def to_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "std": self.std}


@dataclass(slots=True)
class RangeStats:
    min: float
    max: float

    def to_dict(self) -> dict[str, float]:
        return {"min": self.min, "max": self.max}


@dataclass(slots=True)
class NormalizationStats:
    lr_stats: dict[str, ScalarStats]
    lr_zs_range: RangeStats
    hr_zs_range: RangeStats

    def to_dict(self) -> dict[str, object]:
        return {
            "lr_channel_order": list(LR_CHANNEL_ORDER),
            "lr_stats": {name: stat.to_dict() for name, stat in self.lr_stats.items()},
            "lr_zs_range": self.lr_zs_range.to_dict(),
            "hr_zs_range": self.hr_zs_range.to_dict(),
        }


def _safe_std(value: float) -> float:
    return float(value if value > 1e-6 else 1.0)


def _range_stats(array: np.ndarray) -> RangeStats:
    return RangeStats(min=float(array.min()), max=float(array.max()))


def compute_normalization_stats(
    loaded: LoadedGeoSciData,
    *,
    train_years: tuple[int, ...],
) -> NormalizationStats:
    lr_stats: dict[str, ScalarStats] = {}
    for var in LR_DYNAMIC_VARS:
        pieces = [loaded.lr_dynamic_by_year[year][var] for year in train_years]
        merged = np.concatenate(pieces, axis=0).astype(np.float32, copy=False)
        if var == "rain":
            merged = np.log1p(merged)
        lr_stats[var] = ScalarStats(mean=float(merged.mean()), std=_safe_std(float(merged.std())))

    return NormalizationStats(
        lr_stats=lr_stats,
        lr_zs_range=_range_stats(loaded.lr_topography),
        hr_zs_range=_range_stats(loaded.hr_topography),
    )


def _normalize_standardized(
    array: np.ndarray, stats: ScalarStats, *, log1p: bool = False
) -> np.ndarray:
    array = np.log1p(array) if log1p else array
    return ((array - stats.mean) / stats.std).astype(np.float32, copy=False)


def _normalize_minmax(array: np.ndarray, stats: RangeStats) -> np.ndarray:
    denom = max(stats.max - stats.min, 1e-6)
    return ((array - stats.min) / denom).astype(np.float32, copy=False)


def normalize_lr_dynamic(var: str, array: np.ndarray, stats: NormalizationStats) -> np.ndarray:
    return _normalize_standardized(array, stats.lr_stats[var], log1p=(var == "rain"))


def normalize_lr_topography(array: np.ndarray, stats: NormalizationStats) -> np.ndarray:
    return _normalize_minmax(array, stats.lr_zs_range)


def normalize_hr_topography(array: np.ndarray, stats: NormalizationStats) -> np.ndarray:
    return _normalize_minmax(array, stats.hr_zs_range)
