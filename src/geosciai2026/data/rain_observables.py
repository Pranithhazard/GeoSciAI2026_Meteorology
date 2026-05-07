from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch

RAIN_OBSERVABLE_NAMES: tuple[str, ...] = (
    "log_total_rain",
    "wet_fraction",
    "log_max_rain",
    "centroid_x",
    "centroid_y",
    "spread_x",
    "spread_y",
)


@dataclass(slots=True)
class RainObservableStats:
    names: tuple[str, ...]
    mean: list[float]
    std: list[float]
    wet_threshold: float
    dry_mass_threshold: float

    def to_dict(self) -> dict[str, object]:
        return {
            "names": list(self.names),
            "mean": list(self.mean),
            "std": list(self.std),
            "wet_threshold": self.wet_threshold,
            "dry_mass_threshold": self.dry_mass_threshold,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> RainObservableStats:
        return cls(
            names=tuple(str(v) for v in payload["names"]),
            mean=[float(v) for v in payload["mean"]],
            std=[float(v) for v in payload["std"]],
            wet_threshold=float(payload.get("wet_threshold", 0.1)),
            dry_mass_threshold=float(payload.get("dry_mass_threshold", 1.0e-6)),
        )

    @property
    def dim(self) -> int:
        return len(self.names)

    def tensors(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean = torch.tensor(self.mean, device=device, dtype=dtype)
        std = torch.tensor(self.std, device=device, dtype=dtype)
        return mean, torch.clamp(std, min=1.0e-6)


def _coordinate_grids(
    *,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    y = torch.linspace(0.0, 1.0, height, device=device, dtype=dtype).view(1, height, 1)
    x = torch.linspace(0.0, 1.0, width, device=device, dtype=dtype).view(1, 1, width)
    return x.expand(1, height, width), y.expand(1, height, width)


def compute_rain_observables(
    rain: torch.Tensor,
    *,
    wet_threshold: float = 0.1,
    dry_mass_threshold: float = 1.0e-6,
) -> torch.Tensor:
    """Compute robust physical summary observables from raw HR rain.

    Input rain must have shape ``(B, 1, H, W)`` and raw nonnegative units.
    Outputs follow ``RAIN_OBSERVABLE_NAMES``.
    """

    if rain.ndim != 4 or rain.shape[1] != 1:
        raise ValueError(f"Expected rain shape (B, 1, H, W), got {tuple(rain.shape)}")

    rain = torch.clamp(rain, min=0.0)
    batch, _, height, width = rain.shape
    flat = rain[:, 0]
    total = flat.sum(dim=(1, 2))
    wet_fraction = (flat >= float(wet_threshold)).to(flat.dtype).mean(dim=(1, 2))
    max_rain = flat.amax(dim=(1, 2))

    x_grid, y_grid = _coordinate_grids(
        height=height,
        width=width,
        device=rain.device,
        dtype=rain.dtype,
    )
    denom = torch.clamp(total, min=float(dry_mass_threshold)).view(batch, 1, 1)
    weights = flat / denom
    centroid_x = (weights * x_grid).sum(dim=(1, 2))
    centroid_y = (weights * y_grid).sum(dim=(1, 2))
    spread_x_var = (weights * (x_grid - centroid_x.view(batch, 1, 1)).pow(2)).sum(dim=(1, 2))
    spread_y_var = (weights * (y_grid - centroid_y.view(batch, 1, 1)).pow(2)).sum(dim=(1, 2))
    spread_x = torch.sqrt(torch.clamp(spread_x_var, min=0.0))
    spread_y = torch.sqrt(torch.clamp(spread_y_var, min=0.0))

    dry_mask = total < float(dry_mass_threshold)
    if bool(dry_mask.any()):
        centroid_x = torch.where(dry_mask, torch.full_like(centroid_x, 0.5), centroid_x)
        centroid_y = torch.where(dry_mask, torch.full_like(centroid_y, 0.5), centroid_y)
        spread_x = torch.where(dry_mask, torch.zeros_like(spread_x), spread_x)
        spread_y = torch.where(dry_mask, torch.zeros_like(spread_y), spread_y)

    return torch.stack(
        [
            torch.log1p(total),
            wet_fraction,
            torch.log1p(max_rain),
            centroid_x,
            centroid_y,
            spread_x,
            spread_y,
        ],
        dim=1,
    )


def compute_rain_observable_stats(
    rain: torch.Tensor,
    *,
    wet_threshold: float = 0.1,
    dry_mass_threshold: float = 1.0e-6,
) -> RainObservableStats:
    observables = compute_rain_observables(
        rain,
        wet_threshold=wet_threshold,
        dry_mass_threshold=dry_mass_threshold,
    )
    mean = observables.mean(dim=0)
    std = observables.std(dim=0, unbiased=False).clamp(min=1.0e-6)
    return RainObservableStats(
        names=RAIN_OBSERVABLE_NAMES,
        mean=[float(v) for v in mean.detach().cpu()],
        std=[float(v) for v in std.detach().cpu()],
        wet_threshold=float(wet_threshold),
        dry_mass_threshold=float(dry_mass_threshold),
    )


def normalize_rain_observables(
    observables: torch.Tensor,
    stats: RainObservableStats,
) -> torch.Tensor:
    mean, std = stats.tensors(device=observables.device, dtype=observables.dtype)
    return (observables - mean) / std


def denormalize_rain_observables(
    observables_norm: torch.Tensor,
    stats: RainObservableStats,
) -> torch.Tensor:
    mean, std = stats.tensors(device=observables_norm.device, dtype=observables_norm.dtype)
    return observables_norm * std + mean


def observable_stats_from_any(
    payload: RainObservableStats | dict[str, object],
) -> RainObservableStats:
    if isinstance(payload, RainObservableStats):
        return payload
    return RainObservableStats.from_dict(payload)


def observable_names_from_config(config_names: Iterable[str] | None = None) -> tuple[str, ...]:
    if config_names is None:
        return RAIN_OBSERVABLE_NAMES
    names = tuple(str(name) for name in config_names)
    if names != RAIN_OBSERVABLE_NAMES:
        raise ValueError(
            "Custom observable subsets are not supported in v1. "
            f"Expected {RAIN_OBSERVABLE_NAMES}, got {names}"
        )
    return names
