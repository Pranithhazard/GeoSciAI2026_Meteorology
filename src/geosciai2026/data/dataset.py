from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import LR_CHANNEL_ORDER
from .io import LoadedGeoSciData
from .normalization import (
    NormalizationStats,
    normalize_hr_topography,
    normalize_lr_dynamic,
    normalize_lr_topography,
)
from .splits import SampleRef


@dataclass(slots=True)
class SplitTensors:
    x_lr: torch.Tensor
    z_hr: torch.Tensor
    years: torch.Tensor
    timesteps: torch.Tensor
    y_hr: torch.Tensor | None = None
    wet_target: torch.Tensor | None = None
    amount_target_log: torch.Tensor | None = None
    hr_max_rain: torch.Tensor | None = None


class GeoSciTensorDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, split_tensors: SplitTensors) -> None:
        self.x_lr = split_tensors.x_lr
        self.z_hr = split_tensors.z_hr
        self.y_hr = split_tensors.y_hr
        self.wet_target = split_tensors.wet_target
        self.amount_target_log = split_tensors.amount_target_log
        self.years = split_tensors.years
        self.timesteps = split_tensors.timesteps
        self.hr_max_rain = split_tensors.hr_max_rain

    def __len__(self) -> int:
        return int(self.x_lr.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {
            "x_lr": self.x_lr[index],
            "z_hr": self.z_hr[index],
            "year": self.years[index],
            "timestep": self.timesteps[index],
        }
        if self.y_hr is not None:
            item["y_hr"] = self.y_hr[index]
        if self.wet_target is not None:
            item["wet_target"] = self.wet_target[index]
        if self.amount_target_log is not None:
            item["amount_target_log"] = self.amount_target_log[index]
        if self.hr_max_rain is not None:
            item["hr_max_rain"] = self.hr_max_rain[index]
        return item


def _stack_lr_channels_for_timestep(
    loaded: LoadedGeoSciData,
    stats: NormalizationStats,
    *,
    timestep: int,
    year: int | None,
    lr_channel_order: tuple[str, ...],
    hidden_eval: bool,
) -> np.ndarray:
    channels: list[np.ndarray] = []
    for var in lr_channel_order:
        if var == "zs":
            array = normalize_lr_topography(loaded.lr_topography, stats)
        elif hidden_eval:
            array = normalize_lr_dynamic(var, loaded.hidden_lr_dynamic[var][timestep], stats)
        else:
            assert year is not None
            array = normalize_lr_dynamic(var, loaded.lr_dynamic_by_year[year][var][timestep], stats)
        channels.append(array)
    return np.stack(channels, axis=0).astype(np.float32, copy=False)


def build_split_tensors(
    loaded: LoadedGeoSciData,
    stats: NormalizationStats,
    refs: list[SampleRef],
    *,
    include_targets: bool,
    hidden_eval: bool = False,
    wet_threshold: float = 0.1,
    lr_channel_order: tuple[str, ...] = LR_CHANNEL_ORDER,
    temporal_window: int = 1,
) -> SplitTensors:
    sample_count = len(refs)
    channel_count = len(lr_channel_order)
    if temporal_window > 1:
        x_lr = np.empty((sample_count, temporal_window, channel_count, 10, 10), dtype=np.float32)
    else:
        x_lr = np.empty((sample_count, channel_count, 10, 10), dtype=np.float32)

    z_hr_single = normalize_hr_topography(loaded.hr_topography, stats)[None, :, :]
    z_hr = np.repeat(z_hr_single[None, ...], sample_count, axis=0)
    years = np.empty(sample_count, dtype=np.int64)
    timesteps = np.empty(sample_count, dtype=np.int64)

    y_hr: np.ndarray | None = None
    wet_target: np.ndarray | None = None
    amount_target_log: np.ndarray | None = None
    hr_max_rain: np.ndarray | None = None
    if include_targets:
        y_hr = np.empty((sample_count, 1, 50, 50), dtype=np.float32)
        wet_target = np.empty((sample_count, 1, 50, 50), dtype=np.float32)
        amount_target_log = np.empty((sample_count, 1, 50, 50), dtype=np.float32)
        hr_max_rain = np.empty(sample_count, dtype=np.float32)

    for index, ref in enumerate(refs):
        years[index] = ref.year
        timesteps[index] = ref.timestep
        if temporal_window > 1:
            start_timestep = ref.timestep - temporal_window + 1
            sequence = [
                _stack_lr_channels_for_timestep(
                    loaded,
                    stats,
                    timestep=timestep,
                    year=None if hidden_eval else ref.year,
                    lr_channel_order=lr_channel_order,
                    hidden_eval=hidden_eval,
                )
                for timestep in range(start_timestep, ref.timestep + 1)
            ]
            x_lr[index] = np.stack(sequence, axis=0)
        else:
            x_lr[index] = _stack_lr_channels_for_timestep(
                loaded,
                stats,
                timestep=ref.timestep,
                year=None if hidden_eval else ref.year,
                lr_channel_order=lr_channel_order,
                hidden_eval=hidden_eval,
            )

        if include_targets and y_hr is not None and wet_target is not None:
            rain = loaded.hr_by_year[ref.year]["rain"][ref.timestep].astype(np.float32, copy=False)
            y_hr[index, 0] = rain
            wet_target[index, 0] = (rain >= wet_threshold).astype(np.float32, copy=False)
            amount_target_log[index, 0] = np.log1p(rain)
            hr_max_rain[index] = float(rain.max())

    return SplitTensors(
        x_lr=torch.from_numpy(x_lr),
        z_hr=torch.from_numpy(z_hr),
        years=torch.from_numpy(years),
        timesteps=torch.from_numpy(timesteps),
        y_hr=torch.from_numpy(y_hr) if y_hr is not None else None,
        wet_target=torch.from_numpy(wet_target) if wet_target is not None else None,
        amount_target_log=torch.from_numpy(amount_target_log)
        if amount_target_log is not None
        else None,
        hr_max_rain=torch.from_numpy(hr_max_rain) if hr_max_rain is not None else None,
    )
