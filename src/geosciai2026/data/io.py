from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .constants import (
    ALL_TRAIN_YEARS,
    HIDDEN_EVAL_YEAR_LABEL,
    HR_AUX_VARS,
    HR_TARGET_VARS,
    LR_DYNAMIC_VARS,
)


def load_npz_array(path: str | Path, key: str | None = None) -> np.ndarray:
    path = Path(path)
    with np.load(path) as data:
        if key is None:
            key = data.files[0]
        array = np.asarray(data[key])
    return array.astype(np.float32, copy=False)


@dataclass(slots=True)
class LoadedGeoSciData:
    data_root: Path
    lr_dynamic_by_year: dict[int, dict[str, np.ndarray]]
    hr_by_year: dict[int, dict[str, np.ndarray]]
    lr_topography: np.ndarray
    hr_topography: np.ndarray
    hidden_lr_dynamic: dict[str, np.ndarray]

    def year_length(self, year: int) -> int:
        return int(self.lr_dynamic_by_year[year]["rain"].shape[0])


def load_geosciai_data(
    data_root: str | Path,
    *,
    years: tuple[int, ...] = ALL_TRAIN_YEARS,
    include_hidden_eval: bool = True,
) -> LoadedGeoSciData:
    data_root = Path(data_root)
    lr_root = data_root / "lr_data"
    hr_root = data_root / "hr_data"

    lr_dynamic_by_year: dict[int, dict[str, np.ndarray]] = {}
    hr_by_year: dict[int, dict[str, np.ndarray]] = {}

    for year in years:
        lr_dynamic_by_year[year] = {
            var: load_npz_array(lr_root / f"{var}_{year}_10x10.npz") for var in LR_DYNAMIC_VARS
        }
        hr_by_year[year] = {
            var: load_npz_array(hr_root / f"{var}_{year}_50x50.npz")
            for var in HR_TARGET_VARS + HR_AUX_VARS
        }

    hidden_lr_dynamic: dict[str, np.ndarray] = {}
    if include_hidden_eval:
        hidden_lr_dynamic = {
            var: load_npz_array(lr_root / f"{var}_{HIDDEN_EVAL_YEAR_LABEL}_10x10.npz")
            for var in LR_DYNAMIC_VARS
        }

    return LoadedGeoSciData(
        data_root=data_root,
        lr_dynamic_by_year=lr_dynamic_by_year,
        hr_by_year=hr_by_year,
        lr_topography=load_npz_array(lr_root / "zs_10x10.npz"),
        hr_topography=load_npz_array(hr_root / "zs_50x50.npz")[0],
        hidden_lr_dynamic=hidden_lr_dynamic,
    )
