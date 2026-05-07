#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from geosciai2026.visualization import (  # noqa: E402
    load_npz_array,
    save_heatmap,
    save_three_panel_comparison,
    upsample_10to50_bilinear,
)

DATA_DIR = ROOT / "data"
LR_DIR = DATA_DIR / "lr_data"
HR_DIR = DATA_DIR / "hr_data"
OUT_DIR = ROOT / "work" / "figures" / "inspection"


def max_rain_timestep(year: int) -> int:
    hr_rain = load_npz_array(HR_DIR / f"rain_{year}_50x50.npz")
    return int(np.argmax(hr_rain.reshape(hr_rain.shape[0], -1).max(axis=1)))


def export_static_fields() -> None:
    lr_zs = load_npz_array(LR_DIR / "zs_10x10.npz")
    hr_zs = load_npz_array(HR_DIR / "zs_50x50.npz")
    save_heatmap(
        lr_zs,
        OUT_DIR / "lr_topography_10x10.png",
        title="LR topography (10x10)",
        cmap="terrain",
        colorbar_label="Elevation [m]",
        grid_every=1,
    )
    save_heatmap(
        hr_zs,
        OUT_DIR / "hr_topography_50x50.png",
        title="HR topography (50x50)",
        cmap="terrain",
        colorbar_label="Elevation [m]",
        grid_every=5,
    )
    save_three_panel_comparison(
        lr_zs,
        upsample_10to50_bilinear(lr_zs),
        hr_zs[0],
        OUT_DIR / "topography_lr_vs_hr.png",
        left_title="LR zs",
        middle_title="LR zs bilinear -> 50x50",
        right_title="HR zs",
        super_title="Topography comparison",
        cmap="terrain",
        colorbar_label="Elevation [m]",
    )


def export_year_pair(year: int, timestep: int, label: str) -> None:
    lr_rain = load_npz_array(LR_DIR / f"rain_{year}_10x10.npz")[timestep]
    hr_rain = load_npz_array(HR_DIR / f"rain_{year}_50x50.npz")[timestep]
    lr_temp = load_npz_array(LR_DIR / f"temp_{year}_10x10.npz")[timestep]
    hr_temp = load_npz_array(HR_DIR / f"t_{year}_50x50.npz")[timestep]

    save_three_panel_comparison(
        lr_rain,
        upsample_10to50_bilinear(lr_rain),
        hr_rain,
        OUT_DIR / f"rain_{year}_{label}.png",
        left_title="LR rain (10x10)",
        middle_title="LR rain bilinear -> 50x50",
        right_title="HR rain (50x50)",
        super_title=f"Rain comparison: {year} timestep {timestep} ({label})",
        cmap="Blues",
        colorbar_label="Rain [mm/hr]",
    )

    save_three_panel_comparison(
        lr_temp,
        upsample_10to50_bilinear(lr_temp),
        hr_temp,
        OUT_DIR / f"temp_{year}_{label}.png",
        left_title="LR temp (10x10)",
        middle_title="LR temp bilinear -> 50x50",
        right_title="HR t (50x50)",
        super_title=f"Temperature comparison: {year} timestep {timestep} ({label})",
        cmap="coolwarm",
        colorbar_label="Temperature [K]",
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    export_static_fields()
    export_year_pair(1994, 0, "t0000")
    export_year_pair(1998, 0, "t0000")
    export_year_pair(1998, max_rain_timestep(1998), "max_rain")
    print(f"Saved inspection figures to: {OUT_DIR}")


if __name__ == "__main__":
    main()
