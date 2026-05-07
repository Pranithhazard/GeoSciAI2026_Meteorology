from __future__ import annotations

from pathlib import Path

LR_DYNAMIC_VARS: tuple[str, ...] = (
    "rain",
    "temp",
    "slp",
    "ua850",
    "va850",
    "ta850",
    "hus850",
)
LR_DYNAMIC_VARS_NO_RAIN: tuple[str, ...] = tuple(var for var in LR_DYNAMIC_VARS if var != "rain")
LR_CHANNEL_ORDER: tuple[str, ...] = LR_DYNAMIC_VARS + ("zs",)
LR_CHANNEL_ORDER_NO_RAIN: tuple[str, ...] = LR_DYNAMIC_VARS_NO_RAIN + ("zs",)
HR_TARGET_VARS: tuple[str, ...] = ("rain",)
HR_AUX_VARS: tuple[str, ...] = ("t",)

ALL_TRAIN_YEARS: tuple[int, ...] = (1994, 1995, 1996, 1997, 1998)
DEFAULT_TRAIN_YEARS: tuple[int, ...] = (1994, 1995, 1996, 1997)
DEFAULT_VAL_YEAR = 1998
HIDDEN_EVAL_YEAR_LABEL = "JJA2003"
JJA_1998_SLICE = slice(604, 972)


def default_data_root() -> Path:
    return Path("data")
