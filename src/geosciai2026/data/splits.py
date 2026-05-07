from __future__ import annotations

from dataclasses import asdict, dataclass

from .constants import DEFAULT_TRAIN_YEARS, DEFAULT_VAL_YEAR, JJA_1998_SLICE
from .io import LoadedGeoSciData


@dataclass(frozen=True, slots=True)
class SampleRef:
    year: int
    timestep: int


def _build_year_refs(year: int, length: int, *, temporal_window: int) -> list[SampleRef]:
    start = max(int(temporal_window) - 1, 0)
    return [SampleRef(year=year, timestep=timestep) for timestep in range(start, length)]


def build_split_manifests(
    loaded: LoadedGeoSciData,
    *,
    train_years: tuple[int, ...] = DEFAULT_TRAIN_YEARS,
    val_year: int = DEFAULT_VAL_YEAR,
    jja_slice: slice = JJA_1998_SLICE,
    temporal_window: int = 1,
) -> dict[str, list[SampleRef]]:
    train_refs: list[SampleRef] = []
    for year in train_years:
        train_refs.extend(
            _build_year_refs(year, loaded.year_length(year), temporal_window=temporal_window)
        )

    val_refs = _build_year_refs(
        val_year, loaded.year_length(val_year), temporal_window=temporal_window
    )
    jja_start = max(jja_slice.start, temporal_window - 1)
    jja_refs = [
        SampleRef(year=val_year, timestep=timestep)
        for timestep in range(jja_start, min(jja_slice.stop, loaded.year_length(val_year)))
    ]

    hidden_refs: list[SampleRef] = []
    if loaded.hidden_lr_dynamic:
        hidden_length = int(next(iter(loaded.hidden_lr_dynamic.values())).shape[0])
        hidden_refs = _build_year_refs(2003, hidden_length, temporal_window=temporal_window)

    return {
        "train": train_refs,
        "val": val_refs,
        "val_jja": jja_refs,
        "hidden_eval": hidden_refs,
    }


def manifest_to_dict(refs: list[SampleRef]) -> list[dict[str, int]]:
    return [asdict(ref) for ref in refs]
