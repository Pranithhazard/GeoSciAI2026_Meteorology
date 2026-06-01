#!/usr/bin/env python3
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from geosciai2026.config import load_config, resolve_device, set_seed
from geosciai2026.data.final_boss import (
    FinalBossLatentCache,
    build_condition_for_refs,
    cache_path_for_final_boss_split,
    compute_latent_stats,
    final_boss_dynamic_vars,
    normalize_lograin_np,
    prepare_final_boss_autoencoder_datasets,
    save_final_boss_latent_cache,
)
from geosciai2026.models.final_boss_autoencoder import build_final_boss_autoencoder
from geosciai2026.training.checkpointing import load_checkpoint, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache final-boss HR and LR-anchor latents.")
    parser.add_argument("--config", type=str, default="configs/fb_ddpm_z8.yaml")
    parser.add_argument("--ae-config", type=str, default=None)
    parser.add_argument("--ae-checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


@torch.no_grad()
def _encode_split(
    model, dataset, *, device: torch.device, batch_size: int
) -> dict[str, np.ndarray]:
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True
    )
    z_hr: list[np.ndarray] = []
    z_topo: list[np.ndarray] = []
    y_hr: list[np.ndarray] = []
    year: list[np.ndarray] = []
    timestep: list[np.ndarray] = []
    rain_mass: list[np.ndarray] = []
    for batch in loader:
        x = batch["x_lograin_norm"].to(device)
        mu, _ = model.encode(x)
        z_hr.append(mu.cpu().numpy().astype(np.float32, copy=False))
        z_topo.append(batch["z_hr"].numpy().astype(np.float32, copy=False))
        y_hr.append(batch["y_hr"].numpy().astype(np.float32, copy=False))
        year.append(batch["year"].numpy().astype(np.int64, copy=False))
        timestep.append(batch["timestep"].numpy().astype(np.int64, copy=False))
        rain_mass.append(batch["rain_mass"].numpy().astype(np.float32, copy=False))
    return {
        "z_hr": np.concatenate(z_hr, axis=0),
        "z_topography_hr": np.concatenate(z_topo, axis=0),
        "y_hr": np.concatenate(y_hr, axis=0),
        "year": np.concatenate(year, axis=0),
        "timestep": np.concatenate(timestep, axis=0),
        "rain_mass": np.concatenate(rain_mass, axis=0),
    }


@torch.no_grad()
def _encode_lr_anchor(model, loaded, refs, rain_stats, *, device: torch.device) -> np.ndarray:
    parts: list[np.ndarray] = []
    for start in range(0, len(refs), 256):
        fields: list[np.ndarray] = []
        for ref in refs[start : start + 256]:
            lr_rain = loaded.lr_dynamic_by_year[ref.year]["rain"][ref.timestep][None, None]
            upsampled = torch.nn.functional.interpolate(
                torch.from_numpy(lr_rain.astype(np.float32, copy=False)),
                size=(50, 50),
                mode="bilinear",
                align_corners=False,
            )[0, 0].numpy()
            fields.append(normalize_lograin_np(upsampled, rain_stats)[None])
        x = torch.from_numpy(np.stack(fields, axis=0)).to(device)
        mu, _ = model.encode(x)
        parts.append(mu.cpu().numpy().astype(np.float32, copy=False))
    return np.concatenate(parts, axis=0)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    set_seed(int(config.get("seed", 42)))
    device = resolve_device(str(config.get("device", "cuda:0")))
    ae_config_path = args.ae_config or config["model"]["autoencoder_config"]
    ae_checkpoint_path = args.ae_checkpoint or config["model"]["autoencoder_checkpoint"]
    ae_config = load_config(ae_config_path)
    _, manifests, norm_stats, rain_stats, ae_datasets = prepare_final_boss_autoencoder_datasets(
        ae_config,
        root=ROOT,
    )
    model = build_final_boss_autoencoder(ae_config).to(device)
    load_checkpoint(ae_checkpoint_path, generator=model, map_location=device)
    model.eval()

    data_cfg = config.get("data", {})
    dynamic_vars = final_boss_dynamic_vars(config)
    loaded = load_config(ae_config_path)  # placeholder to keep config path explicit in summary
    del loaded
    loaded_data = prepare_final_boss_autoencoder_datasets(ae_config, root=ROOT)[0]
    summary: dict[str, object] = {
        "autoencoder_config": ae_config_path,
        "autoencoder_checkpoint": ae_checkpoint_path,
        "dynamic_vars": dynamic_vars,
        "splits": {},
    }
    first_cache: FinalBossLatentCache | None = None
    for split in ("train", "val", "val_jja"):
        encoded = _encode_split(
            model,
            ae_datasets[split],
            device=device,
            batch_size=int(config.get("validation", {}).get("batch_size", 128)),
        )
        refs = manifests[split]
        cache = FinalBossLatentCache(
            z_hr=encoded["z_hr"],
            z_lr_anchor=_encode_lr_anchor(model, loaded_data, refs, rain_stats, device=device),
            condition=build_condition_for_refs(
                loaded_data,
                norm_stats,
                refs,
                dynamic_vars=dynamic_vars,
                include_lr_topography=bool(data_cfg.get("include_lr_topography", True)),
            ),
            z_topography_hr=encoded["z_topography_hr"],
            y_hr=encoded["y_hr"],
            year=encoded["year"],
            timestep=encoded["timestep"],
            rain_mass=encoded["rain_mass"],
        )
        path = cache_path_for_final_boss_split(config, split, root=ROOT)
        save_final_boss_latent_cache(path, cache)
        first_cache = cache if split == "train" else first_cache
        summary["splits"][split] = {
            "path": str(path),
            "count": int(cache.z_hr.shape[0]),
            "latent_shape": list(cache.latent_shape),
        }
    assert first_cache is not None
    cache_dir = cache_path_for_final_boss_split(config, "train", root=ROOT).parent
    save_json(cache_dir / "summary.json", summary)
    save_json(cache_dir / "latent_stats.json", compute_latent_stats(first_cache).to_dict())
    save_json(cache_dir / "rain_transform_stats.json", rain_stats.to_dict())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
