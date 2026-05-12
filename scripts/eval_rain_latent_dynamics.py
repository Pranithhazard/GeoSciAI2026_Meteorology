#!/usr/bin/env python3
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cache_rain_latents import build_frozen_backbone
from train_rain_latent_dynamics import _save_predictions, _save_rollouts

from geosciai2026.config import load_config, resolve_device, set_seed
from geosciai2026.data.rain_latent_dynamics import load_rain_latent_window_datasets
from geosciai2026.eval.rain_latent_dynamics import (
    evaluate_rain_latent_dynamics,
    flatten_eval_metrics,
    rollout_rain_latent_dynamics,
)
from geosciai2026.experiment import resolve_run_dirs
from geosciai2026.models.rain_latent_dynamics import (
    PersistenceRainLatentDynamics,
    build_rain_latent_dynamics_model,
)
from geosciai2026.training.checkpointing import load_checkpoint, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate rain latent dynamics.")
    parser.add_argument("--config", type=str, default="configs/rain_latent_dyn_convgru_a5.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--save-arrays", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    set_seed(int(config.get("seed", 42)))
    device = resolve_device(config.get("device", "cuda:0"))
    run_dirs = resolve_run_dirs(config, root=ROOT)
    _, datasets = load_rain_latent_window_datasets(config, root=ROOT)
    val_dataset = datasets["val"]
    loader = DataLoader(
        val_dataset,
        batch_size=int(config.get("validation", {}).get("batch_size", 128)),
        shuffle=False,
        num_workers=int(config["dataloader"].get("num_workers", 0)),
        pin_memory=bool(config["dataloader"].get("pin_memory", True)),
    )

    model = build_rain_latent_dynamics_model(config).to(device)
    if not isinstance(model, PersistenceRainLatentDynamics):
        if args.checkpoint is None:
            raise SystemExit("--checkpoint is required for trainable dynamics models")
        load_checkpoint(args.checkpoint, generator=model, map_location=device)
    frozen_backbone = build_frozen_backbone(config, device=device)
    persistence = PersistenceRainLatentDynamics().to(device)
    persistence_metrics = None
    if not isinstance(model, PersistenceRainLatentDynamics):
        persistence_metrics = evaluate_rain_latent_dynamics(
            persistence,
            loader,
            frozen_backbone=frozen_backbone,
            device=device,
            wet_threshold=float(config.get("data", {}).get("wet_threshold", 0.1)),
            jja_slice=slice(config["split"]["jja_start"], config["split"]["jja_stop"]),
        )

    metrics = evaluate_rain_latent_dynamics(
        model,
        loader,
        frozen_backbone=frozen_backbone,
        device=device,
        wet_threshold=float(config.get("data", {}).get("wet_threshold", 0.1)),
        jja_slice=slice(config["split"]["jja_start"], config["split"]["jja_stop"]),
    )
    flat = flatten_eval_metrics(metrics, persistence_metrics=persistence_metrics)
    rollouts = rollout_rain_latent_dynamics(
        model,
        val_dataset,
        frozen_backbone=frozen_backbone,
        device=device,
        horizons=tuple(int(v) for v in config.get("rollout", {}).get("horizons", [1, 2, 4, 8])),
        max_windows=int(config.get("rollout", {}).get("max_windows", 512)),
        wet_threshold=float(config.get("data", {}).get("wet_threshold", 0.1)),
    )
    output = {
        "checkpoint": args.checkpoint,
        "variant": config["model"].get("variant"),
        "metrics": flat,
        "rollout_metrics": {
            horizon: {"latent": item["latent"], "rain": item["rain"]}
            for horizon, item in rollouts.items()
        },
    }
    save_json(run_dirs["run"] / "eval_summary.json", output)
    if args.save_arrays:
        _save_predictions(metrics, run_dirs["run"] / "eval_predictions.npz")
        _save_rollouts(rollouts, run_dirs["run"] / "eval_rollouts.npz")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
