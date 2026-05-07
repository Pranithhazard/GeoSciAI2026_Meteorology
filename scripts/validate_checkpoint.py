#!/usr/bin/env python3
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from geosciai2026.config import load_config, resolve_device
from geosciai2026.experiment import build_model_pair, make_eval_loader, prepare_datasets
from geosciai2026.training import evaluate_generator, load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a saved GeoSciAI2026 checkpoint.")
    parser.add_argument("--config", type=str, default="configs/wgangp_v1.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = resolve_device(config.get("device", "cuda:1"))

    _, _, _, datasets = prepare_datasets(config, root=ROOT, include_hidden_eval=False)
    val_loader = make_eval_loader(config, datasets["val"])
    generator, critic = build_model_pair(config)
    generator = generator.to(device)
    if critic is not None:
        critic = critic.to(device)
    checkpoint = load_checkpoint(
        args.checkpoint,
        generator=generator,
        critic=critic,
        map_location=device,
    )
    metrics = evaluate_generator(
        generator,
        val_loader,
        device=device,
        amp_enabled=bool(config.get("amp", False)),
        ensemble_size=int(
            config.get("validation", {}).get(
                "ensemble_size", config["training"].get("val_ensemble_size", 1)
            )
        ),
        jja_slice=slice(config["split"]["jja_start"], config["split"]["jja_stop"]),
    )
    payload = {
        "checkpoint": args.checkpoint,
        "epoch": checkpoint.get("epoch"),
        "saved_metrics": checkpoint.get("metrics", {}),
        "evaluated_metrics": metrics,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
