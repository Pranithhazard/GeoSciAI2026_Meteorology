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

from geosciai2026.config import load_config, resolve_device
from geosciai2026.data.final_boss import prepare_final_boss_autoencoder_datasets
from geosciai2026.eval.final_boss import evaluate_final_boss_autoencoder
from geosciai2026.models.final_boss_autoencoder import build_final_boss_autoencoder
from geosciai2026.training.checkpointing import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate final-boss HR-rain autoencoder.")
    parser.add_argument("--config", type=str, default="configs/fb_ae_sat_z8.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    device = resolve_device(str(config.get("device", "cuda:0")))
    _, _, _, rain_stats, datasets = prepare_final_boss_autoencoder_datasets(config, root=ROOT)
    model = build_final_boss_autoencoder(config).to(device)
    checkpoint = load_checkpoint(args.checkpoint, generator=model, map_location=device)
    loader = DataLoader(
        datasets["val"],
        batch_size=int(config.get("validation", {}).get("batch_size", 64)),
        shuffle=False,
        num_workers=int(config["dataloader"].get("num_workers", 0)),
        pin_memory=bool(config["dataloader"].get("pin_memory", True)),
    )
    metrics = evaluate_final_boss_autoencoder(
        model,
        loader,
        device=device,
        rain_stats=rain_stats,
    )
    print(
        json.dumps(
            {
                "checkpoint": args.checkpoint,
                "epoch": checkpoint.get("epoch"),
                "full": metrics["full"],
                "jja": metrics["jja"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
