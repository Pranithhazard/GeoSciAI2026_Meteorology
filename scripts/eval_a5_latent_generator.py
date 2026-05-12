#!/usr/bin/env python3
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cache_rain_latents import build_frozen_backbone

from geosciai2026.config import load_config, resolve_device, set_seed
from geosciai2026.data.a5_latent_generative import (
    latent_stats_from_metadata,
    load_a5_latent_generative_datasets,
)
from geosciai2026.eval.a5_latent_generative import (
    evaluate_a5_latent_generator,
    flatten_a5_latent_generative_metrics,
    save_a5_generative_preview,
)
from geosciai2026.experiment import resolve_run_dirs
from geosciai2026.models.a5_latent_generative import build_a5_latent_generator
from geosciai2026.training.checkpointing import load_checkpoint, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate A5-O latent generative downscaler.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/lg0_a5_latent_ddpm_current_lrrain.yaml",
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--split", type=str, default="train,val,val_jja")
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--sampling-steps", type=int, default=50)
    parser.add_argument("--sampler", type=str, default="ddim")
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--sampling-seed", type=int, default=123)
    bridge_group = parser.add_mutually_exclusive_group()
    bridge_group.add_argument("--bridge-deterministic", action="store_true")
    bridge_group.add_argument("--bridge-stochastic", action="store_true")
    parser.add_argument("--bridge-eps", type=float, default=None)
    parser.add_argument("--output-tag", type=str, default=None)
    parser.add_argument("--save-arrays", action="store_true")
    return parser.parse_args()


def _make_loader(config, dataset, *, batch_size: int):
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(config.get("dataloader", {}).get("num_workers", 0)),
        pin_memory=bool(config.get("dataloader", {}).get("pin_memory", True)),
    )


def _save_arrays(path: Path, metrics: dict[str, object]) -> None:
    arrays = metrics["arrays"]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def _tagged_name(stem: str, tag: str | None, suffix: str) -> str:
    if not tag:
        return f"{stem}{suffix}"
    safe_tag = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in tag)
    return f"{stem}_{safe_tag}{suffix}"


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    set_seed(int(config.get("seed", 42)))
    device = resolve_device(config.get("device", "cuda:0"))
    run_dirs = resolve_run_dirs(config, root=ROOT)
    bundle = load_a5_latent_generative_datasets(config, root=ROOT)
    metadata = bundle.metadata
    config["model"]["input_channels"] = int(metadata["input_channels"])
    latent_stats = latent_stats_from_metadata(metadata)
    model = build_a5_latent_generator(config).to(device)
    checkpoint = load_checkpoint(args.checkpoint, generator=model, map_location=device)
    if args.bridge_eps is not None and hasattr(model, "eps"):
        model.eps = float(args.bridge_eps)
    frozen_backbone = build_frozen_backbone(config, device=device)
    variant = str(config["model"].get("variant", "ddpm")).lower()
    eval_cfg = config.get("validation", {})
    wet_threshold = float(config.get("data", {}).get("wet_threshold", 0.1))
    event_threshold = float(metadata["event_threshold"])
    bridge_stochastic = bool(eval_cfg.get("bridge_stochastic", True))
    if args.bridge_deterministic:
        bridge_stochastic = False
    if args.bridge_stochastic:
        bridge_stochastic = True
    x0_clip = eval_cfg.get("x0_clip")
    x0_clip = None if x0_clip is None else float(x0_clip)

    output = {
        "checkpoint": args.checkpoint,
        "epoch": int(checkpoint.get("epoch", -1)),
        "variant": variant,
        "num_samples": int(args.num_samples),
        "sampling_steps": int(args.sampling_steps),
        "sampler": str(args.sampler),
        "eta": float(args.eta),
        "sampling_seed": int(args.sampling_seed),
        "bridge_stochastic": bool(bridge_stochastic),
        "bridge_eps": float(getattr(model, "eps", float("nan"))),
        "output_tag": args.output_tag,
        "metrics": {},
    }
    for split in [part.strip() for part in args.split.split(",") if part.strip()]:
        loader = _make_loader(
            config,
            bundle.datasets[split],
            batch_size=int(eval_cfg.get("batch_size", 128)),
        )
        metrics = evaluate_a5_latent_generator(
            model,
            loader,
            frozen_backbone=frozen_backbone,
            latent_stats=latent_stats,
            device=device,
            variant=variant,
            num_samples=int(args.num_samples),
            sampling_steps=int(args.sampling_steps),
            sampler=str(args.sampler),
            eta=float(args.eta),
            seed=int(args.sampling_seed),
            wet_threshold=wet_threshold,
            event_threshold=event_threshold,
            bridge_stochastic=bridge_stochastic,
            x0_clip=x0_clip,
        )
        output["metrics"][split] = flatten_a5_latent_generative_metrics(split, metrics)
        if args.save_arrays:
            _save_arrays(
                run_dirs["run"] / _tagged_name(f"predictions_{split}", args.output_tag, ".npz"),
                metrics,
            )
            save_a5_generative_preview(
                metrics,
                path=run_dirs["run"] / _tagged_name(f"preview_{split}", args.output_tag, ".png"),
                title=f"{config['run_name']} | {split}",
                max_rows=8 if split != "train" else 4,
            )
    save_json(run_dirs["run"] / _tagged_name("eval_summary", args.output_tag, ".json"), output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
