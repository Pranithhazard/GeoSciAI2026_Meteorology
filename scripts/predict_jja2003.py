#!/usr/bin/env python3
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from geosciai2026.config import load_config, resolve_device
from geosciai2026.experiment import (
    build_model_pair,
    make_eval_loader,
    prepare_datasets,
    resolve_run_dirs,
)
from geosciai2026.training import load_checkpoint, predict_ensemble_outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict hidden JJA 2003 HR rain fields.")
    parser.add_argument("--config", type=str, default="configs/wgangp_v1.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--ensemble-size", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = resolve_device(config.get("device", "cuda:1"))
    run_dirs = resolve_run_dirs(config, root=ROOT)

    _, _, _, datasets = prepare_datasets(config, root=ROOT, include_hidden_eval=True)
    if "hidden_eval" not in datasets:
        raise RuntimeError("Hidden eval dataset is unavailable")

    loader = make_eval_loader(config, datasets["hidden_eval"])
    generator, _ = build_model_pair(config)
    generator = generator.to(device)
    load_checkpoint(args.checkpoint, generator=generator, map_location=device)
    generator.eval()

    default_ensemble = int(
        config.get("validation", {}).get(
            "ensemble_size", config["training"].get("val_ensemble_size", 1)
        )
    )
    ensemble_size = args.ensemble_size or default_ensemble
    payload_parts: dict[str, list[np.ndarray]] = {
        "prediction": [],
        "year": [],
        "timestep": [],
    }
    optional_parts: dict[str, list[np.ndarray]] = {
        "occ_prob": [],
        "amount_raw": [],
    }

    with torch.no_grad():
        for batch in loader:
            batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            outputs = predict_ensemble_outputs(
                generator,
                batch["x_lr"],
                batch["z_hr"],
                ensemble_size=ensemble_size,
                device=device,
                amp_enabled=bool(config.get("amp", False)),
            )
            payload_parts["prediction"].append(
                outputs["rain"][:, 0].cpu().numpy().astype(np.float32, copy=False)
            )
            payload_parts["year"].append(batch["year"].cpu().numpy())
            payload_parts["timestep"].append(batch["timestep"].cpu().numpy())
            if "occ_prob" in outputs:
                optional_parts["occ_prob"].append(
                    outputs["occ_prob"][:, 0].cpu().numpy().astype(np.float32, copy=False)
                )
            if "amount_raw" in outputs:
                optional_parts["amount_raw"].append(
                    outputs["amount_raw"][:, 0].cpu().numpy().astype(np.float32, copy=False)
                )

    output_payload = {key: np.concatenate(values, axis=0) for key, values in payload_parts.items()}
    for key, values in optional_parts.items():
        if values:
            output_payload[key] = np.concatenate(values, axis=0)

    output_path = run_dirs["run"] / "predictions" / "jja2003_ensemble_mean.npz"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **output_payload)
    payload = {
        "output": str(output_path),
        "shape": list(output_payload["prediction"].shape),
        "first_timestep": int(output_payload["timestep"][0])
        if output_payload["timestep"].size
        else None,
        "last_timestep": int(output_payload["timestep"][-1])
        if output_payload["timestep"].size
        else None,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
