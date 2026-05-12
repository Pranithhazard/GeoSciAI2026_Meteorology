#!/usr/bin/env python3
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import optim
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cache_rain_latents import build_frozen_backbone

from geosciai2026.config import load_config, resolve_device, save_config_copy, set_seed
from geosciai2026.data.a5_latent_generative import (
    encode_lr_rain_anchor,
    latent_stats_from_metadata,
    load_a5_latent_generative_datasets,
)
from geosciai2026.data.latent_downscaling import make_event_balanced_sampler
from geosciai2026.eval.a5_latent_generative import (
    evaluate_a5_latent_generator,
    flatten_a5_latent_generative_metrics,
    save_a5_generative_preview,
)
from geosciai2026.experiment import resolve_run_dirs
from geosciai2026.models.a5_latent_generative import build_a5_latent_generator
from geosciai2026.training.checkpointing import (
    load_checkpoint,
    save_checkpoint,
    save_json,
    save_metrics_csv,
)
from geosciai2026.training.engine import count_parameters, move_batch_to_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train A5-O latent generative downscaler.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/lg0_a5_latent_ddpm_current_lrrain.yaml",
    )
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _row_defaults(epoch: int) -> dict[str, float | str]:
    return {
        "epoch": float(epoch),
        "phase": "a5_latent_generative",
        "train_generator_loss": float("nan"),
        "train_diffusion_loss": float("nan"),
        "train_bridge_loss": float("nan"),
        "train_bridge_mse": float("nan"),
        "train_bridge_l1": float("nan"),
        "val_sample_rain_rmse": float("nan"),
        "val_jja_sample_rain_rmse": float("nan"),
        "val_jja_bestofn_rain_rmse": float("nan"),
        "val_jja_event_bestofn_rain_rmse": float("nan"),
        "val_event_jja_bestofn_rain_rmse": float("nan"),
    }


def _save_metric_plot(history: list[dict[str, float | str]], path: Path) -> None:
    if not history:
        return
    epochs = [float(row["epoch"]) for row in history]
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    axes[0].plot(epochs, [float(row["train_generator_loss"]) for row in history], label="train")
    axes[0].set_title("Training loss")
    axes[0].legend()
    for key in (
        "val_jja_sample_rain_rmse",
        "val_jja_bestofn_rain_rmse",
        "val_jja_event_bestofn_rain_rmse",
    ):
        axes[1].plot(epochs, [float(row.get(key, float("nan"))) for row in history], label=key)
    axes[1].set_title("Validation decoded-rain metrics")
    axes[1].legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _make_loader(config, dataset, *, batch_size: int, train: bool):
    sampler = None
    shuffle = train
    if train and bool(config.get("event_sampling", {}).get("enabled", True)):
        sampler = make_event_balanced_sampler(
            dataset,
            event_fraction=float(config.get("event_sampling", {}).get("event_fraction", 0.5)),
        )
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=int(config.get("dataloader", {}).get("num_workers", 0)),
        pin_memory=bool(config.get("dataloader", {}).get("pin_memory", True)),
    )


def _train_epoch(
    model,
    loader,
    optimizer,
    *,
    frozen_backbone,
    latent_stats,
    device: torch.device,
    variant: str,
    gradient_clip_norm: float | None,
) -> dict[str, float]:
    model.train()
    frozen_backbone.eval()
    total_loss = 0.0
    total_aux = 0.0
    total_bridge_mse = 0.0
    total_bridge_l1 = 0.0
    count = 0
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        condition = batch["condition"]
        target = batch["target_norm"]
        if variant == "bridge":
            source = encode_lr_rain_anchor(
                frozen_backbone,
                batch["lr_rain"],
                latent_stats=latent_stats,
                device=device,
            )
            output = model(source, target, condition)
            aux_key = "bridge_loss"
        else:
            output = model(target, condition)
            aux_key = "eps_loss"
        loss = output["loss"]
        loss.backward()
        if gradient_clip_norm is not None:
            clip_grad_norm_(model.parameters(), gradient_clip_norm)
        optimizer.step()
        batch_size = int(target.shape[0])
        total_loss += float(loss.detach().cpu()) * batch_size
        total_aux += float(output.get(aux_key, loss).detach().cpu()) * batch_size
        total_bridge_mse += float(output.get("bridge_mse", loss).detach().cpu()) * batch_size
        total_bridge_l1 += float(output.get("bridge_l1", loss).detach().cpu()) * batch_size
        count += batch_size
    return {
        "loss": total_loss / max(count, 1),
        "aux_loss": total_aux / max(count, 1),
        "bridge_mse": total_bridge_mse / max(count, 1),
        "bridge_l1": total_bridge_l1 / max(count, 1),
    }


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
    save_config_copy(config, run_dirs["run"] / "config.yaml")
    latent_stats = latent_stats_from_metadata(metadata)

    training_cfg = config["training"]
    validation_cfg = config.get("validation", {})
    train_loader = _make_loader(
        config,
        bundle.datasets["train"],
        batch_size=int(training_cfg.get("batch_size", 128)),
        train=True,
    )
    val_loader = _make_loader(
        config,
        bundle.datasets["val"],
        batch_size=int(validation_cfg.get("batch_size", training_cfg.get("batch_size", 128))),
        train=False,
    )
    val_jja_loader = _make_loader(
        config,
        bundle.datasets["val_jja"],
        batch_size=int(validation_cfg.get("batch_size", training_cfg.get("batch_size", 128))),
        train=False,
    )

    model = build_a5_latent_generator(config).to(device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(training_cfg.get("learning_rate", 5.0e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 1.0e-4)),
    )
    frozen_backbone = build_frozen_backbone(config, device=device)
    variant = str(config["model"].get("variant", "ddpm")).lower()
    start_epoch = 0
    history: list[dict[str, float | str]] = []
    best_sample = float("inf")
    best_bestofn = float("inf")
    best_event_bestofn = float("inf")
    if args.resume:
        checkpoint = load_checkpoint(
            args.resume,
            generator=model,
            optimizer_g=optimizer,
            map_location=device,
        )
        start_epoch = int(checkpoint.get("epoch", 0)) + 1

    save_json(
        run_dirs["run"] / "summary.json",
        {
            "model_parameters": count_parameters(model),
            "metadata": metadata,
            "variant": variant,
            "device": str(device),
        },
    )

    epochs = int(training_cfg.get("epochs", 200))
    gradient_clip_norm = training_cfg.get("gradient_clip_norm")
    gradient_clip_norm = None if gradient_clip_norm is None else float(gradient_clip_norm)
    wet_threshold = float(config.get("data", {}).get("wet_threshold", 0.1))
    eval_samples = int(validation_cfg.get("num_samples", 4))
    eval_steps = int(validation_cfg.get("sampling_steps", 25))
    eval_sampler = str(validation_cfg.get("sampler", "ddim"))
    eval_seed = int(validation_cfg.get("sampling_seed", 123))
    bridge_stochastic = bool(validation_cfg.get("bridge_stochastic", True))
    x0_clip = validation_cfg.get("x0_clip")
    x0_clip = None if x0_clip is None else float(x0_clip)
    event_threshold = float(metadata["event_threshold"])

    for epoch in range(start_epoch, epochs):
        train_metrics = _train_epoch(
            model,
            train_loader,
            optimizer,
            frozen_backbone=frozen_backbone,
            latent_stats=latent_stats,
            device=device,
            variant=variant,
            gradient_clip_norm=gradient_clip_norm,
        )
        val_metrics = evaluate_a5_latent_generator(
            model,
            val_loader,
            frozen_backbone=frozen_backbone,
            latent_stats=latent_stats,
            device=device,
            variant=variant,
            num_samples=eval_samples,
            sampling_steps=eval_steps,
            sampler=eval_sampler,
            seed=eval_seed,
            wet_threshold=wet_threshold,
            event_threshold=event_threshold,
            bridge_stochastic=bridge_stochastic,
            x0_clip=x0_clip,
        )
        val_jja_metrics = evaluate_a5_latent_generator(
            model,
            val_jja_loader,
            frozen_backbone=frozen_backbone,
            latent_stats=latent_stats,
            device=device,
            variant=variant,
            num_samples=eval_samples,
            sampling_steps=eval_steps,
            sampler=eval_sampler,
            seed=eval_seed,
            wet_threshold=wet_threshold,
            event_threshold=event_threshold,
            bridge_stochastic=bridge_stochastic,
            x0_clip=x0_clip,
        )
        row = _row_defaults(epoch)
        row["train_generator_loss"] = train_metrics["loss"]
        if variant == "bridge":
            row["train_bridge_loss"] = train_metrics["aux_loss"]
            row["train_bridge_mse"] = train_metrics["bridge_mse"]
            row["train_bridge_l1"] = train_metrics["bridge_l1"]
        else:
            row["train_diffusion_loss"] = train_metrics["aux_loss"]
        row.update(flatten_a5_latent_generative_metrics("val", val_metrics))
        row.update(flatten_a5_latent_generative_metrics("val_jja", val_jja_metrics))
        row["val_event_jja_bestofn_rain_rmse"] = row["val_jja_event_bestofn_rain_rmse"]
        history.append(row)

        metrics_for_checkpoint = {
            key: float(value)
            for key, value in row.items()
            if key not in {"phase"}
        }
        extras = {"metadata": metadata, "latent_target_stats": metadata["latent_target_stats"]}
        save_checkpoint(
            run_dirs["models"] / "last.pt",
            generator=model,
            critic=None,
            optimizer_g=optimizer,
            optimizer_c=None,
            epoch=epoch,
            metrics=metrics_for_checkpoint,
            config=config,
            normalization_stats=metadata["latent_target_stats"],
            extras=extras,
        )
        if float(row["val_jja_sample_rain_rmse"]) < best_sample:
            best_sample = float(row["val_jja_sample_rain_rmse"])
            save_checkpoint(
                run_dirs["models"] / "best_jja_sample_rain_rmse.pt",
                generator=model,
                critic=None,
                optimizer_g=optimizer,
                optimizer_c=None,
                epoch=epoch,
                metrics=metrics_for_checkpoint,
                config=config,
                normalization_stats=metadata["latent_target_stats"],
                extras=extras,
            )
        if float(row["val_jja_bestofn_rain_rmse"]) < best_bestofn:
            best_bestofn = float(row["val_jja_bestofn_rain_rmse"])
            save_checkpoint(
                run_dirs["models"] / "best_jja_bestofn_rain_rmse.pt",
                generator=model,
                critic=None,
                optimizer_g=optimizer,
                optimizer_c=None,
                epoch=epoch,
                metrics=metrics_for_checkpoint,
                config=config,
                normalization_stats=metadata["latent_target_stats"],
                extras=extras,
            )
            save_a5_generative_preview(
                val_jja_metrics,
                path=run_dirs["run"] / "preview.png",
                title=f"{config['run_name']} epoch={epoch}",
            )
        if float(row["val_jja_event_bestofn_rain_rmse"]) < best_event_bestofn:
            best_event_bestofn = float(row["val_jja_event_bestofn_rain_rmse"])
            save_checkpoint(
                run_dirs["models"] / "best_event_jja_bestofn_rain_rmse.pt",
                generator=model,
                critic=None,
                optimizer_g=optimizer,
                optimizer_c=None,
                epoch=epoch,
                metrics=metrics_for_checkpoint,
                config=config,
                normalization_stats=metadata["latent_target_stats"],
                extras=extras,
            )

        save_metrics_csv(history, run_dirs["run"] / "metrics.csv")
        _save_metric_plot(history, run_dirs["run"] / "metrics.png")
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train_loss": train_metrics["loss"],
                    "val_jja_sample_rain_rmse": row["val_jja_sample_rain_rmse"],
                    "val_jja_bestofn_rain_rmse": row["val_jja_bestofn_rain_rmse"],
                    "val_jja_event_bestofn_rain_rmse": row[
                        "val_jja_event_bestofn_rain_rmse"
                    ],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
