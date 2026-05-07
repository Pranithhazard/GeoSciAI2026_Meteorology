from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch


def save_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def save_checkpoint(
    path: str | Path,
    *,
    generator,
    critic,
    optimizer_g,
    optimizer_c,
    epoch: int,
    metrics: dict[str, float],
    config: dict[str, Any],
    normalization_stats: dict[str, Any],
    extras: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "metrics": metrics,
        "config": config,
        "normalization_stats": normalization_stats,
        "generator_state_dict": generator.state_dict(),
        "critic_state_dict": critic.state_dict() if critic is not None else None,
        "optimizer_g_state_dict": optimizer_g.state_dict() if optimizer_g is not None else None,
        "optimizer_c_state_dict": optimizer_c.state_dict() if optimizer_c is not None else None,
    }
    if extras:
        payload.update(extras)
    torch.save(payload, path)


def load_checkpoint(
    path: str | Path,
    *,
    generator,
    critic=None,
    optimizer_g=None,
    optimizer_c=None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=map_location)
    generator.load_state_dict(checkpoint["generator_state_dict"])
    latent_scaling = checkpoint.get("latent_scaling")
    if latent_scaling is not None and hasattr(generator, "set_latent_scale_factor"):
        generator.set_latent_scale_factor(float(latent_scaling.get("scale_factor", 1.0)))
    if critic is not None and checkpoint.get("critic_state_dict") is not None:
        critic.load_state_dict(checkpoint["critic_state_dict"])
    if optimizer_g is not None and checkpoint.get("optimizer_g_state_dict") is not None:
        optimizer_g.load_state_dict(checkpoint["optimizer_g_state_dict"])
    if optimizer_c is not None and checkpoint.get("optimizer_c_state_dict") is not None:
        optimizer_c.load_state_dict(checkpoint["optimizer_c_state_dict"])
    return checkpoint


def save_metrics_csv(history: list[dict[str, float]], path: str | Path) -> None:
    if not history:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(history[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def save_metric_plot(history: list[dict[str, float]], path: str | Path) -> None:
    if not history:
        return
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(2, 1, figsize=(8, 8), constrained_layout=True)

    axes[0].plot(
        epochs, [row.get("train_generator_loss", float("nan")) for row in history], label="train_g"
    )
    axes[0].plot(
        epochs, [row.get("train_critic_loss", float("nan")) for row in history], label="train_c"
    )
    axes[0].set_title("Training losses")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(
        epochs, [row.get("val_full_rmse", float("nan")) for row in history], label="val_full_rmse"
    )
    axes[1].plot(
        epochs, [row.get("val_jja_rmse", float("nan")) for row in history], label="val_jja_rmse"
    )
    axes[1].set_title("Validation RMSE")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
