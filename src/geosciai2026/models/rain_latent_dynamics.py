from __future__ import annotations

import torch
from torch import nn

from .convgru import ConvGRUBlock


class PersistenceRainLatentDynamics(nn.Module):
    """No-train baseline: the next latent is the most recent latent."""

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        if history.ndim != 5:
            raise ValueError(f"Expected history shape (B, H, C, Y, X), got {tuple(history.shape)}")
        return history[:, -1]


class LinearRainLatentDynamics(nn.Module):
    """Ridge-like linear baseline trained with AdamW weight decay."""

    def __init__(
        self,
        *,
        history_length: int = 8,
        latent_channels: int = 1,
        latent_hw: tuple[int, int] = (10, 10),
    ) -> None:
        super().__init__()
        self.history_length = int(history_length)
        self.latent_channels = int(latent_channels)
        self.latent_hw = tuple(int(v) for v in latent_hw)
        latent_dim = self.latent_channels * self.latent_hw[0] * self.latent_hw[1]
        self.linear = nn.Linear(self.history_length * latent_dim, latent_dim)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        if history.ndim != 5:
            raise ValueError(f"Expected history shape (B, H, C, Y, X), got {tuple(history.shape)}")
        batch = history.size(0)
        flat = history.reshape(batch, -1)
        output = self.linear(flat)
        return output.view(batch, self.latent_channels, *self.latent_hw)


class ConvGRURainLatentDynamics(nn.Module):
    """Compact spatial recurrent model for 1x10x10 latent fields."""

    def __init__(
        self,
        *,
        latent_channels: int = 1,
        hidden_channels: int = 32,
        kernel_size: int = 3,
        dropout: float = 0.05,
        recurrent_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.block = ConvGRUBlock(
            int(latent_channels),
            int(hidden_channels),
            kernel_size=int(kernel_size),
            dropout=float(dropout),
            recurrent_dropout=float(recurrent_dropout),
        )
        self.head = nn.Sequential(
            nn.Conv2d(int(hidden_channels), int(hidden_channels), kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(int(hidden_channels), int(latent_channels), kernel_size=1),
        )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        if history.ndim != 5:
            raise ValueError(f"Expected history shape (B, H, C, Y, X), got {tuple(history.shape)}")
        _, hidden = self.block(history)
        return self.head(hidden)


def build_rain_latent_dynamics_model(config: dict[str, object]) -> nn.Module:
    model_cfg = config["model"]
    variant = str(model_cfg.get("variant", "convgru")).lower()
    history_length = int(model_cfg.get("history_length", 8))
    latent_channels = int(model_cfg.get("latent_channels", 1))
    latent_hw = tuple(int(v) for v in model_cfg.get("latent_hw", [10, 10]))

    if variant == "persistence":
        return PersistenceRainLatentDynamics()
    if variant == "linear":
        return LinearRainLatentDynamics(
            history_length=history_length,
            latent_channels=latent_channels,
            latent_hw=latent_hw,
        )
    if variant == "convgru":
        return ConvGRURainLatentDynamics(
            latent_channels=latent_channels,
            hidden_channels=int(model_cfg.get("hidden_channels", 32)),
            kernel_size=int(model_cfg.get("kernel_size", 3)),
            dropout=float(model_cfg.get("dropout", 0.05)),
            recurrent_dropout=float(model_cfg.get("recurrent_dropout", 0.0)),
        )
    raise ValueError(f"Unknown rain latent dynamics variant: {variant}")
