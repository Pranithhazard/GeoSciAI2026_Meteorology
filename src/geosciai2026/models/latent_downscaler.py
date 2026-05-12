from __future__ import annotations

import torch
from torch import nn


class SameGridResBlock(nn.Module):
    def __init__(self, channels: int, *, dropout: float = 0.0) -> None:
        super().__init__()
        groups = 8 if channels % 8 == 0 else 1
        self.block = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class LatentDownscalingResNet(nn.Module):
    """Small same-grid ResNet for LR-state to A5-O rain-latent translation."""

    def __init__(
        self,
        *,
        input_channels: int,
        latent_channels: int = 1,
        base_channels: int = 32,
        num_blocks: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.input_channels = int(input_channels)
        self.latent_channels = int(latent_channels)
        self.net = nn.Sequential(
            nn.Conv2d(self.input_channels, int(base_channels), kernel_size=3, padding=1),
            nn.SiLU(),
            *[
                SameGridResBlock(int(base_channels), dropout=float(dropout))
                for _ in range(int(num_blocks))
            ],
            nn.GroupNorm(8 if int(base_channels) % 8 == 0 else 1, int(base_channels)),
            nn.SiLU(),
            nn.Conv2d(int(base_channels), self.latent_channels, kernel_size=3, padding=1),
        )

    def forward(self, condition: torch.Tensor) -> dict[str, torch.Tensor]:
        if condition.ndim != 4:
            raise ValueError(
                f"Expected condition shape (B, C, 10, 10), got {tuple(condition.shape)}"
            )
        return {"latent_norm": self.net(condition)}


def build_latent_downscaler(config: dict[str, object]) -> LatentDownscalingResNet:
    model_cfg = config["model"]
    return LatentDownscalingResNet(
        input_channels=int(model_cfg["input_channels"]),
        latent_channels=int(model_cfg.get("latent_channels", 1)),
        base_channels=int(model_cfg.get("base_channels", 32)),
        num_blocks=int(model_cfg.get("num_blocks", 4)),
        dropout=float(model_cfg.get("dropout", 0.05)),
    )
