from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .latent_diffusion_unet import TimeConditionedResBlock


class PlainResBlock(nn.Module):
    def __init__(self, channels: int, *, dropout: float = 0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(8 if channels % 8 == 0 else 1, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(8 if channels % 8 == 0 else 1, channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


def upsample_lr_sequence_to_hr(x_lr: torch.Tensor, *, size: tuple[int, int]) -> torch.Tensor:
    if x_lr.ndim != 5:
        raise ValueError(f"Expected x_lr shape (B, T, C, H, W), got {tuple(x_lr.shape)}")
    batch, steps, channels, height, width = x_lr.shape
    x = x_lr.reshape(batch * steps, channels, height, width)
    x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    return x.reshape(batch, steps * channels, size[0], size[1])


class PixelBaseUNet(nn.Module):
    """Compact deterministic base predictor for normalized log-rain."""

    def __init__(
        self,
        *,
        lr_channels: int,
        temporal_window: int = 8,
        base_channels: int = 48,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.lr_channels = int(lr_channels)
        self.temporal_window = int(temporal_window)
        input_channels = self.lr_channels * self.temporal_window + 1

        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, base_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            PlainResBlock(base_channels, dropout=dropout),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1),
            PlainResBlock(base_channels * 2, dropout=dropout),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1),
            PlainResBlock(base_channels * 4, dropout=dropout),
            PlainResBlock(base_channels * 4, dropout=dropout),
        )
        self.up1_proj = nn.Conv2d(base_channels * 4, base_channels * 2, kernel_size=3, padding=1)
        self.up1 = PlainResBlock(base_channels * 4, dropout=dropout)
        self.up2_proj = nn.Conv2d(base_channels * 4, base_channels, kernel_size=3, padding=1)
        self.up2 = PlainResBlock(base_channels * 2, dropout=dropout)
        self.head = nn.Sequential(
            nn.GroupNorm(8 if base_channels * 2 % 8 == 0 else 1, base_channels * 2),
            nn.SiLU(),
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_channels, 1, kernel_size=1),
        )

    def forward(self, x_lr: torch.Tensor, z_hr: torch.Tensor) -> dict[str, torch.Tensor]:
        lr_up = upsample_lr_sequence_to_hr(x_lr, size=tuple(z_hr.shape[-2:]))
        x = torch.cat([lr_up, z_hr], dim=1)
        skip1 = self.stem(x)
        skip2 = self.down1(skip1)
        x = self.down2(skip2)

        x = F.interpolate(self.up1_proj(x), size=skip2.shape[-2:], mode="nearest")
        x = self.up1(torch.cat([x, skip2], dim=1))
        x = F.interpolate(self.up2_proj(x), size=skip1.shape[-2:], mode="nearest")
        x = self.up2(torch.cat([x, skip1], dim=1))
        return {"base_s": self.head(x)}


class PixelResidualDenoiser(nn.Module):
    """Small time-conditioned U-Net that predicts residual diffusion noise."""

    def __init__(
        self,
        *,
        lr_channels: int,
        temporal_window: int = 8,
        base_channels: int = 48,
        time_embed_dim: int = 128,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.lr_channels = int(lr_channels)
        self.temporal_window = int(temporal_window)
        self.time_embed_dim = int(time_embed_dim)
        input_channels = 1 + 1 + 1 + self.lr_channels * self.temporal_window

        self.time_mlp = nn.Sequential(
            nn.Linear(self.time_embed_dim, self.time_embed_dim),
            nn.SiLU(),
            nn.Linear(self.time_embed_dim, self.time_embed_dim),
        )
        self.input_proj = nn.Conv2d(input_channels, base_channels, kernel_size=3, padding=1)
        self.down_block1 = TimeConditionedResBlock(
            base_channels,
            base_channels,
            time_embed_dim=self.time_embed_dim,
            dropout=dropout,
        )
        self.downsample1 = nn.Conv2d(
            base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1
        )
        self.down_block2 = TimeConditionedResBlock(
            base_channels * 2,
            base_channels * 2,
            time_embed_dim=self.time_embed_dim,
            dropout=dropout,
        )
        self.downsample2 = nn.Conv2d(
            base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1
        )
        self.mid_block1 = TimeConditionedResBlock(
            base_channels * 4,
            base_channels * 4,
            time_embed_dim=self.time_embed_dim,
            dropout=dropout,
        )
        self.mid_block2 = TimeConditionedResBlock(
            base_channels * 4,
            base_channels * 4,
            time_embed_dim=self.time_embed_dim,
            dropout=dropout,
        )
        self.up1_proj = nn.Conv2d(base_channels * 4, base_channels * 2, kernel_size=3, padding=1)
        self.up_block1 = TimeConditionedResBlock(
            base_channels * 4,
            base_channels * 2,
            time_embed_dim=self.time_embed_dim,
            dropout=dropout,
        )
        self.up2_proj = nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1)
        self.up_block2 = TimeConditionedResBlock(
            base_channels * 2,
            base_channels,
            time_embed_dim=self.time_embed_dim,
            dropout=dropout,
        )
        self.output = nn.Sequential(
            nn.GroupNorm(8 if base_channels % 8 == 0 else 1, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, 1, kernel_size=3, padding=1),
        )

    def forward(
        self,
        residual_t: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        x_lr: torch.Tensor,
        z_hr: torch.Tensor,
        base_s: torch.Tensor,
        time_embedding_fn,
    ) -> torch.Tensor:
        time_emb = self.time_mlp(time_embedding_fn(timesteps, self.time_embed_dim))
        lr_up = upsample_lr_sequence_to_hr(x_lr, size=tuple(z_hr.shape[-2:]))
        x = torch.cat([residual_t, base_s, z_hr, lr_up], dim=1)
        x = self.input_proj(x)

        skip1 = self.down_block1(x, time_emb)
        x = self.downsample1(skip1)
        skip2 = self.down_block2(x, time_emb)
        x = self.downsample2(skip2)
        x = self.mid_block1(x, time_emb)
        x = self.mid_block2(x, time_emb)
        x = F.interpolate(self.up1_proj(x), size=skip2.shape[-2:], mode="nearest")
        x = self.up_block1(torch.cat([x, skip2], dim=1), time_emb)
        x = F.interpolate(self.up2_proj(x), size=skip1.shape[-2:], mode="nearest")
        x = self.up_block2(torch.cat([x, skip1], dim=1), time_emb)
        return self.output(x)
