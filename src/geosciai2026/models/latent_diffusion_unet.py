from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half_dim = dim // 2
    exponent = (
        -math.log(10000.0)
        * torch.arange(half_dim, device=timesteps.device, dtype=torch.float32)
        / max(half_dim, 1)
    )
    freqs = torch.exp(exponent)
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class TimeConditionedResBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        time_embed_dim: int,
        groups: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        norm_groups_in = groups if in_channels % groups == 0 else 1
        norm_groups_out = groups if out_channels % groups == 0 else 1
        self.in_layers = nn.Sequential(
            nn.GroupNorm(norm_groups_in, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        )
        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_embed_dim, out_channels),
        )
        self.out_layers = nn.Sequential(
            nn.GroupNorm(norm_groups_out, out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.in_layers(x)
        h = h + self.time_proj(time_emb).unsqueeze(-1).unsqueeze(-1)
        h = self.out_layers(h)
        return h + self.skip(x)


class LatentDiffusionUNet(nn.Module):
    """Small conditional 2D U-Net for latent-space diffusion on 7x7 tensors."""

    def __init__(
        self,
        *,
        latent_channels: int = 8,
        cond_channels: int = 32,
        base_channels: int = 64,
        time_embed_dim: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.time_embed_dim = int(time_embed_dim)

        self.time_mlp = nn.Sequential(
            nn.Linear(self.time_embed_dim, self.time_embed_dim),
            nn.SiLU(),
            nn.Linear(self.time_embed_dim, self.time_embed_dim),
        )

        in_channels = latent_channels + cond_channels
        self.input_proj = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        self.down_block1 = TimeConditionedResBlock(
            base_channels,
            base_channels,
            time_embed_dim=self.time_embed_dim,
            dropout=dropout,
        )
        self.downsample = nn.Conv2d(
            base_channels,
            base_channels * 2,
            kernel_size=3,
            stride=2,
            padding=1,
        )
        self.down_block2 = TimeConditionedResBlock(
            base_channels * 2,
            base_channels * 2,
            time_embed_dim=self.time_embed_dim,
            dropout=dropout,
        )
        self.mid_block1 = TimeConditionedResBlock(
            base_channels * 2,
            base_channels * 2,
            time_embed_dim=self.time_embed_dim,
            dropout=dropout,
        )
        self.mid_block2 = TimeConditionedResBlock(
            base_channels * 2,
            base_channels * 2,
            time_embed_dim=self.time_embed_dim,
            dropout=dropout,
        )
        self.up_proj = nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1)
        self.up_block = TimeConditionedResBlock(
            base_channels * 2,
            base_channels,
            time_embed_dim=self.time_embed_dim,
            dropout=dropout,
        )
        self.output = nn.Sequential(
            nn.GroupNorm(8 if base_channels % 8 == 0 else 1, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, latent_channels, kernel_size=3, padding=1),
        )

    def forward(
        self,
        z_t: torch.Tensor,
        timesteps: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        time_emb = self.time_mlp(timestep_embedding(timesteps, self.time_embed_dim))
        x = torch.cat([z_t, cond], dim=1)
        x = self.input_proj(x)

        skip = self.down_block1(x, time_emb)
        x = self.downsample(skip)
        x = self.down_block2(x, time_emb)
        x = self.mid_block1(x, time_emb)
        x = self.mid_block2(x, time_emb)

        x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        x = self.up_proj(x)
        x = self.up_block(torch.cat([x, skip], dim=1), time_emb)
        return self.output(x)
