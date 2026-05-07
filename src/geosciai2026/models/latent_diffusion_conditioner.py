from __future__ import annotations

import torch
from torch import nn

from .latent_prior_net import TemporalLatentPriorCore


class LatentDiffusionConditioner(nn.Module):
    """Maps LR meteorology windows to latent-resolution conditioning features."""

    def __init__(
        self,
        *,
        lr_channels: int,
        prior_use_hr_topography: bool,
        hr_topography_channels: int = 1,
        temporal_window: int = 8,
        temporal_compression: str = "average",
        base_channels: int = 32,
        recurrent_channels: tuple[int, int, int] = (32, 64, 64),
        latent_feature_channels: int = 32,
        cond_channels: int = 32,
        latent_hw: tuple[int, int] = (7, 7),
        dropout: float = 0.15,
        recurrent_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.prior_use_hr_topography = bool(prior_use_hr_topography)
        self.core = TemporalLatentPriorCore(
            lr_channels=lr_channels,
            prior_use_hr_topography=self.prior_use_hr_topography,
            hr_topography_channels=hr_topography_channels,
            temporal_window=temporal_window,
            temporal_compression=temporal_compression,
            base_channels=base_channels,
            recurrent_channels=recurrent_channels,
            latent_channels=cond_channels,
            latent_hw=latent_hw,
            latent_feature_channels=latent_feature_channels,
            dropout=dropout,
            recurrent_dropout=recurrent_dropout,
        )
        self.projection = nn.Sequential(
            nn.Conv2d(latent_feature_channels, cond_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(cond_channels, cond_channels, kernel_size=1),
        )

    def forward(
        self,
        x_lr: torch.Tensor,
        z_hr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        features = self.core.forward_features(
            x_lr,
            z_hr=z_hr if self.prior_use_hr_topography else None,
        )
        return self.projection(features)
