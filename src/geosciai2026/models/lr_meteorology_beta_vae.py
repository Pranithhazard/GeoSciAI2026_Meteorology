from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .blocks import ResidualBlock


class LRMeteorologyBetaVAE(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int | None = None,
        lr_topography_channels: int = 1,
        base_channels: int = 32,
        latent_channels: int = 1,
        latent_hw: tuple[int, int] = (10, 10),
        dropout: float = 0.1,
        decoder_use_lr_topography: bool = True,
        use_kl: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels if out_channels is not None else in_channels)
        self.latent_channels = int(latent_channels)
        self.latent_hw = tuple(int(v) for v in latent_hw)
        self.decoder_use_lr_topography = bool(decoder_use_lr_topography)
        self.use_kl = bool(use_kl)

        hidden_channels = int(base_channels) * 2
        self.encoder = nn.Sequential(
            nn.Conv2d(self.in_channels, base_channels, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResidualBlock(base_channels),
            nn.Dropout2d(dropout),
            nn.Conv2d(base_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResidualBlock(hidden_channels),
            nn.Dropout2d(dropout),
            nn.AdaptiveAvgPool2d(self.latent_hw),
            ResidualBlock(hidden_channels),
        )
        self.mu_head = nn.Conv2d(hidden_channels, self.latent_channels, kernel_size=1)
        self.logvar_head = nn.Conv2d(hidden_channels, self.latent_channels, kernel_size=1)

        self.decoder_in = nn.Sequential(
            nn.Conv2d(self.latent_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResidualBlock(hidden_channels),
        )
        self.decoder_body = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResidualBlock(hidden_channels),
            nn.Conv2d(hidden_channels, base_channels, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResidualBlock(base_channels),
        )
        if self.decoder_use_lr_topography:
            self.topography_fuse = nn.Sequential(
                nn.Conv2d(
                    base_channels + lr_topography_channels,
                    base_channels,
                    kernel_size=3,
                    padding=1,
                ),
                nn.SiLU(inplace=True),
                ResidualBlock(base_channels),
            )
        else:
            self.topography_fuse = None
        self.reconstruction_head = nn.Conv2d(base_channels, self.out_channels, kernel_size=1)

    def encode(self, x_lr_met: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(x_lr_met)
        mu = self.mu_head(hidden)
        logvar = torch.clamp(self.logvar_head(hidden), min=-10.0, max=10.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, z_lr: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        x = self.decoder_in(z)
        if x.shape[-2:] != (10, 10):
            x = F.interpolate(x, size=(10, 10), mode="bilinear", align_corners=False)
        x = self.decoder_body(x)
        if self.topography_fuse is not None:
            if z_lr is None:
                raise ValueError("z_lr is required when decoder_use_lr_topography=True")
            x = self.topography_fuse(torch.cat([x, z_lr], dim=1))
        return {"reconstruction": self.reconstruction_head(x), "features": x}

    def forward(
        self,
        x_lr_met: torch.Tensor,
        z_lr: torch.Tensor | None = None,
        *,
        sample_posterior: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        mu, logvar = self.encode(x_lr_met)
        if sample_posterior is None:
            sample_posterior = self.use_kl and self.training
        z = self.reparameterize(mu, logvar) if sample_posterior else mu
        decoded = self.decode(z, z_lr=z_lr)
        return {
            "mu": mu,
            "logvar": logvar,
            "z": z,
            **decoded,
        }
