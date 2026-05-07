from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .blocks import ResidualBlock
from .precip_decoder_heads import PrecipDecoderHeads


class HRRainBetaVAE(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int = 1,
        hr_topography_channels: int = 1,
        base_channels: int = 32,
        latent_channels: int = 8,
        latent_hw: tuple[int, int] = (7, 7),
        dropout: float = 0.1,
        decoder_use_hr_topography: bool = False,
        amount_log_max: float = 6.0,
        use_kl: bool = True,
        use_observable_head: bool = False,
        observable_dim: int = 7,
        observable_hidden_dim: int = 128,
    ) -> None:
        super().__init__()

        self.latent_channels = int(latent_channels)
        self.latent_hw = tuple(int(v) for v in latent_hw)
        self.decoder_use_hr_topography = bool(decoder_use_hr_topography)
        self.use_kl = bool(use_kl)
        self.use_observable_head = bool(use_observable_head)

        if self.latent_hw == (7, 7):
            # Preserve the original module layout so A0/A1/A2/A3 checkpoints load unchanged.
            self.encoder = nn.Sequential(
                nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                ResidualBlock(base_channels),
                nn.Dropout2d(dropout),
                nn.Conv2d(base_channels, base_channels, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                ResidualBlock(base_channels),
                nn.Dropout2d(dropout),
                nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                ResidualBlock(base_channels * 2),
                nn.Dropout2d(dropout),
                nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                ResidualBlock(base_channels * 2),
            )
        else:
            self.encoder = nn.Sequential(
                nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                ResidualBlock(base_channels),
                nn.Dropout2d(dropout),
                nn.Conv2d(base_channels, base_channels, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                ResidualBlock(base_channels),
                nn.Dropout2d(dropout),
                nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                ResidualBlock(base_channels * 2),
                nn.Dropout2d(dropout),
                nn.AdaptiveAvgPool2d(self.latent_hw),
                ResidualBlock(base_channels * 2),
            )
        hidden_channels = base_channels * 2
        self.mu_head = nn.Conv2d(hidden_channels, self.latent_channels, kernel_size=1)
        self.logvar_head = nn.Conv2d(hidden_channels, self.latent_channels, kernel_size=1)

        self.decoder_in = nn.Sequential(
            nn.Conv2d(self.latent_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            ResidualBlock(hidden_channels),
        )
        self.up_13 = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            ResidualBlock(hidden_channels),
        )
        self.up_25 = nn.Sequential(
            nn.Conv2d(hidden_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            ResidualBlock(base_channels),
        )
        self.up_50 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            ResidualBlock(base_channels),
        )
        if self.decoder_use_hr_topography:
            self.topography_fuse = nn.Sequential(
                nn.Conv2d(
                    base_channels + hr_topography_channels,
                    base_channels,
                    kernel_size=3,
                    padding=1,
                ),
                nn.ReLU(inplace=True),
                ResidualBlock(base_channels),
            )
        else:
            self.topography_fuse = None
        self.heads = PrecipDecoderHeads(base_channels, amount_log_max=amount_log_max)
        if self.use_observable_head:
            latent_dim = self.latent_channels * self.latent_hw[0] * self.latent_hw[1]
            self.observable_head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(latent_dim, int(observable_hidden_dim)),
                nn.SiLU(),
                nn.Linear(int(observable_hidden_dim), max(int(observable_hidden_dim) // 2, 1)),
                nn.SiLU(),
                nn.Linear(max(int(observable_hidden_dim) // 2, 1), int(observable_dim)),
            )
        else:
            self.observable_head = None

    def encode(self, x_hr_rain: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(x_hr_rain)
        mu = self.mu_head(hidden)
        logvar = torch.clamp(self.logvar_head(hidden), min=-10.0, max=10.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, z_hr: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        x = self.decoder_in(z)
        x = F.interpolate(x, size=(13, 13), mode="bilinear", align_corners=False)
        x = self.up_13(x)
        x = F.interpolate(x, size=(25, 25), mode="bilinear", align_corners=False)
        x = self.up_25(x)
        x = F.interpolate(x, size=(50, 50), mode="bilinear", align_corners=False)
        x = self.up_50(x)
        if self.topography_fuse is not None:
            if z_hr is None:
                raise ValueError("z_hr is required when decoder_use_hr_topography=True")
            x = self.topography_fuse(torch.cat([x, z_hr], dim=1))
        decoded = self.heads(x)
        decoded["features"] = x
        return decoded

    def forward(
        self,
        x_hr_rain: torch.Tensor,
        z_hr: torch.Tensor | None = None,
        *,
        sample_posterior: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        mu, logvar = self.encode(x_hr_rain)
        if sample_posterior is None:
            sample_posterior = self.use_kl and self.training
        z = self.reparameterize(mu, logvar) if sample_posterior else mu
        decoded = self.decode(z, z_hr=z_hr)
        output = {
            "mu": mu,
            "logvar": logvar,
            "z": z,
            **decoded,
        }
        if self.observable_head is not None:
            output["observable_pred_norm"] = self.observable_head(mu)
        return output
