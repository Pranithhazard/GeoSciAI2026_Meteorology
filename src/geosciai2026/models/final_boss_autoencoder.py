from __future__ import annotations

import torch
from torch import nn


class _GNResBlock(nn.Module):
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


class FinalBossRainAutoencoder(nn.Module):
    """Patch-aware codec for standardized log-rain final-boss latents."""

    def __init__(
        self,
        *,
        variant: str = "saturating",
        in_channels: int = 1,
        hr_topography_channels: int = 1,
        latent_channels: int = 8,
        base_channels: int = 32,
        hidden_channels: int = 128,
        dropout: float = 0.05,
        decoder_use_hr_topography: bool = True,
        saturation_bound: float = 5.0,
    ) -> None:
        super().__init__()
        if variant not in {"saturating", "vae"}:
            raise ValueError(f"Unsupported final-boss AE variant: {variant}")
        self.variant = variant
        self.latent_channels = int(latent_channels)
        self.latent_hw = (10, 10)
        self.decoder_use_hr_topography = bool(decoder_use_hr_topography)
        self.saturation_bound = float(saturation_bound)

        self.encoder_stem = nn.Sequential(
            nn.Conv2d(in_channels, int(base_channels), kernel_size=3, padding=1),
            _GNResBlock(int(base_channels), dropout=float(dropout)),
            _GNResBlock(int(base_channels), dropout=float(dropout)),
            nn.Conv2d(
                int(base_channels),
                int(hidden_channels),
                kernel_size=5,
                stride=5,
                padding=0,
            ),
            _GNResBlock(int(hidden_channels), dropout=float(dropout)),
            _GNResBlock(int(hidden_channels), dropout=float(dropout)),
        )
        self.latent_head = nn.Conv2d(int(hidden_channels), self.latent_channels, kernel_size=1)
        self.logvar_head = nn.Conv2d(int(hidden_channels), self.latent_channels, kernel_size=1)

        self.decoder_in = nn.Sequential(
            nn.Conv2d(self.latent_channels, int(hidden_channels), kernel_size=1),
            _GNResBlock(int(hidden_channels), dropout=float(dropout)),
            _GNResBlock(int(hidden_channels), dropout=float(dropout)),
            nn.ConvTranspose2d(
                int(hidden_channels),
                int(base_channels),
                kernel_size=5,
                stride=5,
            ),
            _GNResBlock(int(base_channels), dropout=float(dropout)),
        )
        if self.decoder_use_hr_topography:
            self.topography_fuse = nn.Sequential(
                nn.Conv2d(
                    int(base_channels) + hr_topography_channels,
                    int(base_channels),
                    kernel_size=3,
                    padding=1,
                ),
                _GNResBlock(int(base_channels), dropout=float(dropout)),
            )
        else:
            self.topography_fuse = None
        self.output = nn.Sequential(
            nn.GroupNorm(8 if int(base_channels) % 8 == 0 else 1, int(base_channels)),
            nn.SiLU(),
            nn.Conv2d(int(base_channels), 1, kernel_size=3, padding=1),
        )

    def saturate(self, z: torch.Tensor) -> torch.Tensor:
        bound = max(self.saturation_bound, 1.0e-6)
        return z * torch.rsqrt(1.0 + torch.square(z / bound))

    def encode(self, x_lograin_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder_stem(x_lograin_norm)
        latent = self.latent_head(hidden)
        if self.variant == "saturating":
            return self.saturate(latent), torch.zeros_like(latent)
        logvar = torch.clamp(self.logvar_head(hidden), min=-10.0, max=10.0)
        return latent, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.variant != "vae":
            return mu
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, latent: torch.Tensor, z_hr: torch.Tensor | None = None) -> torch.Tensor:
        x = self.decoder_in(latent)
        if self.topography_fuse is not None:
            if z_hr is None:
                raise ValueError("z_hr is required when decoder_use_hr_topography=True")
            x = self.topography_fuse(torch.cat([x, z_hr], dim=1))
        return self.output(x)

    def forward(
        self,
        x_lograin_norm: torch.Tensor,
        z_hr: torch.Tensor | None = None,
        *,
        sample_posterior: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        mu, logvar = self.encode(x_lograin_norm)
        if sample_posterior is None:
            sample_posterior = self.variant == "vae" and self.training
        z = self.reparameterize(mu, logvar) if sample_posterior else mu
        return {
            "recon_norm": self.decode(z, z_hr=z_hr),
            "z": z,
            "mu": mu,
            "logvar": logvar,
        }


def build_final_boss_autoencoder(config: dict[str, object]) -> FinalBossRainAutoencoder:
    model_cfg = config["model"]
    return FinalBossRainAutoencoder(
        variant=str(model_cfg.get("variant", "saturating")),
        latent_channels=int(model_cfg.get("latent_channels", 8)),
        base_channels=int(model_cfg.get("base_channels", 32)),
        hidden_channels=int(model_cfg.get("hidden_channels", 128)),
        dropout=float(model_cfg.get("dropout", 0.05)),
        decoder_use_hr_topography=bool(model_cfg.get("decoder_use_hr_topography", True)),
        saturation_bound=float(model_cfg.get("saturation_bound", 5.0)),
    )
