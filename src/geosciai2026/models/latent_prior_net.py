from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from geosciai2026.config import load_config
from geosciai2026.training.checkpointing import load_checkpoint

from .blocks import ResidualBlock
from .convgru import ConvGRUBlock
from .hr_rain_beta_vae import HRRainBetaVAE


def _resolve_repo_relative_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def build_stage1_autoencoder(stage1_config: dict[str, Any]) -> HRRainBetaVAE:
    model_cfg = stage1_config["model"]
    training_cfg = stage1_config["training"]
    kl_cfg = training_cfg.get("kl", {})
    return HRRainBetaVAE(
        in_channels=1,
        hr_topography_channels=1,
        base_channels=int(model_cfg.get("base_channels", 32)),
        latent_channels=int(model_cfg.get("latent_channels", 8)),
        latent_hw=tuple(int(v) for v in model_cfg.get("latent_hw", [7, 7])),
        dropout=float(model_cfg.get("dropout", 0.1)),
        decoder_use_hr_topography=bool(model_cfg.get("decoder_use_hr_topography", False)),
        amount_log_max=float(model_cfg.get("amount_log_max", 6.0)),
        use_kl=bool(kl_cfg.get("use_kl", False)),
    )


class FrozenStage1Backbone(nn.Module):
    def __init__(self, autoencoder: HRRainBetaVAE) -> None:
        super().__init__()
        self.autoencoder = autoencoder.eval()
        for parameter in self.autoencoder.parameters():
            parameter.requires_grad = False

    @property
    def decoder_use_hr_topography(self) -> bool:
        return bool(self.autoencoder.decoder_use_hr_topography)

    @property
    def latent_channels(self) -> int:
        return int(self.autoencoder.latent_channels)

    @property
    def latent_hw(self) -> tuple[int, int]:
        return tuple(int(v) for v in self.autoencoder.latent_hw)

    def encode_posterior(self, y_hr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            mu_q, logvar_q = self.autoencoder.encode(y_hr)
        return mu_q.detach(), logvar_q.detach()

    def decode_latent(
        self,
        z: torch.Tensor,
        *,
        z_hr: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        return self.autoencoder.decode(
            z,
            z_hr=z_hr if self.decoder_use_hr_topography else None,
        )


def load_frozen_stage1_backbone(
    config: dict[str, Any],
    *,
    root: Path,
    device: torch.device,
) -> tuple[FrozenStage1Backbone, dict[str, Any], dict[str, Any]]:
    model_cfg = config["model"]
    stage1_config_path = _resolve_repo_relative_path(root, str(model_cfg["stage1_backbone_config"]))
    stage1_checkpoint_path = _resolve_repo_relative_path(
        root,
        str(model_cfg["stage1_backbone_checkpoint"]),
    )
    stage1_config = load_config(stage1_config_path)
    autoencoder = build_stage1_autoencoder(stage1_config).to(device)
    checkpoint = load_checkpoint(stage1_checkpoint_path, generator=autoencoder, map_location=device)
    return FrozenStage1Backbone(autoencoder), stage1_config, checkpoint


class TemporalLatentPriorCore(nn.Module):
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
        latent_channels: int = 8,
        latent_hw: tuple[int, int] = (7, 7),
        latent_feature_channels: int = 32,
        dropout: float = 0.15,
        recurrent_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if temporal_window != 8:
            raise ValueError("TemporalLatentPriorCore currently expects temporal_window=8")
        if temporal_compression not in {"average", "learned_conv1d"}:
            raise ValueError(f"Unsupported temporal_compression: {temporal_compression}")
        if len(recurrent_channels) != 3:
            raise ValueError("recurrent_channels must contain exactly three stage widths")
        if len(tuple(latent_hw)) != 2 or any(int(v) <= 0 for v in latent_hw):
            raise ValueError(f"latent_hw must contain two positive integers, got {latent_hw}")

        self.temporal_window = int(temporal_window)
        self.temporal_compression = str(temporal_compression)
        self.prior_use_hr_topography = bool(prior_use_hr_topography)
        self.latent_channels = int(latent_channels)
        self.latent_hw = tuple(int(v) for v in latent_hw)
        self.stage_channels = tuple(int(ch) for ch in recurrent_channels)

        stem_in_channels = lr_channels + (
            hr_topography_channels if self.prior_use_hr_topography else 0
        )
        self.stem = nn.Sequential(
            nn.Conv2d(stem_in_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
        )
        self.stage1_in = (
            nn.Identity()
            if base_channels == self.stage_channels[0]
            else nn.Conv2d(base_channels, self.stage_channels[0], kernel_size=3, padding=1)
        )
        self.stage2_in = nn.Conv2d(
            self.stage_channels[0], self.stage_channels[1], kernel_size=3, padding=1
        )
        self.stage3_in = nn.Conv2d(
            self.stage_channels[1], self.stage_channels[2], kernel_size=3, padding=1
        )

        self.stage1 = ConvGRUBlock(
            self.stage_channels[0],
            self.stage_channels[0],
            dropout=dropout,
            recurrent_dropout=recurrent_dropout,
        )
        self.stage2 = ConvGRUBlock(
            self.stage_channels[1],
            self.stage_channels[1],
            dropout=dropout,
            recurrent_dropout=recurrent_dropout,
        )
        self.stage3 = ConvGRUBlock(
            self.stage_channels[2],
            self.stage_channels[2],
            dropout=dropout,
            recurrent_dropout=recurrent_dropout,
        )

        self.temporal_compress_1 = self._make_temporal_compressor(self.stage_channels[0], factor=2)
        self.temporal_compress_2 = self._make_temporal_compressor(self.stage_channels[1], factor=2)

        decoder_in_channels = sum(self.stage_channels)
        self.decoder = nn.Sequential(
            nn.Conv2d(decoder_in_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            ResidualBlock(64),
            ResidualBlock(64),
        )
        self.latent_projection = nn.Sequential(
            nn.Conv2d(64, latent_feature_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            ResidualBlock(latent_feature_channels),
        )

    def _make_temporal_compressor(self, channels: int, *, factor: int) -> nn.Module:
        if self.temporal_compression == "average":
            return nn.Identity()
        return nn.Conv1d(channels, channels, kernel_size=factor, stride=factor, groups=channels)

    def _compress_temporal(
        self,
        sequence: torch.Tensor,
        compressor: nn.Module,
        *,
        factor: int,
    ) -> torch.Tensor:
        batch_size, steps, channels, height, width = sequence.shape
        if self.temporal_compression == "average":
            return sequence.reshape(
                batch_size, steps // factor, factor, channels, height, width
            ).mean(dim=2)

        reshaped = sequence.permute(0, 3, 4, 2, 1).reshape(
            batch_size * height * width,
            channels,
            steps,
        )
        compressed = compressor(reshaped)
        new_steps = compressed.size(-1)
        return compressed.reshape(batch_size, height, width, channels, new_steps).permute(
            0,
            4,
            3,
            1,
            2,
        )

    def _project_per_timestep(self, sequence: torch.Tensor, projection: nn.Module) -> torch.Tensor:
        batch_size, steps, channels, height, width = sequence.shape
        projected = projection(sequence.reshape(batch_size * steps, channels, height, width))
        return projected.reshape(batch_size, steps, projected.size(1), height, width)

    def forward_features(
        self,
        x_lr: torch.Tensor,
        z_hr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x_lr.ndim != 5:
            raise ValueError(f"Expected x_lr with shape (B, T, C, H, W), got {tuple(x_lr.shape)}")

        batch_size, steps, channels, height, width = x_lr.shape
        x = x_lr.reshape(batch_size * steps, channels, height, width)
        target_hw = z_hr.shape[-2:] if z_hr is not None else (50, 50)
        x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)

        if self.prior_use_hr_topography:
            if z_hr is None:
                raise ValueError("z_hr is required when prior_use_hr_topography=True")
            z_hr_seq = (
                z_hr.unsqueeze(1)
                .expand(-1, steps, -1, -1, -1)
                .reshape(batch_size * steps, z_hr.size(1), z_hr.size(2), z_hr.size(3))
            )
            x = torch.cat([x, z_hr_seq], dim=1)

        x = self.stem(x).reshape(batch_size, steps, -1, *target_hw)
        stage1_inputs = self._project_per_timestep(x, self.stage1_in)
        stage1_seq, stage1_last = self.stage1(stage1_inputs)

        stage2_inputs = self._compress_temporal(stage1_seq, self.temporal_compress_1, factor=2)
        stage2_inputs = self._project_per_timestep(stage2_inputs, self.stage2_in)
        stage2_seq, stage2_last = self.stage2(stage2_inputs)

        stage3_inputs = self._compress_temporal(stage2_seq, self.temporal_compress_2, factor=2)
        stage3_inputs = self._project_per_timestep(stage3_inputs, self.stage3_in)
        _, stage3_last = self.stage3(stage3_inputs)

        fused = torch.cat([stage1_last, stage2_last, stage3_last], dim=1)
        decoded = self.decoder(fused)
        latent_features = self.latent_projection(decoded)
        return F.adaptive_avg_pool2d(latent_features, self.latent_hw)


class GaussianLatentPriorNet(nn.Module):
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
        latent_channels: int = 8,
        latent_hw: tuple[int, int] = (7, 7),
        latent_feature_channels: int = 32,
        dropout: float = 0.15,
        recurrent_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.core = TemporalLatentPriorCore(
            lr_channels=lr_channels,
            prior_use_hr_topography=prior_use_hr_topography,
            hr_topography_channels=hr_topography_channels,
            temporal_window=temporal_window,
            temporal_compression=temporal_compression,
            base_channels=base_channels,
            recurrent_channels=recurrent_channels,
            latent_channels=latent_channels,
            latent_hw=latent_hw,
            latent_feature_channels=latent_feature_channels,
            dropout=dropout,
            recurrent_dropout=recurrent_dropout,
        )
        self.mu_head = nn.Conv2d(latent_feature_channels, latent_channels, kernel_size=1)
        self.logvar_head = nn.Conv2d(latent_feature_channels, latent_channels, kernel_size=1)

    def sample(self, mu_p: torch.Tensor, logvar_p: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar_p)
        eps = torch.randn_like(std)
        return mu_p + eps * std

    def forward(
        self,
        x_lr: torch.Tensor,
        z_hr: torch.Tensor | None = None,
        *,
        sample_prior: bool = True,
    ) -> dict[str, torch.Tensor]:
        features = self.core.forward_features(x_lr, z_hr=z_hr)
        mu_p = self.mu_head(features)
        logvar_p = torch.clamp(self.logvar_head(features), min=-10.0, max=10.0)
        z_p = self.sample(mu_p, logvar_p) if sample_prior else mu_p
        return {
            "mu_p": mu_p,
            "logvar_p": logvar_p,
            "z_p": z_p,
        }
