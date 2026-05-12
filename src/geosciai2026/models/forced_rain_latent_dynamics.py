from __future__ import annotations

import torch
from torch import nn

from .convgru import ConvGRUBlock


class ForcedConvGRURainLatentDynamics(nn.Module):
    """ConvGRU dynamics model forced by LR meteorology and optional rain-latent history."""

    def __init__(
        self,
        *,
        met_channels: int,
        latent_channels: int = 1,
        hidden_channels: int = 32,
        kernel_size: int = 3,
        dropout: float = 0.05,
        recurrent_dropout: float = 0.0,
        include_rain_history: bool = True,
        prediction_mode: str = "residual",
    ) -> None:
        super().__init__()
        self.met_channels = int(met_channels)
        self.latent_channels = int(latent_channels)
        self.include_rain_history = bool(include_rain_history)
        self.prediction_mode = str(prediction_mode).lower()
        if self.prediction_mode not in {"residual", "direct"}:
            raise ValueError(f"Unknown prediction mode: {prediction_mode}")
        input_channels = self.met_channels
        if self.include_rain_history:
            input_channels += self.latent_channels
        self.block = ConvGRUBlock(
            input_channels,
            int(hidden_channels),
            kernel_size=int(kernel_size),
            dropout=float(dropout),
            recurrent_dropout=float(recurrent_dropout),
        )
        self.head = nn.Sequential(
            nn.Conv2d(int(hidden_channels), int(hidden_channels), kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(int(hidden_channels), self.latent_channels, kernel_size=1),
        )

    def forward(
        self,
        met_history: torch.Tensor,
        rain_history: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if met_history.ndim != 5:
            raise ValueError(
                f"Expected met_history shape (B, H, C, Y, X), got {tuple(met_history.shape)}"
            )
        if self.include_rain_history:
            if rain_history is None:
                raise ValueError("rain_history is required when include_rain_history=True")
            if rain_history.ndim != 5:
                raise ValueError(
                    f"Expected rain_history shape (B, H, C, Y, X), got {tuple(rain_history.shape)}"
                )
            sequence = torch.cat([met_history, rain_history], dim=2)
            last_latent = rain_history[:, -1]
        else:
            sequence = met_history
            last_latent = None

        _, hidden = self.block(sequence)
        delta_or_direct = self.head(hidden)
        if self.prediction_mode == "direct" or last_latent is None:
            return delta_or_direct
        return last_latent + delta_or_direct


def build_forced_rain_latent_dynamics_model(config: dict[str, object]) -> nn.Module:
    model_cfg = config["model"]
    variant = str(model_cfg.get("variant", "forced_convgru")).lower()
    if variant not in {"forced_convgru", "met_only"}:
        raise ValueError(f"Unknown forced rain latent dynamics variant: {variant}")
    include_rain_history = bool(model_cfg.get("include_rain_history", variant != "met_only"))
    return ForcedConvGRURainLatentDynamics(
        met_channels=int(model_cfg["met_channels_per_step"]),
        latent_channels=int(model_cfg.get("latent_channels", 1)),
        hidden_channels=int(model_cfg.get("hidden_channels", 32)),
        kernel_size=int(model_cfg.get("kernel_size", 3)),
        dropout=float(model_cfg.get("dropout", 0.05)),
        recurrent_dropout=float(model_cfg.get("recurrent_dropout", 0.0)),
        include_rain_history=include_rain_history,
        prediction_mode=str(model_cfg.get("prediction_mode", "residual")),
    )
