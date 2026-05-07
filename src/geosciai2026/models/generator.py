from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .blocks import ResidualBlock


class ConditionalGenerator(nn.Module):
    def __init__(
        self,
        *,
        lr_channels: int = 8,
        hr_topography_channels: int = 1,
        noise_channels: int = 4,
        base_channels: int = 48,
        lr_blocks: int = 4,
        hr_blocks: int = 4,
        output_mode: str = "rain",
        amount_log_max: float = 6.0,
    ) -> None:
        super().__init__()
        if output_mode not in {"rain", "occurrence_amount"}:
            raise ValueError(f"Unsupported output_mode: {output_mode}")

        self.noise_channels = noise_channels
        self.output_mode = output_mode
        self.amount_log_max = float(amount_log_max)
        self.output_activation = nn.Softplus()

        self.stem = nn.Conv2d(lr_channels + noise_channels, base_channels, kernel_size=3, padding=1)
        self.lr_trunk = nn.Sequential(*[ResidualBlock(base_channels) for _ in range(lr_blocks)])
        self.hr_fuse = nn.Sequential(
            nn.Conv2d(
                base_channels + hr_topography_channels, base_channels, kernel_size=3, padding=1
            ),
            nn.ReLU(inplace=True),
        )
        self.hr_trunk = nn.Sequential(*[ResidualBlock(base_channels) for _ in range(hr_blocks)])

        if self.output_mode == "occurrence_amount":
            self.occurrence_head = nn.Conv2d(base_channels, 1, kernel_size=1)
            self.amount_head = nn.Conv2d(base_channels, 1, kernel_size=1)
        else:
            self.head = nn.Conv2d(base_channels, 1, kernel_size=1)

    def forward(
        self,
        x_lr: torch.Tensor,
        z_hr: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor] | torch.Tensor:
        if self.noise_channels > 0:
            if noise is None:
                noise = torch.zeros(
                    x_lr.size(0),
                    self.noise_channels,
                    x_lr.size(2),
                    x_lr.size(3),
                    device=x_lr.device,
                    dtype=x_lr.dtype,
                )
            x = torch.cat([x_lr, noise], dim=1)
        else:
            x = x_lr

        x = self.stem(x)
        x = self.lr_trunk(x)
        x = F.interpolate(x, size=z_hr.shape[-2:], mode="bilinear", align_corners=False)
        x = self.hr_fuse(torch.cat([x, z_hr], dim=1))
        x = self.hr_trunk(x)

        if self.output_mode == "occurrence_amount":
            occurrence_logits = self.occurrence_head(x)
            occurrence_prob = torch.sigmoid(occurrence_logits)
            amount_log = self.output_activation(self.amount_head(x))
            amount_log = torch.clamp(amount_log, min=0.0, max=self.amount_log_max)
            amount_raw = torch.expm1(amount_log)
            rain_final = occurrence_prob * amount_raw
            return {
                "occurrence_logits": occurrence_logits,
                "occ_prob": occurrence_prob,
                "amount_log": amount_log,
                "amount_raw": amount_raw,
                "rain": rain_final,
            }

        x = self.head(x)
        return self.output_activation(x)
