from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .blocks import ConvDownBlock


class ConditionalCritic(nn.Module):
    def __init__(
        self,
        *,
        lr_channels: int = 8,
        hr_topography_channels: int = 1,
        candidate_occurrence_channels: int = 0,
        widths: tuple[int, int, int, int] = (32, 64, 128, 128),
    ) -> None:
        super().__init__()
        self.candidate_occurrence_channels = int(candidate_occurrence_channels)
        in_channels = 1 + lr_channels + hr_topography_channels + self.candidate_occurrence_channels
        blocks: list[nn.Module] = []
        current = in_channels
        for width in widths:
            blocks.append(ConvDownBlock(current, width))
            current = width
        self.tower = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(current, 64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        candidate_rain: torch.Tensor,
        x_lr: torch.Tensor,
        z_hr: torch.Tensor,
        candidate_occ_prob: torch.Tensor | None = None,
    ) -> torch.Tensor:
        lr_upsampled = F.interpolate(
            x_lr, size=z_hr.shape[-2:], mode="bilinear", align_corners=False
        )
        parts = [candidate_rain, lr_upsampled, z_hr]
        if self.candidate_occurrence_channels > 0:
            if candidate_occ_prob is None:
                raise ValueError(
                    "candidate_occ_prob is required when candidate_occurrence_channels > 0"
                )
            parts.append(candidate_occ_prob)
        x = torch.cat(parts, dim=1)
        return self.head(self.tower(x))
