from __future__ import annotations

import torch
from torch import nn


class PrecipDecoderHeads(nn.Module):
    def __init__(self, in_channels: int, *, amount_log_max: float = 6.0) -> None:
        super().__init__()
        self.amount_log_max = float(amount_log_max)
        self.occurrence_head = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.amount_head = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.amount_activation = nn.Softplus()

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        occurrence_logits = self.occurrence_head(features)
        occ_prob = torch.sigmoid(occurrence_logits)
        amount_log = self.amount_activation(self.amount_head(features))
        amount_log = torch.clamp(amount_log, min=0.0, max=self.amount_log_max)
        amount_raw = torch.expm1(amount_log)
        rain_recon = occ_prob * amount_raw
        return {
            "occurrence_logits": occurrence_logits,
            "occ_prob": occ_prob,
            "amount_log": amount_log,
            "amount_raw": amount_raw,
            "rain_recon": rain_recon,
        }
