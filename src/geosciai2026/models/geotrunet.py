from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .blocks import ResidualBlock
from .convgru import ConvGRUBlock


class GeoTRUNET(nn.Module):
    def __init__(
        self,
        *,
        lr_channels: int,
        hr_topography_channels: int = 1,
        temporal_window: int = 8,
        temporal_compression: str = "average",
        base_channels: int = 32,
        recurrent_channels: tuple[int, int, int] = (32, 64, 64),
        dropout: float = 0.15,
        recurrent_dropout: float = 0.0,
        amount_log_max: float = 6.0,
    ) -> None:
        super().__init__()
        if temporal_window != 8:
            raise ValueError("GeoTRUNET-v1 is currently implemented for temporal_window=8")
        if temporal_compression not in {"average", "learned_conv1d"}:
            raise ValueError(f"Unsupported temporal_compression: {temporal_compression}")
        if len(recurrent_channels) != 3:
            raise ValueError("recurrent_channels must contain exactly three stage widths")

        self.noise_channels = 0
        self.temporal_window = temporal_window
        self.temporal_compression = temporal_compression
        self.amount_log_max = float(amount_log_max)
        self.stage_channels = tuple(int(ch) for ch in recurrent_channels)

        self.stem = nn.Sequential(
            nn.Conv2d(
                lr_channels + hr_topography_channels, base_channels, kernel_size=3, padding=1
            ),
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
        self.occurrence_head = nn.Conv2d(64, 1, kernel_size=1)
        self.amount_head = nn.Conv2d(64, 1, kernel_size=1)
        self.amount_activation = nn.Softplus()

    def _make_temporal_compressor(self, channels: int, *, factor: int) -> nn.Module:
        if self.temporal_compression == "average":
            return nn.Identity()
        return nn.Conv1d(channels, channels, kernel_size=factor, stride=factor, groups=channels)

    def _compress_temporal(
        self, sequence: torch.Tensor, compressor: nn.Module, *, factor: int
    ) -> torch.Tensor:
        batch_size, steps, channels, height, width = sequence.shape
        if self.temporal_compression == "average":
            return sequence.reshape(
                batch_size, steps // factor, factor, channels, height, width
            ).mean(dim=2)

        reshaped = sequence.permute(0, 3, 4, 2, 1).reshape(
            batch_size * height * width, channels, steps
        )
        compressed = compressor(reshaped)
        new_steps = compressed.size(-1)
        return compressed.reshape(batch_size, height, width, channels, new_steps).permute(
            0, 4, 3, 1, 2
        )

    def _project_per_timestep(self, sequence: torch.Tensor, projection: nn.Module) -> torch.Tensor:
        batch_size, steps, channels, height, width = sequence.shape
        projected = projection(sequence.reshape(batch_size * steps, channels, height, width))
        return projected.reshape(batch_size, steps, projected.size(1), height, width)

    def forward(
        self,
        x_lr: torch.Tensor,
        z_hr: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del noise
        if x_lr.ndim != 5:
            raise ValueError(f"Expected x_lr with shape (B, T, C, H, W), got {tuple(x_lr.shape)}")

        batch_size, steps, channels, height, width = x_lr.shape
        x = x_lr.reshape(batch_size * steps, channels, height, width)
        x = F.interpolate(x, size=z_hr.shape[-2:], mode="bilinear", align_corners=False)
        z_hr_seq = (
            z_hr.unsqueeze(1)
            .expand(-1, steps, -1, -1, -1)
            .reshape(batch_size * steps, z_hr.size(1), z_hr.size(2), z_hr.size(3))
        )
        x = torch.cat([x, z_hr_seq], dim=1)
        x = self.stem(x).reshape(batch_size, steps, -1, z_hr.size(2), z_hr.size(3))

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
        occurrence_logits = self.occurrence_head(decoded)
        occ_prob = torch.sigmoid(occurrence_logits)
        amount_log = self.amount_activation(self.amount_head(decoded))
        amount_log = torch.clamp(amount_log, min=0.0, max=self.amount_log_max)
        amount_raw = torch.expm1(amount_log)
        rain = occ_prob * amount_raw
        return {
            "occurrence_logits": occurrence_logits,
            "occ_prob": occ_prob,
            "amount_log": amount_log,
            "amount_raw": amount_raw,
            "rain": rain,
        }
