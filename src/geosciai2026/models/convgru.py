from __future__ import annotations

import torch
from torch import nn


class ConvGRUCell(nn.Module):
    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        *,
        kernel_size: int = 3,
        bias: bool = True,
        dropout: float = 0.0,
        recurrent_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.hidden_channels = hidden_channels
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.recurrent_dropout = (
            nn.Dropout2d(recurrent_dropout) if recurrent_dropout > 0 else nn.Identity()
        )
        self.gates = nn.Conv2d(
            input_channels + hidden_channels,
            hidden_channels * 2,
            kernel_size=kernel_size,
            padding=padding,
            bias=bias,
        )
        self.candidate = nn.Conv2d(
            input_channels + hidden_channels,
            hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=bias,
        )

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor | None = None) -> torch.Tensor:
        if h_prev is None:
            h_prev = torch.zeros(
                x.size(0),
                self.hidden_channels,
                x.size(2),
                x.size(3),
                device=x.device,
                dtype=x.dtype,
            )

        x_in = self.dropout(x)
        h_in = self.recurrent_dropout(h_prev)
        combined = torch.cat([x_in, h_in], dim=1)
        reset_gate, update_gate = self.gates(combined).chunk(2, dim=1)
        reset_gate = torch.sigmoid(reset_gate)
        update_gate = torch.sigmoid(update_gate)

        candidate_input = torch.cat([x_in, reset_gate * h_in], dim=1)
        candidate = torch.tanh(self.candidate(candidate_input))
        return (1.0 - update_gate) * h_prev + update_gate * candidate


class ConvGRUBlock(nn.Module):
    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        *,
        kernel_size: int = 3,
        dropout: float = 0.0,
        recurrent_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.cell = ConvGRUCell(
            input_channels,
            hidden_channels,
            kernel_size=kernel_size,
            dropout=dropout,
            recurrent_dropout=recurrent_dropout,
        )

    def forward(self, sequence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = None
        outputs: list[torch.Tensor] = []
        for timestep in range(sequence.size(1)):
            hidden = self.cell(sequence[:, timestep], hidden)
            outputs.append(hidden)
        stacked = torch.stack(outputs, dim=1)
        return stacked, hidden
