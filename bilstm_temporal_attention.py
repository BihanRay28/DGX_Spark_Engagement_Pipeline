"""Two-layer bidirectional LSTM and clip-level temporal attention pooling."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import nn


class TemporalAttentionPooling(nn.Module):
    def __init__(self, input_dim: int, attention_dim: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, attention_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(attention_dim, 1),
        )

    def forward(self, sequence: torch.Tensor, frame_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.score(sequence).squeeze(-1)
        valid = frame_mask.bool().clone()
        valid[:, 0] = True
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1)
        clip_vector = torch.sum(sequence * weights.unsqueeze(-1), dim=1)
        return clip_vector, weights


class BiLSTMTemporalAttention(nn.Module):
    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 128,
        layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if layers != 2:
            raise ValueError("This architecture requires exactly two vertically stacked BiLSTM layers")
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=layers,
            dropout=dropout,
            bidirectional=True,
            batch_first=True,
        )
        self.output_norm = nn.LayerNorm(hidden_dim * 2)
        self.pool = TemporalAttentionPooling(hidden_dim * 2, hidden_dim, dropout)
        self.output_dim = hidden_dim * 2

    def forward(self, sequence: torch.Tensor, frame_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        temporal, _ = self.bilstm(sequence)
        temporal = self.output_norm(temporal)
        return self.pool(temporal, frame_mask)

