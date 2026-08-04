"""Visual/view/ROI/temporal token encoding and SECA cross-view fusion."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn

try:
    from .config import VIEWS
except ImportError:
    from config import VIEWS


class ViewTokenEncoder(nn.Module):
    """Build z(t,r) = LN(visual + view ID + ROI MLP + temporal position)."""

    def __init__(self, visual_dim: int = 1024, token_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.token_dim = token_dim
        self.visual_projection = nn.ModuleDict(
            {view: nn.Linear(visual_dim, token_dim) for view in VIEWS}
        )
        self.view_embedding = nn.Embedding(len(VIEWS), token_dim)
        self.roi_projection = nn.Sequential(
            nn.Linear(7, token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, token_dim),
        )
        self.norms = nn.ModuleDict({view: nn.LayerNorm(token_dim) for view in VIEWS})
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        visual_features: Dict[str, torch.Tensor],
        roi_geometry: torch.Tensor,
        temporal_position: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            visual_features: each [B,T,1024]
            roi_geometry: [B,T,3,7]
            temporal_position: [B,T,128]
        Returns:
            tokens: [B,T,3,128]
        """
        encoded = []
        for view_index, view in enumerate(VIEWS):
            visual = self.visual_projection[view](visual_features[view])
            view_id = self.view_embedding.weight[view_index].view(1, 1, -1)
            roi = self.roi_projection(roi_geometry[:, :, view_index, :])
            token = self.norms[view](visual + view_id + roi + temporal_position)
            encoded.append(self.dropout(token))
        return torch.stack(encoded, dim=2)


class SECABlock(nn.Module):
    """Pre-norm cross-view self-attention for the three tokens of one frame."""

    def __init__(self, token_dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(token_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(token_dim)
        self.ffn = nn.Sequential(
            nn.Linear(token_dim, token_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim * 4, token_dim),
            nn.Dropout(dropout),
        )

    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        normalized = self.attention_norm(tokens)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=~valid_mask,
            need_weights=False,
        )
        tokens = tokens + self.attention_dropout(attended)
        tokens = tokens + self.ffn(self.ffn_norm(tokens))
        return tokens.masked_fill(~valid_mask.unsqueeze(-1), 0.0)


class SECAViewFusion(nn.Module):
    """SECA interaction followed by masked learned fusion into one frame token."""

    def __init__(self, token_dim: int = 128, heads: int = 4, layers: int = 1, dropout: float = 0.2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [SECABlock(token_dim, heads, dropout) for _ in range(layers)]
        )
        self.view_score = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim // 2),
            nn.Tanh(),
            nn.Linear(token_dim // 2, 1),
        )
        self.output_norm = nn.LayerNorm(token_dim)

    def forward(
        self, tokens: torch.Tensor, view_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            tokens: [B,T,3,D]
            view_mask: [B,T,3], with the global branch valid
        Returns:
            fused sequence [B,T,D], SECA view weights [B,T,3]
        """
        batch, time, views, dimension = tokens.shape
        flattened = tokens.reshape(batch * time, views, dimension)
        valid = view_mask.reshape(batch * time, views).bool().clone()
        valid[:, 0] = True
        for block in self.blocks:
            flattened = block(flattened, valid)

        scores = self.view_score(flattened).squeeze(-1)
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        fused = torch.sum(flattened * weights.unsqueeze(-1), dim=1)
        return (
            self.output_norm(fused).reshape(batch, time, dimension),
            weights.reshape(batch, time, views),
        )

