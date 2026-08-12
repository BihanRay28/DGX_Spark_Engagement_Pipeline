"""Masked SECA fusion for the DAiSEE-native crop architecture.

SECA is the per-frame cross-view stage that follows
:class:`~src.models.token_encoder.CropTokenEncoder`.  For each synchronized
frame, it receives the active crop tokens in canonical view order and applies
the architecture's sequence of operations::

    masked cross-view self-attention
    -> Add & LayerNorm
    -> feed-forward network
    -> Add & LayerNorm
    -> masked learned attention pooling

The result is one 128-D fused frame vector.  Missing face or eye tokens are
masked as attention keys and excluded from the pooling operation.  The global
token is required to be valid for every frame, which guarantees a stable
fallback when every localized crop is unavailable.

This module is deliberately *not* used by A1.  A1 is the global-only ablation
and must bypass SECA exactly; SECA is only valid for A2 (global + face) and A3
(global + face + eyes).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor, nn

from .token_encoder import TokenEncoderOutput, VIEW_ORDER


_SUPPORTED_TOKEN_DTYPES: Final[tuple[torch.dtype, ...]] = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
)
_SUPPORTED_VIEW_SETS: Final[tuple[tuple[str, ...], ...]] = (
    ("global", "face"),
    VIEW_ORDER,
)


@dataclass(frozen=True)
class SECAOutput:
    """Typed result of per-frame masked cross-view fusion.

    Attributes:
        fused_frames: One fused token per input frame, shape ``[B, T, D]``.
        pooling_weights: Learned view-pooling probabilities with shape
            ``[B, T, V]``. Invalid localized views are exactly zero.
        view_mask: The original active-view validity mask ``[B, T, V]``.
        view_names: Canonical names aligned with dimension ``V``.
        cross_view_attention: Optional per-head self-attention weights with
            shape ``[B, T, H, V, V]``. This is returned only when
            ``return_attention=True`` because the normal training path does
            not need it.
    """

    fused_frames: Tensor
    pooling_weights: Tensor
    view_mask: Tensor
    view_names: tuple[str, ...]
    cross_view_attention: Tensor | None


class MaskedSECA(nn.Module):
    """Fuse A2/A3 crop tokens through masked cross-view self-attention.

    Input contract
    --------------
    The input must be the :class:`TokenEncoderOutput` returned by the shared
    crop token encoder.  Its fields are validated explicitly:

    - ``tokens``: ``float32``, ``float16``, or ``bfloat16`` ``[B, T, V, D]``
    - ``view_mask``: ``bool [B, T, V]``
    - ``view_names``: exactly ``('global', 'face')`` or
      ``('global', 'face', 'eyes')``

    ``D`` is normally 128.  The global mask must be true for every frame;
    global images are the crop architecture's always-available fallback.
    """

    DEFAULT_TOKEN_DIM: Final[int] = 128
    DEFAULT_NUM_HEADS: Final[int] = 4
    DEFAULT_DROPOUT: Final[float] = 0.1

    def __init__(
        self,
        *,
        token_dim: int = DEFAULT_TOKEN_DIM,
        num_heads: int = DEFAULT_NUM_HEADS,
        ffn_hidden_dim: int | None = None,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        """Create the cross-view fusion block.

        Args:
            token_dim: Width of every input and fused token.  The crop
                architecture uses 128.
            num_heads: Number of attention heads.  The architecture uses 4,
                and it must divide ``token_dim`` exactly.
            ffn_hidden_dim: Hidden width of the token-wise FFN.  When omitted,
                use the standard ``4 * token_dim`` expansion.
            dropout: Dropout applied inside attention and both residual paths.
                It is automatically inactive in ``eval()`` mode.
        """
        super().__init__()
        self.token_dim = self._require_positive_int("token_dim", token_dim)
        self.num_heads = self._require_positive_int("num_heads", num_heads)
        if self.token_dim % self.num_heads != 0:
            raise ValueError(
                "token_dim must be divisible by num_heads for multi-head attention; "
                f"received token_dim={self.token_dim}, num_heads={self.num_heads}."
            )

        if ffn_hidden_dim is None:
            ffn_hidden_dim = self.token_dim * 4
        self.ffn_hidden_dim = self._require_positive_int("ffn_hidden_dim", ffn_hidden_dim)
        self.dropout = self._require_dropout(dropout)

        self.cross_view_attention = nn.MultiheadAttention(
            embed_dim=self.token_dim,
            num_heads=self.num_heads,
            dropout=self.dropout,
            batch_first=True,
        )
        self.attention_residual_dropout = nn.Dropout(self.dropout)
        self.attention_norm = nn.LayerNorm(self.token_dim)

        self.ffn_in = nn.Linear(self.token_dim, self.ffn_hidden_dim)
        self.ffn_activation = nn.GELU()
        self.ffn_dropout = nn.Dropout(self.dropout)
        self.ffn_out = nn.Linear(self.ffn_hidden_dim, self.token_dim)
        self.ffn_residual_dropout = nn.Dropout(self.dropout)
        self.ffn_norm = nn.LayerNorm(self.token_dim)

        # Learned masked attention pooling reduces V contextualized view tokens
        # to one fused frame representation without changing token width.
        self.pooling_score = nn.Linear(self.token_dim, 1)

    @staticmethod
    def _require_positive_int(name: str, value: int) -> int:
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        return value

    @staticmethod
    def _require_dropout(value: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"dropout must be a float in [0, 1), got {value!r}.")
        dropout = float(value)
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}.")
        return dropout

    def _validate_input(self, token_output: TokenEncoderOutput) -> tuple[int, int, int]:
        """Validate every module boundary before invoking attention kernels."""
        if not isinstance(token_output, TokenEncoderOutput):
            raise TypeError(
                "MaskedSECA expects a TokenEncoderOutput from CropTokenEncoder, not raw "
                "tensors. This keeps tokens, masks, and view order aligned."
            )

        tokens = token_output.tokens
        view_mask = token_output.view_mask
        view_names = token_output.view_names
        if not isinstance(tokens, Tensor):
            raise TypeError("TokenEncoderOutput.tokens must be a torch.Tensor.")
        if tokens.ndim != 4:
            raise ValueError(
                "MaskedSECA expects tokens with shape [B, T, V, D], received "
                f"{tuple(tokens.shape)}."
            )
        if any(size <= 0 for size in tokens.shape[:3]):
            raise ValueError(
                "MaskedSECA requires positive B, T, and V dimensions; received "
                f"{tuple(tokens.shape)}."
            )
        if tokens.shape[3] != self.token_dim:
            raise ValueError(
                f"MaskedSECA received token_dim={tokens.shape[3]}, expected {self.token_dim}."
            )
        if tokens.dtype not in _SUPPORTED_TOKEN_DTYPES:
            allowed = ", ".join(str(dtype) for dtype in _SUPPORTED_TOKEN_DTYPES)
            raise TypeError(
                "MaskedSECA tokens must use an AMP-compatible floating dtype "
                f"({allowed}), received {tokens.dtype}."
            )

        if not isinstance(view_mask, Tensor):
            raise TypeError("TokenEncoderOutput.view_mask must be a torch.bool tensor.")
        if view_mask.ndim != 3:
            raise ValueError(
                "MaskedSECA expects view_mask with shape [B, T, V], received "
                f"{tuple(view_mask.shape)}."
            )
        if view_mask.shape != tokens.shape[:3]:
            raise ValueError(
                "view_mask must align exactly with tokens [B, T, V]; received "
                f"mask={tuple(view_mask.shape)}, tokens={tuple(tokens.shape)}."
            )
        if view_mask.dtype != torch.bool:
            raise TypeError(
                "MaskedSECA view_mask must be torch.bool; received "
                f"{view_mask.dtype}. Do not pass integer or floating masks."
            )

        if not isinstance(view_names, tuple) or any(
            not isinstance(view_name, str) for view_name in view_names
        ):
            raise TypeError("TokenEncoderOutput.view_names must be a tuple of strings.")
        if len(view_names) != tokens.shape[2]:
            raise ValueError(
                "view_names must contain one name for every token-view position; received "
                f"{view_names} for V={tokens.shape[2]}."
            )
        if view_names == ("global",):
            raise ValueError(
                "A1 uses only the global view and must bypass MaskedSECA exactly; "
                "do not call this module for ('global',)."
            )
        if view_names not in _SUPPORTED_VIEW_SETS:
            raise ValueError(
                "MaskedSECA supports only canonical A2/A3 view orders "
                f"{_SUPPORTED_VIEW_SETS}, received {view_names}."
            )

        expected_device = self.cross_view_attention.in_proj_weight.device
        if tokens.device != expected_device:
            raise RuntimeError(
                "MaskedSECA device mismatch: tokens are on "
                f"{tokens.device}, but the module is on {expected_device}."
            )
        if view_mask.device != expected_device:
            raise RuntimeError(
                "MaskedSECA device mismatch: view_mask is on "
                f"{view_mask.device}, but the module is on {expected_device}."
            )

        # The architecture defines global as the always-valid fallback.  This
        # check prevents an all-masked MHA row from producing NaNs later.
        if not bool(view_mask[..., 0].all()):
            invalid_global_count = int((~view_mask[..., 0]).sum().item())
            raise ValueError(
                "MaskedSECA requires the global view to be valid for every frame; "
                f"found {invalid_global_count} invalid global token(s)."
            )

        return int(tokens.shape[0]), int(tokens.shape[1]), int(tokens.shape[2])

    def forward(
        self,
        token_output: TokenEncoderOutput,
        *,
        return_attention: bool = False,
    ) -> SECAOutput:
        """Fuse active crop tokens independently at every time step.

        ``return_attention=False`` is the normal training path and enables the
        efficient attention kernel without materializing per-head weights.
        Set it to ``True`` only for evaluation or interpretability analysis.
        """
        if not isinstance(return_attention, bool):
            raise TypeError(
                f"return_attention must be bool, received {type(return_attention).__name__}."
            )
        batch_size, num_frames, num_views = self._validate_input(token_output)
        tokens = token_output.tokens
        view_mask = token_output.view_mask

        # TokenEncoder can emit BF16/FP16 inside AMP.  Cast only at this learned
        # layer boundary so direct, non-autocast calls never hit an MHA dtype
        # mismatch with the module parameters.
        attention_input = tokens.to(dtype=self.cross_view_attention.in_proj_weight.dtype)
        flat_tokens = attention_input.reshape(batch_size * num_frames, num_views, self.token_dim)
        flat_mask = view_mask.reshape(batch_size * num_frames, num_views)

        # PyTorch uses True to mean "ignore this key".  Invalid face/eye views
        # are therefore excluded from every query's attention distribution.
        key_padding_mask = ~flat_mask
        if return_attention:
            attention_output, attention_weights = self.cross_view_attention(
                flat_tokens,
                flat_tokens,
                flat_tokens,
                key_padding_mask=key_padding_mask,
                need_weights=True,
                average_attn_weights=False,
            )
            if attention_weights is None:
                raise RuntimeError("MaskedSECA requested attention weights but MHA returned None.")
        else:
            attention_output, _ = self.cross_view_attention(
                flat_tokens,
                flat_tokens,
                flat_tokens,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            attention_weights = None

        post_attention = self.attention_norm(
            flat_tokens + self.attention_residual_dropout(attention_output)
        )
        ffn_output = self.ffn_out(self.ffn_dropout(self.ffn_activation(self.ffn_in(post_attention))))
        contextualized_views = self.ffn_norm(
            post_attention + self.ffn_residual_dropout(ffn_output)
        )

        pooling_logits = self.pooling_score(contextualized_views).squeeze(-1)
        pooling_logits = pooling_logits.masked_fill(~flat_mask, float("-inf"))
        pooling_weights = torch.softmax(pooling_logits, dim=-1)
        fused_frames = torch.sum(pooling_weights.unsqueeze(-1) * contextualized_views, dim=1)

        reshaped_attention: Tensor | None = None
        if attention_weights is not None:
            reshaped_attention = attention_weights.reshape(
                batch_size,
                num_frames,
                self.num_heads,
                num_views,
                num_views,
            )

        return SECAOutput(
            fused_frames=fused_frames.reshape(batch_size, num_frames, self.token_dim),
            pooling_weights=pooling_weights.reshape(batch_size, num_frames, num_views),
            view_mask=view_mask,
            view_names=token_output.view_names,
            cross_view_attention=reshaped_attention,
        )

    def extra_repr(self) -> str:
        return (
            f"token_dim={self.token_dim}, num_heads={self.num_heads}, "
            f"ffn_hidden_dim={self.ffn_hidden_dim}, dropout={self.dropout}"
        )


__all__ = ["MaskedSECA", "SECAOutput"]
