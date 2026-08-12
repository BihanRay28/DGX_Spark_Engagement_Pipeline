"""Masked temporal-attention pooling shared by the baseline and crop ablations.

This is the clip-level pooling stage in the DAiSEE crop architecture.  It is
deliberately separate from SECA: SECA selects *views within one frame*, whereas
this module selects *frames within one clip*.

The same implementation supports both temporal paths in the project::

    b1:  DenseNet frame features [B, T, 1024] -> temporal attention -> [B, 1024]
    a1/a2/a3:
         BiLSTMOutput.contextualized_frames [B, T, 256]
         -> temporal attention -> [B, 256]

The caller chooses the representation width explicitly through ``input_dim``;
the module never guesses whether it received baseline or BiLSTM features.  A
boolean right-padded temporal mask guarantees that padding gets exactly zero
attention weight and cannot affect the clip representation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor, nn

from .bilstm import BiLSTMOutput


_SUPPORTED_SEQUENCE_DTYPES: Final[tuple[torch.dtype, ...]] = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
)


@dataclass(frozen=True)
class TemporalAttentionOutput:
    """Clip representation and frame-level temporal-attention weights.

    Attributes:
        clip_features: Attention-pooled clip representation with shape
            ``[B, D]``, where ``D`` is the pooler's configured ``input_dim``.
        attention_weights: One temporal probability per frame, shape ``[B, T]``.
            Valid frames sum to one for each clip; right-padded frames are
            exactly zero.
        sequence_mask: Boolean validity mask, shape ``[B, T]``.  ``True`` is
            a real frame and ``False`` is right-side padding.
    """

    clip_features: Tensor
    attention_weights: Tensor
    sequence_mask: Tensor


class TemporalAttentionPooler(nn.Module):
    """Pool an ordered frame sequence into one learned clip representation.

    The score for frame ``t`` is additive temporal attention::

        s_t = w^T tanh(W H_t + b) + c
        beta_t = masked_softmax(s_t)
        h_clip = sum_t beta_t H_t

    ``H_t`` may be either direct baseline features or contextualized BiLSTM
    features.  ``input_dim`` distinguishes the two cases explicitly:

    - baseline ``b1``: ``TemporalAttentionPooler(input_dim=1024)``;
    - crop ablations ``a1/a2/a3``: ``TemporalAttentionPooler(input_dim=256)``.

    Input contract
    --------------
    The first argument is one of:

    - A floating ``torch.Tensor`` with shape ``[B, T, input_dim]``.  This is
      the baseline path and may receive an optional ``sequence_mask``.
    - A :class:`~src.models.bilstm.BiLSTMOutput`.  This is the A1/A2/A3 path;
      its temporal mask and lengths are reused, so a second mask is rejected.

    Accepted sequence dtypes are ``float32``, ``float16``, and ``bfloat16``.
    A direct non-autocast call with a low-precision input is converted only at
    the learned-layer boundary to this module's parameter dtype, avoiding a
    low-level mixed-dtype Linear error.  Raw images, labels, and view masks do
    not belong in this module.
    """

    DEFAULT_INPUT_DIM: Final[int] = 256
    DEFAULT_ATTENTION_HIDDEN_DIM: Final[int] = 128
    DEFAULT_DROPOUT: Final[float] = 0.10

    def __init__(
        self,
        *,
        input_dim: int = DEFAULT_INPUT_DIM,
        attention_hidden_dim: int = DEFAULT_ATTENTION_HIDDEN_DIM,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        """Create a learned, masked temporal-attention pooling layer.

        Args:
            input_dim: Width of each incoming frame representation.  Use 1024
                for direct DenseNet baseline features and 256 for the BiLSTM
                output used by A1, A2, and A3.
            attention_hidden_dim: Hidden width used only to score the frames.
                It does not change the width of ``clip_features``.
            dropout: Dropout applied to the attention-scoring hidden state in
                training mode.  It is inactive during validation and testing.
        """
        super().__init__()
        self.input_dim = self._require_positive_int("input_dim", input_dim)
        self.attention_hidden_dim = self._require_positive_int(
            "attention_hidden_dim", attention_hidden_dim
        )
        self.dropout = self._require_dropout(dropout)

        self.score_projection = nn.Linear(self.input_dim, self.attention_hidden_dim)
        self.score_activation = nn.Tanh()
        self.score_dropout = nn.Dropout(self.dropout)
        self.score_output = nn.Linear(self.attention_hidden_dim, 1)

    @staticmethod
    def _require_positive_int(name: str, value: int) -> int:
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        return value

    @staticmethod
    def _require_dropout(value: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"dropout must be a float in [0, 1), got {value!r}.")
        validated = float(value)
        if not 0.0 <= validated < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {validated}.")
        return validated

    def _validate_frame_sequence(self, frame_sequence: Tensor) -> tuple[int, int]:
        """Validate a temporal feature tensor before scoring its frames."""
        if not isinstance(frame_sequence, Tensor):
            raise TypeError(
                "TemporalAttentionPooler expects a torch.Tensor with shape "
                f"[B, T, {self.input_dim}] for the direct sequence path."
            )
        if frame_sequence.ndim != 3:
            raise ValueError(
                "TemporalAttentionPooler expects frame_sequence with shape "
                f"[B, T, {self.input_dim}], received {tuple(frame_sequence.shape)}."
            )
        if frame_sequence.shape[0] <= 0 or frame_sequence.shape[1] <= 0:
            raise ValueError(
                "TemporalAttentionPooler requires positive B and T dimensions, "
                f"received {tuple(frame_sequence.shape)}."
            )
        if frame_sequence.shape[2] != self.input_dim:
            raise ValueError(
                "TemporalAttentionPooler received frame feature width "
                f"{frame_sequence.shape[2]}, expected {self.input_dim}."
            )
        if frame_sequence.dtype not in _SUPPORTED_SEQUENCE_DTYPES:
            allowed = ", ".join(str(dtype) for dtype in _SUPPORTED_SEQUENCE_DTYPES)
            raise TypeError(
                "TemporalAttentionPooler expects AMP-compatible floating frame "
                f"features ({allowed}), received {frame_sequence.dtype}."
            )

        expected_device = self.score_projection.weight.device
        if frame_sequence.device != expected_device:
            raise RuntimeError(
                "TemporalAttentionPooler device mismatch: frame_sequence is on "
                f"{frame_sequence.device}, but the module is on {expected_device}."
            )
        return int(frame_sequence.shape[0]), int(frame_sequence.shape[1])

    def _validate_or_create_mask(
        self,
        sequence_mask: Tensor | None,
        *,
        batch_size: int,
        num_frames: int,
        expected_device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        """Return a valid right-padded mask and its ``int64`` sequence lengths."""
        if sequence_mask is None:
            mask = torch.ones(
                (batch_size, num_frames), dtype=torch.bool, device=expected_device
            )
        else:
            if not isinstance(sequence_mask, Tensor):
                raise TypeError(
                    "sequence_mask must be a torch.bool tensor with shape [B, T], "
                    f"received {type(sequence_mask).__name__}."
                )
            if sequence_mask.ndim != 2 or tuple(sequence_mask.shape) != (
                batch_size,
                num_frames,
            ):
                raise ValueError(
                    "sequence_mask must align exactly with frame_sequence [B, T]; "
                    f"received {tuple(sequence_mask.shape)}, expected "
                    f"{(batch_size, num_frames)}."
                )
            if sequence_mask.dtype != torch.bool:
                raise TypeError(
                    "sequence_mask must use torch.bool with True=valid and "
                    f"False=padding, received {sequence_mask.dtype}."
                )
            if sequence_mask.device != expected_device:
                raise RuntimeError(
                    "TemporalAttentionPooler device mismatch: sequence_mask is on "
                    f"{sequence_mask.device}, but the module is on {expected_device}."
                )
            mask = sequence_mask

        lengths = mask.sum(dim=1, dtype=torch.int64)
        if bool((lengths == 0).any()):
            invalid_indices = torch.nonzero(lengths == 0, as_tuple=False).flatten().tolist()
            raise ValueError(
                "TemporalAttentionPooler requires at least one valid frame per "
                f"clip; empty sequence(s) at batch index/indices {invalid_indices}."
            )

        # The current DAiSEE loader has fixed T, but matching the BiLSTM's
        # right-padded convention makes any future padded batches unambiguous.
        positions = torch.arange(num_frames, device=expected_device).unsqueeze(0)
        expected_mask = positions < lengths.unsqueeze(1)
        if not torch.equal(mask, expected_mask):
            raise ValueError(
                "sequence_mask must be right-padded: valid True positions must "
                "come first, followed only by False padding positions."
            )
        return mask, lengths

    def _resolve_inputs(
        self,
        frame_sequence: Tensor | BiLSTMOutput,
        sequence_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Resolve the direct or typed-BiLSTM input into aligned tensors."""
        if isinstance(frame_sequence, BiLSTMOutput):
            if sequence_mask is not None:
                raise ValueError(
                    "Do not pass sequence_mask separately when frame_sequence is a "
                    "BiLSTMOutput; use the mask carried by BiLSTMOutput."
                )

            contextualized_frames = frame_sequence.contextualized_frames
            batch_size, num_frames = self._validate_frame_sequence(contextualized_frames)
            expected_device = self.score_projection.weight.device
            mask, computed_lengths = self._validate_or_create_mask(
                frame_sequence.sequence_mask,
                batch_size=batch_size,
                num_frames=num_frames,
                expected_device=expected_device,
            )

            lengths = frame_sequence.lengths
            if not isinstance(lengths, Tensor):
                raise TypeError("BiLSTMOutput.lengths must be a torch.int64 tensor.")
            if lengths.ndim != 1 or tuple(lengths.shape) != (batch_size,):
                raise ValueError(
                    "BiLSTMOutput.lengths must have shape [B] aligned with its "
                    f"contextualized frames; received {tuple(lengths.shape)}, "
                    f"expected {(batch_size,)}."
                )
            if lengths.dtype != torch.int64:
                raise TypeError(
                    "BiLSTMOutput.lengths must use torch.int64, received "
                    f"{lengths.dtype}."
                )
            if lengths.device != expected_device:
                raise RuntimeError(
                    "TemporalAttentionPooler device mismatch: BiLSTMOutput.lengths "
                    f"is on {lengths.device}, but the module is on {expected_device}."
                )
            if not torch.equal(lengths, computed_lengths):
                raise ValueError(
                    "BiLSTMOutput.lengths must equal sequence_mask.sum(dim=1); "
                    "the typed temporal output is internally inconsistent."
                )
            return contextualized_frames, mask

        if not isinstance(frame_sequence, Tensor):
            raise TypeError(
                "TemporalAttentionPooler expects either a torch.Tensor [B, T, D] "
                "or a BiLSTMOutput; received "
                f"{type(frame_sequence).__name__}."
            )

        batch_size, num_frames = self._validate_frame_sequence(frame_sequence)
        mask, _ = self._validate_or_create_mask(
            sequence_mask,
            batch_size=batch_size,
            num_frames=num_frames,
            expected_device=self.score_projection.weight.device,
        )
        return frame_sequence, mask

    def forward(
        self,
        frame_sequence: Tensor | BiLSTMOutput,
        sequence_mask: Tensor | None = None,
    ) -> TemporalAttentionOutput:
        """Pool frame features into a clip vector with masked attention.

        For the baseline, pass a direct feature tensor and (optionally) its
        temporal mask.  For A1/A2/A3, pass the ``BiLSTMOutput`` directly.
        Invalid padded positions are excluded from the softmax and set to
        exactly zero in the returned weights.
        """
        frames, mask = self._resolve_inputs(frame_sequence, sequence_mask)

        # Keep dtype conversion at one deliberate learned-layer boundary.  In
        # normal DGX autocast execution this is harmless; outside autocast it
        # prevents a direct FP16/BF16 call from hitting a Linear dtype error.
        attention_input = frames.to(dtype=self.score_projection.weight.dtype)
        hidden = self.score_activation(self.score_projection(attention_input))
        hidden = self.score_dropout(hidden)
        attention_logits = self.score_output(hidden).squeeze(-1)
        attention_logits = attention_logits.masked_fill(~mask, float("-inf"))

        attention_weights = torch.softmax(attention_logits, dim=1)
        # The mask is redundant after masked softmax but establishes the public
        # exact-zero guarantee even if a backend changes its masking behavior.
        attention_weights = attention_weights.masked_fill(~mask, 0.0)
        clip_features = torch.sum(attention_weights.unsqueeze(-1) * attention_input, dim=1)

        return TemporalAttentionOutput(
            clip_features=clip_features,
            attention_weights=attention_weights,
            sequence_mask=mask,
        )

    def extra_repr(self) -> str:
        return (
            f"input_dim={self.input_dim}, "
            f"attention_hidden_dim={self.attention_hidden_dim}, dropout={self.dropout}"
        )
