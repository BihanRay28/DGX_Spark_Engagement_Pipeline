"""Two-layer bidirectional temporal encoder for the DAiSEE crop architecture.

This module is the temporal stage after per-frame visual fusion::

    A1 global token sequence or A2/A3 SECA fused sequence [B, T, 128]
    -> two vertically stacked bidirectional LSTM layers
    -> contextualized sequence [B, T, 256]

Each LSTM layer has a hidden size of 128 *per direction*.  The second layer is
stacked above the first by ``nn.LSTM(num_layers=2)``; it is not a parallel
second branch.  Bidirectionality therefore makes the returned feature width
``2 * 128 = 256``.  Temporal attention pooling and the four classification
heads intentionally remain in their own modules.

The module accepts an optional right-padded temporal mask.  When a mask is
provided, packed sequences ensure that padding cannot affect forward or
backward context.  The returned padded outputs are explicitly zeroed, so the
next temporal-attention module can reuse the same mask without ambiguity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


_SUPPORTED_SEQUENCE_DTYPES: Final[tuple[torch.dtype, ...]] = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
)


@dataclass(frozen=True)
class BiLSTMOutput:
    """Typed result passed from the temporal encoder to temporal attention.

    Attributes:
        contextualized_frames: Bidirectional temporal features with shape
            ``[B, T, 2 * hidden_dim]``.  Right-padded positions are exactly
            zero when a temporal mask was supplied.
        sequence_mask: Boolean temporal validity mask with shape ``[B, T]``.
            ``True`` means a real frame; ``False`` means right-side padding.
        lengths: Number of valid frames per clip, shape ``[B]`` and dtype
            ``torch.int64``.  It stays on the model device for downstream
            diagnostics; a detached CPU copy is used internally only by
            ``pack_padded_sequence``.
    """

    contextualized_frames: Tensor
    sequence_mask: Tensor
    lengths: Tensor


class TwoLayerBiLSTM(nn.Module):
    """Encode 128-D frame representations with a stacked two-layer BiLSTM.

    Input contract
    --------------
    ``frame_sequence`` must be one fused representation per ordered frame:

    - A1: global crop token sequence after the exact SECA bypass.
    - A2/A3: ``SECAOutput.fused_frames``.

    In both cases the input is an AMP-compatible floating tensor of shape
    ``[B, T, 128]``.  The optional ``sequence_mask`` is ``torch.bool [B, T]``
    and must be right-padded: all valid frames first, then padding.  It is a
    *temporal* mask and is distinct from the per-view crop mask used by SECA.

    The current DAiSEE loader samples the same number of frames for every
    clip, so callers may omit ``sequence_mask``.  The module then creates an
    all-valid mask internally.  Supporting the explicit mask now keeps the
    contract correct for later variable-length or padded evaluation batches.
    """

    DEFAULT_INPUT_DIM: Final[int] = 128
    DEFAULT_HIDDEN_DIM: Final[int] = 128
    NUM_LAYERS: Final[int] = 2
    DEFAULT_DROPOUT: Final[float] = 0.20

    def __init__(
        self,
        *,
        input_dim: int = DEFAULT_INPUT_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        """Create the fixed-depth crop-architecture temporal encoder.

        Args:
            input_dim: Width of a fused frame representation.  The current
                token/SECA pipeline uses 128.
            hidden_dim: Hidden-state width for *each* LSTM direction.  The
                architecture uses 128, yielding 256 returned features.
            dropout: Inter-layer dropout used only between the first and
                second vertically stacked LSTM layers.  PyTorch automatically
                disables it in ``eval()`` mode.
        """
        super().__init__()
        self.input_dim = self._require_positive_int("input_dim", input_dim)
        self.hidden_dim = self._require_positive_int("hidden_dim", hidden_dim)
        self.dropout = self._require_dropout(dropout)
        self.output_dim = self.hidden_dim * 2

        # num_layers=2 is the vertical stack requested by the architecture.
        # dropout is consequently applied only between these two layers, not
        # after the final temporal representation.
        self.lstm = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.NUM_LAYERS,
            batch_first=True,
            bidirectional=True,
            dropout=self.dropout,
        )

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
        """Validate the floating sequence before reaching an LSTM kernel."""
        if not isinstance(frame_sequence, Tensor):
            raise TypeError(
                "TwoLayerBiLSTM expects frame_sequence to be a torch.Tensor with "
                f"shape [B, T, {self.input_dim}]."
            )
        if frame_sequence.ndim != 3:
            raise ValueError(
                "TwoLayerBiLSTM expects frame_sequence with shape "
                f"[B, T, {self.input_dim}], received {tuple(frame_sequence.shape)}."
            )
        if frame_sequence.shape[0] <= 0 or frame_sequence.shape[1] <= 0:
            raise ValueError(
                "TwoLayerBiLSTM requires positive B and T dimensions, received "
                f"{tuple(frame_sequence.shape)}."
            )
        if frame_sequence.shape[2] != self.input_dim:
            raise ValueError(
                "TwoLayerBiLSTM received frame feature width "
                f"{frame_sequence.shape[2]}, expected {self.input_dim}."
            )
        if frame_sequence.dtype not in _SUPPORTED_SEQUENCE_DTYPES:
            allowed = ", ".join(str(dtype) for dtype in _SUPPORTED_SEQUENCE_DTYPES)
            raise TypeError(
                "TwoLayerBiLSTM expects AMP-compatible floating frame features "
                f"({allowed}), received {frame_sequence.dtype}."
            )

        expected_device = self.lstm.weight_ih_l0.device
        if frame_sequence.device != expected_device:
            raise RuntimeError(
                "TwoLayerBiLSTM device mismatch: frame_sequence is on "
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
    ) -> tuple[Tensor, Tensor, bool]:
        """Return a valid mask, sequence lengths, and whether packing is needed."""
        if sequence_mask is None:
            mask = torch.ones(
                (batch_size, num_frames), dtype=torch.bool, device=expected_device
            )
            lengths = torch.full(
                (batch_size,), num_frames, dtype=torch.int64, device=expected_device
            )
            # DAiSEE's current fixed-T loader follows this path.  Returning the
            # Python boolean directly avoids a needless accelerator-to-host
            # synchronization just to rediscover that all frames are valid.
            return mask, lengths, False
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
                    "TwoLayerBiLSTM device mismatch: sequence_mask is on "
                    f"{sequence_mask.device}, but the module is on {expected_device}."
                )
            mask = sequence_mask

        lengths = mask.sum(dim=1, dtype=torch.int64)
        if bool((lengths == 0).any()):
            invalid_indices = torch.nonzero(lengths == 0, as_tuple=False).flatten().tolist()
            raise ValueError(
                "TwoLayerBiLSTM requires at least one valid frame per clip; "
                f"empty sequence(s) at batch index/indices {invalid_indices}."
            )

        # Packed LSTM input must be left-aligned / right-padded.  This direct
        # check catches masks such as [True, False, True] before they create an
        # incorrect temporal order or a low-level packing error.
        positions = torch.arange(num_frames, device=expected_device).unsqueeze(0)
        expected_mask = positions < lengths.unsqueeze(1)
        if not torch.equal(mask, expected_mask):
            raise ValueError(
                "sequence_mask must be right-padded: valid True positions must come "
                "first, followed only by False padding positions."
            )
        has_padding = bool((lengths != num_frames).any())
        return mask, lengths, has_padding

    def forward(
        self,
        frame_sequence: Tensor,
        sequence_mask: Tensor | None = None,
    ) -> BiLSTMOutput:
        """Return contextualized frame features for temporal attention pooling.

        ``float16``/``bfloat16`` inputs are accepted at the public boundary
        because upstream modules may run under autocast.  They are converted
        only to this LSTM's parameter dtype immediately before the LSTM call;
        this avoids an implicit mixed-dtype kernel error while keeping the rest
        of the pipeline's dtype handling explicit.
        """
        batch_size, num_frames = self._validate_frame_sequence(frame_sequence)
        expected_device = self.lstm.weight_ih_l0.device
        mask, lengths, has_padding = self._validate_or_create_mask(
            sequence_mask,
            batch_size=batch_size,
            num_frames=num_frames,
            expected_device=expected_device,
        )

        # Standard DGX training keeps parameters in float32 and uses autocast
        # around the whole forward pass.  This narrow cast also makes direct
        # calls safe when an AMP tensor reaches a float32 LSTM outside autocast.
        lstm_input = frame_sequence.to(dtype=self.lstm.weight_ih_l0.dtype)

        if has_padding:
            packed = pack_padded_sequence(
                lstm_input,
                lengths.detach().to(device="cpu", dtype=torch.int64),
                batch_first=True,
                enforce_sorted=False,
            )
            packed_output, _ = self.lstm(packed)
            contextualized_frames, _ = pad_packed_sequence(
                packed_output,
                batch_first=True,
                total_length=num_frames,
            )
        else:
            contextualized_frames, _ = self.lstm(lstm_input)

        # ``pad_packed_sequence`` normally fills padded output positions with
        # zeros.  Explicit masking preserves that public guarantee even if a
        # future PyTorch implementation changes its fill behavior.
        contextualized_frames = contextualized_frames.masked_fill(
            ~mask.unsqueeze(-1), 0.0
        )
        return BiLSTMOutput(
            contextualized_frames=contextualized_frames,
            sequence_mask=mask,
            lengths=lengths,
        )

    def extra_repr(self) -> str:
        return (
            f"input_dim={self.input_dim}, hidden_dim={self.hidden_dim}, "
            f"num_layers={self.NUM_LAYERS}, bidirectional=True, dropout={self.dropout}, "
            f"output_dim={self.output_dim}"
        )


__all__ = ["BiLSTMOutput", "TwoLayerBiLSTM"]
