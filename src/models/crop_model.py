"""Configurable A1/A2/A3 assembly for the DAiSEE crop architecture.

This file adds no new learning block.  It safely connects the modules already
implemented in :mod:`src.models` so the three crop ablations cannot drift into
different tensor layouts or accidentally call the wrong attention stage:

``a1``
    ``global DenseNet -> token encoder -> exact SECA bypass -> 2-layer BiLSTM
    -> temporal attention -> four heads``

``a2``
    ``global + face DenseNets -> tokens -> masked SECA -> 2-layer BiLSTM
    -> temporal attention -> four heads``

``a3``
    ``global + face + eyes DenseNets -> tokens -> masked SECA -> 2-layer
    BiLSTM -> temporal attention -> four heads``

The separate direct DenseNet baseline remains deliberately outside this file,
as agreed: it is assembled directly by ``train.py`` from a backbone, temporal
pooler, and the shared classification heads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Mapping, Sequence

import torch
from torch import Tensor, nn

from .bilstm import BiLSTMOutput, TwoLayerBiLSTM
from .classification_heads import ClassificationHeadsOutput, FourTaskClassificationHeads
from .densenet121 import DenseNet121Backbone
from .seca import MaskedSECA, SECAOutput
from .temporal_attention import TemporalAttentionOutput, TemporalAttentionPooler
from .token_encoder import CropTokenEncoder, VIEW_ORDER


_NORMALIZED_IMAGE_DTYPE: Final[torch.dtype] = torch.float32


@dataclass(frozen=True)
class CropModelOutput:
    """Predictions plus the compact attention diagnostics for one crop batch.

    Attributes:
        classification: Ordered four-task DAiSEE logits.  Training and
            evaluation should use ``classification.logits`` (or the shortcut
            property ``logits``) with shape ``[B, 4, 4]``.
        temporal_attention: Frame-pooling output, including one temporal
            attention weight per sampled frame.
        seca_output: A2/A3 within-frame fusion details.  It is ``None`` for
            A1 because the global-only ablation bypasses SECA exactly.

    The large per-view DenseNet features and token tensors are intentionally
    not retained in the public output.  This keeps normal training memory use
    predictable on the DGX Spark while preserving the two attention signals
    needed for later analysis.
    """

    classification: ClassificationHeadsOutput
    temporal_attention: TemporalAttentionOutput
    seca_output: SECAOutput | None

    @property
    def logits(self) -> Tensor:
        """Shortcut for the fixed ``[B, 4, 4]`` raw-logit tensor."""
        return self.classification.logits

    @property
    def task_order(self) -> tuple[str, ...]:
        """Shortcut for the axis-1 task names of :attr:`logits`."""
        return self.classification.task_order


class CropAblationModel(nn.Module):
    """Assemble one end-to-end crop ablation from named, normalized views.

    Input contract
    --------------
    ``images_by_view`` must contain exactly the views configured at
    construction.  Each image tensor must already have been processed by
    ``ImageNetNormalize`` on the accelerator::

        global: [B, T, 3, H_global, W_global] float32
        face:   [B, T, 3, H_face,   W_face]   float32  # A2/A3 only
        eyes:   [B, T, 3, H_eyes,   W_eyes]   float32  # A3 only

    Metadata retains all three cache-view slots even for A1/A2::

        geometry:  [B, T, 3, 7] float32
        view_mask: [B, T, 3]    bool

    ``sequence_mask`` is optional because the current loader provides a fixed
    fifteen-frame sequence.  If future collation adds padding, it must be a
    right-padded ``bool [B, T]`` tensor; ``TwoLayerBiLSTM`` validates it.
    """

    DEFAULT_TOKEN_DIM: Final[int] = 128

    def __init__(
        self,
        *,
        active_views: Sequence[str],
        use_imagenet_weights: bool = True,
        token_dim: int = DEFAULT_TOKEN_DIM,
        seca_num_heads: int = MaskedSECA.DEFAULT_NUM_HEADS,
        seca_dropout: float = MaskedSECA.DEFAULT_DROPOUT,
        bilstm_hidden_dim: int = TwoLayerBiLSTM.DEFAULT_HIDDEN_DIM,
        bilstm_dropout: float = TwoLayerBiLSTM.DEFAULT_DROPOUT,
        temporal_attention_hidden_dim: int = TemporalAttentionPooler.DEFAULT_ATTENTION_HIDDEN_DIM,
        temporal_attention_dropout: float = TemporalAttentionPooler.DEFAULT_DROPOUT,
    ) -> None:
        """Create A1, A2, or A3 according to its active crop views.

        Args:
            active_views: Exactly ``('global',)``, ``('global', 'face')``, or
                ``('global', 'face', 'eyes')`` in canonical order.
            use_imagenet_weights: Initialize each independent DenseNet-121
                branch from official ImageNet weights.
            token_dim: Shared token width.  The current specification uses 128.
            seca_num_heads: Cross-view attention heads for A2/A3.
            seca_dropout: Dropout inside A2/A3 SECA.
            bilstm_hidden_dim: Hidden width per LSTM direction.
            bilstm_dropout: Inter-layer dropout of the two-layer BiLSTM.
            temporal_attention_hidden_dim: Hidden width of temporal score MLP.
            temporal_attention_dropout: Dropout in temporal score MLP.
        """
        super().__init__()
        if not isinstance(use_imagenet_weights, bool):
            raise TypeError(
                "use_imagenet_weights must be bool, received "
                f"{type(use_imagenet_weights).__name__}."
            )

        # CropTokenEncoder owns canonical view validation so every caller gets
        # the same precise A1/A2/A3 constraints as the token stage itself.
        self.token_encoder = CropTokenEncoder(
            active_views=active_views,
            feature_dim=DenseNet121Backbone.FEATURE_DIM,
            token_dim=token_dim,
        )
        self.active_views = self.token_encoder.active_views
        self.use_imagenet_weights = use_imagenet_weights

        # A branch is independently instantiated per active view.  ModuleDict
        # makes the independence explicit in checkpoints and parameter groups.
        self.backbones = nn.ModuleDict(
            {
                view_name: DenseNet121Backbone(
                    use_imagenet_weights=self.use_imagenet_weights
                )
                for view_name in self.active_views
            }
        )

        self.uses_seca = len(self.active_views) > 1
        self.seca: MaskedSECA | None
        if self.uses_seca:
            self.seca = MaskedSECA(
                token_dim=self.token_encoder.token_dim,
                num_heads=seca_num_heads,
                dropout=seca_dropout,
            )
        else:
            # A1 must not instantiate or invoke a one-token SECA operation.
            self.seca = None

        self.bilstm = TwoLayerBiLSTM(
            input_dim=self.token_encoder.token_dim,
            hidden_dim=bilstm_hidden_dim,
            dropout=bilstm_dropout,
        )
        self.temporal_pooler = TemporalAttentionPooler(
            input_dim=self.bilstm.output_dim,
            attention_hidden_dim=temporal_attention_hidden_dim,
            dropout=temporal_attention_dropout,
        )
        self.classification_heads = FourTaskClassificationHeads(
            input_dim=self.bilstm.output_dim
        )

    @property
    def experiment_name(self) -> str:
        """Return the unique crop-ablation name implied by active views."""
        if self.active_views == ("global",):
            return "a1"
        if self.active_views == ("global", "face"):
            return "a2"
        if self.active_views == ("global", "face", "eyes"):
            return "a3"
        # CropTokenEncoder makes this unreachable, but it prevents an
        # accidental silent mapping if that lower-level contract changes.
        raise RuntimeError(f"No crop experiment is defined for {self.active_views}.")

    def _validate_images_by_view(
        self, images_by_view: Mapping[str, Tensor]
    ) -> tuple[int, int]:
        """Validate normalized ``[B,T,3,H,W]`` images before CNN flattening."""
        if not isinstance(images_by_view, Mapping):
            raise TypeError(
                "CropAblationModel expects images_by_view to be a mapping such "
                "as {'global': global_images, 'face': face_images}."
            )
        raw_keys = tuple(images_by_view.keys())
        non_string_keys = [key for key in raw_keys if not isinstance(key, str)]
        if non_string_keys:
            raise TypeError(
                "images_by_view keys must be view-name strings; received "
                f"non-string key(s) {non_string_keys!r}."
            )
        received = set(raw_keys)
        expected = set(self.active_views)
        missing = sorted(expected.difference(received))
        unexpected = sorted(received.difference(expected))
        if missing or unexpected:
            raise ValueError(
                "images_by_view keys must exactly match active_views "
                f"{self.active_views}; missing={missing}, unexpected={unexpected}."
            )

        # Use the first branch parameter rather than a DenseNet-internal
        # attribute.  It is equally precise in production and keeps the
        # boundary check valid for any contract-preserving test double.
        model_device = next(self.backbones[self.active_views[0]].parameters()).device
        batch_size: int | None = None
        num_frames: int | None = None
        for view_name in self.active_views:
            images = images_by_view[view_name]
            if not isinstance(images, Tensor):
                raise TypeError(
                    f"images_by_view[{view_name!r}] must be a torch.Tensor, "
                    f"received {type(images).__name__}."
                )
            if images.ndim != 5:
                raise ValueError(
                    f"images_by_view[{view_name!r}] must have normalized shape "
                    f"[B, T, 3, H, W], received {tuple(images.shape)}."
                )
            if images.shape[0] <= 0 or images.shape[1] <= 0:
                raise ValueError(
                    f"images_by_view[{view_name!r}] requires positive B and T, "
                    f"received {tuple(images.shape)}."
                )
            if images.shape[2] != 3:
                raise ValueError(
                    f"images_by_view[{view_name!r}] must be RGB with channel "
                    f"dimension 3, received {tuple(images.shape)}."
                )
            if images.shape[3] <= 0 or images.shape[4] <= 0:
                raise ValueError(
                    f"images_by_view[{view_name!r}] requires positive image H/W, "
                    f"received {tuple(images.shape)}."
                )
            if images.dtype != _NORMALIZED_IMAGE_DTYPE:
                raise TypeError(
                    f"images_by_view[{view_name!r}] must be normalized "
                    "torch.float32 from ImageNetNormalize, received "
                    f"{images.dtype}. Keep loader images uint8 until the GPU, then "
                    "normalize them before CropAblationModel.forward()."
                )
            if images.device != model_device:
                raise RuntimeError(
                    f"CropAblationModel device mismatch for {view_name!r}: images "
                    f"are on {images.device}, but the model is on {model_device}."
                )
            if batch_size is None:
                batch_size, num_frames = int(images.shape[0]), int(images.shape[1])
            elif images.shape[:2] != (batch_size, num_frames):
                raise ValueError(
                    "All active image views must share the same [B, T] dimensions; "
                    f"{view_name!r} has {tuple(images.shape[:2])}, expected "
                    f"{(batch_size, num_frames)}."
                )

        assert batch_size is not None and num_frames is not None
        return batch_size, num_frames

    def _encode_views(
        self,
        images_by_view: Mapping[str, Tensor],
        *,
        batch_size: int,
        num_frames: int,
    ) -> dict[str, Tensor]:
        """Flatten each view into one CNN batch and restore ``[B,T,1024]``."""
        features_by_view: dict[str, Tensor] = {}
        for view_name in self.active_views:
            images = images_by_view[view_name]
            # Images can originate from a permuted HWC->CHW loader view.
            # reshape is therefore intentional: it accepts non-contiguous
            # tensors without relying on a brittle .view() requirement.
            flat_images = images.reshape(
                batch_size * num_frames,
                images.shape[2],
                images.shape[3],
                images.shape[4],
            )
            frame_features = self.backbones[view_name](flat_images)
            if frame_features.shape != (
                batch_size * num_frames,
                DenseNet121Backbone.FEATURE_DIM,
            ):
                raise RuntimeError(
                    f"{view_name!r} DenseNet branch returned {tuple(frame_features.shape)}; "
                    "expected [B*T, 1024]."
                )
            features_by_view[view_name] = frame_features.reshape(
                batch_size,
                num_frames,
                DenseNet121Backbone.FEATURE_DIM,
            )
        return features_by_view

    def _validate_metadata_before_backbones(
        self,
        geometry: Tensor,
        view_mask: Tensor,
        sequence_mask: Tensor | None,
        *,
        batch_size: int,
        num_frames: int,
    ) -> None:
        """Reject metadata dtype/layout mistakes before expensive CNN work.

        ``CropTokenEncoder`` and ``TwoLayerBiLSTM`` repeat their own complete
        checks at their module boundaries.  This intentionally small early
        validation exists so a common batch-transfer mistake (for example
        float64 geometry or int64 masks) never spends a DenseNet forward pass
        before revealing itself.
        """
        model_device = next(self.backbones[self.active_views[0]].parameters()).device
        if not isinstance(geometry, Tensor):
            raise TypeError(
                "geometry must be a torch.float32 tensor with shape [B, T, 3, 7]."
            )
        if geometry.ndim != 4 or tuple(geometry.shape) != (
            batch_size,
            num_frames,
            len(VIEW_ORDER),
            self.token_encoder.geometry_dim,
        ):
            raise ValueError(
                "geometry must have shape "
                f"[{batch_size}, {num_frames}, {len(VIEW_ORDER)}, "
                f"{self.token_encoder.geometry_dim}], received {tuple(geometry.shape)}."
            )
        if geometry.dtype != torch.float32:
            raise TypeError(
                "geometry must be torch.float32 from the DAiSEE loader; received "
                f"{geometry.dtype}. Do not pass float64 NumPy data into the model."
            )
        if geometry.device != model_device:
            raise RuntimeError(
                "CropAblationModel device mismatch: geometry is on "
                f"{geometry.device}, but the model is on {model_device}."
            )

        if not isinstance(view_mask, Tensor):
            raise TypeError("view_mask must be a torch.bool tensor with shape [B, T, 3].")
        if view_mask.ndim != 3 or tuple(view_mask.shape) != (
            batch_size,
            num_frames,
            len(VIEW_ORDER),
        ):
            raise ValueError(
                "view_mask must have shape "
                f"[{batch_size}, {num_frames}, {len(VIEW_ORDER)}], received "
                f"{tuple(view_mask.shape)}."
            )
        if view_mask.dtype != torch.bool:
            raise TypeError(
                "view_mask must be torch.bool from the DAiSEE loader; received "
                f"{view_mask.dtype}."
            )
        if view_mask.device != model_device:
            raise RuntimeError(
                "CropAblationModel device mismatch: view_mask is on "
                f"{view_mask.device}, but the model is on {model_device}."
            )
        if not bool(view_mask[..., 0].all()):
            invalid_count = int((~view_mask[..., 0]).sum().item())
            raise ValueError(
                "CropAblationModel requires the global view to be valid for every "
                f"frame; found {invalid_count} invalid global crop(s)."
            )

        if sequence_mask is None:
            return
        if not isinstance(sequence_mask, Tensor):
            raise TypeError(
                "sequence_mask must be a torch.bool tensor with shape [B, T], "
                f"received {type(sequence_mask).__name__}."
            )
        if sequence_mask.ndim != 2 or tuple(sequence_mask.shape) != (batch_size, num_frames):
            raise ValueError(
                "sequence_mask must align exactly with images [B, T]; received "
                f"{tuple(sequence_mask.shape)}, expected {(batch_size, num_frames)}."
            )
        if sequence_mask.dtype != torch.bool:
            raise TypeError(
                "sequence_mask must use torch.bool with True=valid and "
                f"False=padding, received {sequence_mask.dtype}."
            )
        if sequence_mask.device != model_device:
            raise RuntimeError(
                "CropAblationModel device mismatch: sequence_mask is on "
                f"{sequence_mask.device}, but the model is on {model_device}."
            )

    def forward(
        self,
        images_by_view: Mapping[str, Tensor],
        geometry: Tensor,
        view_mask: Tensor,
        sequence_mask: Tensor | None = None,
        *,
        return_cross_view_attention: bool = False,
    ) -> CropModelOutput:
        """Run one normalized A1/A2/A3 batch end-to-end.

        ``return_cross_view_attention=False`` is the regular training path.
        Set it to ``True`` only during evaluation/analysis for A2/A3; returning
        per-head SECA attention has unnecessary memory cost during training.
        """
        if not isinstance(return_cross_view_attention, bool):
            raise TypeError(
                "return_cross_view_attention must be bool, received "
                f"{type(return_cross_view_attention).__name__}."
            )
        if return_cross_view_attention and not self.uses_seca:
            raise ValueError(
                "return_cross_view_attention is available only for A2/A3; A1 "
                "bypasses SECA exactly."
            )

        batch_size, num_frames = self._validate_images_by_view(images_by_view)
        self._validate_metadata_before_backbones(
            geometry,
            view_mask,
            sequence_mask,
            batch_size=batch_size,
            num_frames=num_frames,
        )
        features_by_view = self._encode_views(
            images_by_view,
            batch_size=batch_size,
            num_frames=num_frames,
        )
        token_output = self.token_encoder(features_by_view, geometry, view_mask)

        seca_output: SECAOutput | None
        if self.seca is None:
            # Exact A1 ablation: tokenization remains, but no one-token SECA
            # attention or learned view pooling is introduced.
            frame_sequence = token_output.tokens.squeeze(dim=2)
            seca_output = None
        else:
            seca_output = self.seca(
                token_output,
                return_attention=return_cross_view_attention,
            )
            frame_sequence = seca_output.fused_frames

        bilstm_output: BiLSTMOutput = self.bilstm(frame_sequence, sequence_mask)
        temporal_attention: TemporalAttentionOutput = self.temporal_pooler(bilstm_output)
        classification = self.classification_heads(temporal_attention)
        return CropModelOutput(
            classification=classification,
            temporal_attention=temporal_attention,
            seca_output=seca_output,
        )

    def extra_repr(self) -> str:
        return (
            f"experiment={self.experiment_name}, active_views={self.active_views}, "
            f"use_imagenet_weights={self.use_imagenet_weights}"
        )


__all__ = ["CropAblationModel", "CropModelOutput"]
