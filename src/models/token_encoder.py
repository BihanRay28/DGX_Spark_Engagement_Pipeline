"""Crop-token encoding for the DAiSEE-native multi-view architecture.

For each active spatial view, this module constructs the token described in
``DAiSEE_Crop_Based_SECA_BiLSTM_Architecture.pdf``::

    z(t, r) = LayerNorm(P_r(e(t, r)) + E_r + MLP_roi(g(t, r)))

where ``r`` is one of ``global``, ``face``, or ``eyes``.  The visual projection
``P_r`` is independent for every view, while the learned view-ID table and ROI
geometry MLP are shared.  The next stage (SECA) receives the returned validity
mask and is responsible for excluding missing face/eye tokens from attention.

There is intentionally no temporal-position embedding here.  The selected
frames remain ordered and the downstream BiLSTM models temporal position.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Mapping, Sequence

import torch
from torch import Tensor, nn


# This order is fixed by the cached NPZ representation.  It must not depend on
# dictionary insertion order or on which experiment happens to be active.
VIEW_ORDER: Final[tuple[str, str, str]] = ("global", "face", "eyes")
VIEW_TO_INDEX: Final[dict[str, int]] = {
    view_name: index for index, view_name in enumerate(VIEW_ORDER)
}

_SUPPORTED_FEATURE_DTYPES: Final[tuple[torch.dtype, ...]] = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
)


@dataclass(frozen=True)
class TokenEncoderOutput:
    """Typed result passed from crop tokenization to the SECA stage.

    Attributes:
        tokens: Encoded tokens with shape ``[B, T, V, token_dim]``.
        view_mask: Boolean validity mask with shape ``[B, T, V]`` in exactly
            the same view order as ``tokens``.  Invalid localized tokens are
            deliberately retained here; masked SECA excludes them later.
        view_names: Canonical names for dimension ``V`` of both tensors.
    """

    tokens: Tensor
    view_mask: Tensor
    view_names: tuple[str, ...]


def _canonical_active_views(active_views: Sequence[str]) -> tuple[str, ...]:
    """Validate an experiment's views and return their immutable order."""
    if isinstance(active_views, str):
        raise TypeError(
            "active_views must be a sequence such as ('global', 'face'), not a single string."
        )
    if not active_views:
        raise ValueError("active_views cannot be empty; every crop experiment requires global.")

    normalized: list[str] = []
    for view in active_views:
        if not isinstance(view, str):
            raise TypeError(f"Each active view must be a string, received {type(view).__name__}.")
        normalized.append(view.strip().lower())
    selected = tuple(normalized)

    unknown = sorted(set(selected).difference(VIEW_TO_INDEX))
    if unknown:
        raise ValueError(f"Unknown view name(s) {unknown}; expected names from {VIEW_ORDER}.")
    if len(set(selected)) != len(selected):
        raise ValueError(f"active_views contains duplicates: {selected}.")
    if "global" not in selected:
        raise ValueError(
            "The crop architecture requires the always-available 'global' view as its fallback."
        )

    canonical = tuple(view for view in VIEW_ORDER if view in selected)
    if selected != canonical:
        raise ValueError(
            f"active_views must use canonical order {canonical}, received {selected}."
        )
    return canonical


class CropTokenEncoder(nn.Module):
    """Project active view features into geometry-aware 128-D crop tokens.

    Input contract
    --------------
    ``features_by_view`` is a named mapping, never a positional list::

        {
            'global': [B, T, feature_dim],
            'face':   [B, T, feature_dim],  # only when active
            'eyes':   [B, T, feature_dim],  # only when active
        }

    ``geometry`` and ``view_mask`` always retain the full cache order, even
    for A1/A2::

        geometry:  float32 [B, T, 3, 7]
        view_mask: bool    [B, T, 3]

    CNN features may be ``float32``, ``float16``, or ``bfloat16`` because an
    accelerator autocast context can emit low-precision CNN outputs.  The
    encoder accepts only those deliberate floating-point types and converts
    them to each projection layer's parameter dtype immediately before the
    linear operation.  It never accepts raw uint8 images or float64 arrays.
    """

    DEFAULT_FEATURE_DIM: Final[int] = 1024
    DEFAULT_TOKEN_DIM: Final[int] = 128
    DEFAULT_GEOMETRY_DIM: Final[int] = 7
    DEFAULT_GEOMETRY_HIDDEN_DIM: Final[int] = 64

    def __init__(
        self,
        *,
        active_views: Sequence[str],
        feature_dim: int = DEFAULT_FEATURE_DIM,
        token_dim: int = DEFAULT_TOKEN_DIM,
        geometry_dim: int = DEFAULT_GEOMETRY_DIM,
        geometry_hidden_dim: int = DEFAULT_GEOMETRY_HIDDEN_DIM,
    ) -> None:
        """Create one token encoder for A1, A2, or A3.

        Args:
            active_views: Canonically ordered active views.  A1 uses
                ``('global',)``, A2 uses ``('global', 'face')``, and A3 uses
                all three views.
            feature_dim: DenseNet feature size for each active view.
            token_dim: Shared token size consumed by SECA and the BiLSTM.
            geometry_dim: Number of ROI values per cached view.  The cache
                contract supplies ``[cx/W, cy/H, w/W, h/H, area, q, valid]``.
            geometry_hidden_dim: Hidden width of the small ROI MLP.
        """
        super().__init__()
        self.active_views = _canonical_active_views(active_views)
        self.feature_dim = self._require_positive_int("feature_dim", feature_dim)
        self.token_dim = self._require_positive_int("token_dim", token_dim)
        self.geometry_dim = self._require_positive_int("geometry_dim", geometry_dim)
        self.geometry_hidden_dim = self._require_positive_int(
            "geometry_hidden_dim", geometry_hidden_dim
        )

        # Every crop family receives an independent visual projection, even
        # though the DenseNet feature width is currently identical for all of
        # them.  This preserves view specialization in A2 and A3.
        self.visual_projections = nn.ModuleDict(
            {
                view_name: nn.Linear(self.feature_dim, self.token_dim)
                for view_name in self.active_views
            }
        )
        self.view_embeddings = nn.Embedding(len(VIEW_ORDER), self.token_dim)

        # A shared MLP maps the normalized geometry vector into token space.
        # View identity is supplied separately by ``view_embeddings``.
        self.geometry_fc1 = nn.Linear(self.geometry_dim, self.geometry_hidden_dim)
        self.geometry_activation = nn.GELU()
        self.geometry_fc2 = nn.Linear(self.geometry_hidden_dim, self.token_dim)
        self.layer_norm = nn.LayerNorm(self.token_dim)

        # The index buffer follows the model when ``model.to(device)`` is
        # called and avoids recreating a CPU indexing tensor every forward pass.
        self.register_buffer(
            "_active_view_indices",
            torch.tensor([VIEW_TO_INDEX[view] for view in self.active_views], dtype=torch.long),
            persistent=False,
        )

    @staticmethod
    def _require_positive_int(name: str, value: int) -> int:
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        return value

    @property
    def num_views(self) -> int:
        """Number of active spatial-view tokens emitted for each frame."""
        return len(self.active_views)

    def _validate_feature_mapping(self, features_by_view: Mapping[str, Tensor]) -> tuple[int, int, torch.device]:
        if not isinstance(features_by_view, Mapping):
            raise TypeError(
                "CropTokenEncoder expects features_by_view to be a mapping such as "
                "{'global': global_features, 'face': face_features}."
            )

        raw_keys = tuple(features_by_view.keys())
        non_string_keys = [key for key in raw_keys if not isinstance(key, str)]
        if non_string_keys:
            raise TypeError(
                "features_by_view keys must be view-name strings; received "
                f"non-string key(s) {non_string_keys!r}."
            )
        expected = set(self.active_views)
        received = set(raw_keys)
        missing = sorted(expected.difference(received))
        unexpected = sorted(received.difference(expected))
        if missing or unexpected:
            raise ValueError(
                "features_by_view keys must exactly match active_views "
                f"{self.active_views}; missing={missing}, unexpected={unexpected}."
            )

        expected_device = self.view_embeddings.weight.device
        batch_size: int | None = None
        num_frames: int | None = None
        for view_name in self.active_views:
            features = features_by_view[view_name]
            if not isinstance(features, Tensor):
                raise TypeError(
                    f"features_by_view[{view_name!r}] must be a torch.Tensor, "
                    f"received {type(features).__name__}."
                )
            if features.ndim != 3:
                raise ValueError(
                    f"features_by_view[{view_name!r}] must have shape "
                    f"[B, T, {self.feature_dim}], received {tuple(features.shape)}."
                )
            if features.shape[0] <= 0 or features.shape[1] <= 0:
                raise ValueError(
                    f"features_by_view[{view_name!r}] requires positive B and T, "
                    f"received {tuple(features.shape)}."
                )
            if features.shape[2] != self.feature_dim:
                raise ValueError(
                    f"features_by_view[{view_name!r}] has feature dimension "
                    f"{features.shape[2]}, expected {self.feature_dim}."
                )
            if features.dtype not in _SUPPORTED_FEATURE_DTYPES:
                allowed = ", ".join(str(dtype) for dtype in _SUPPORTED_FEATURE_DTYPES)
                raise TypeError(
                    f"features_by_view[{view_name!r}] must use an AMP-compatible "
                    f"floating dtype ({allowed}), received {features.dtype}."
                )
            if features.device != expected_device:
                raise RuntimeError(
                    f"CropTokenEncoder device mismatch for {view_name!r}: features are "
                    f"on {features.device}, but the encoder is on {expected_device}."
                )
            if batch_size is None:
                batch_size, num_frames = int(features.shape[0]), int(features.shape[1])
            elif features.shape[:2] != (batch_size, num_frames):
                raise ValueError(
                    "All active feature tensors must share the same [B, T] dimensions; "
                    f"{view_name!r} has {tuple(features.shape[:2])}, expected "
                    f"{(batch_size, num_frames)}."
                )

        assert batch_size is not None and num_frames is not None
        return batch_size, num_frames, expected_device

    def _validate_metadata(
        self,
        geometry: Tensor,
        view_mask: Tensor,
        *,
        batch_size: int,
        num_frames: int,
        expected_device: torch.device,
    ) -> None:
        if not isinstance(geometry, Tensor):
            raise TypeError(
                "geometry must be a torch.float32 tensor with shape [B, T, 3, 7]."
            )
        if geometry.ndim != 4 or geometry.shape[2:] != (len(VIEW_ORDER), self.geometry_dim):
            raise ValueError(
                "geometry must have shape "
                f"[B, T, {len(VIEW_ORDER)}, {self.geometry_dim}], received "
                f"{tuple(geometry.shape)}."
            )
        if geometry.shape[:2] != (batch_size, num_frames):
            raise ValueError(
                f"geometry has [B, T]={tuple(geometry.shape[:2])}, expected "
                f"{(batch_size, num_frames)} from the visual features."
            )
        if geometry.dtype != torch.float32:
            raise TypeError(
                "geometry must be torch.float32 from the DAiSEE loader; received "
                f"{geometry.dtype}. Do not pass float64 NumPy data into the model."
            )
        if geometry.device != expected_device:
            raise RuntimeError(
                "CropTokenEncoder device mismatch: geometry is on "
                f"{geometry.device}, but the encoder is on {expected_device}."
            )

        if not isinstance(view_mask, Tensor):
            raise TypeError("view_mask must be a torch.bool tensor with shape [B, T, 3].")
        if view_mask.ndim != 3 or view_mask.shape[2] != len(VIEW_ORDER):
            raise ValueError(
                f"view_mask must have shape [B, T, {len(VIEW_ORDER)}], received "
                f"{tuple(view_mask.shape)}."
            )
        if view_mask.shape[:2] != (batch_size, num_frames):
            raise ValueError(
                f"view_mask has [B, T]={tuple(view_mask.shape[:2])}, expected "
                f"{(batch_size, num_frames)} from the visual features."
            )
        if view_mask.dtype != torch.bool:
            raise TypeError(
                "view_mask must be torch.bool from the DAiSEE loader; received "
                f"{view_mask.dtype}."
            )
        if view_mask.device != expected_device:
            raise RuntimeError(
                "CropTokenEncoder device mismatch: view_mask is on "
                f"{view_mask.device}, but the encoder is on {expected_device}."
            )

    def _encode_geometry(self, active_geometry: Tensor) -> Tensor:
        """Run the ROI MLP at its own parameter precision.

        ``geometry`` is intentionally required to arrive as float32 from the
        loader.  Casting only at this layer boundary also keeps explicit
        ``model.half()`` use from causing a low-level Linear dtype traceback.
        Standard DGX training should still use AMP with float32 master weights.
        """
        geometry_for_mlp = active_geometry.to(dtype=self.geometry_fc1.weight.dtype)
        hidden = self.geometry_fc1(geometry_for_mlp)
        hidden = self.geometry_activation(hidden)
        return self.geometry_fc2(hidden)

    def forward(
        self,
        features_by_view: Mapping[str, Tensor],
        geometry: Tensor,
        view_mask: Tensor,
    ) -> TokenEncoderOutput:
        """Create 128-D tokens and the aligned active-view validity mask.

        No input is moved across devices, and no raw image data is accepted.
        A narrow precision conversion occurs only immediately before a learned
        linear layer, allowing DenseNet features produced under AMP to coexist
        safely with the encoder's parameters.
        """
        batch_size, num_frames, expected_device = self._validate_feature_mapping(
            features_by_view
        )
        self._validate_metadata(
            geometry,
            view_mask,
            batch_size=batch_size,
            num_frames=num_frames,
            expected_device=expected_device,
        )

        projected_views: list[Tensor] = []
        for view_name in self.active_views:
            projection = self.visual_projections[view_name]
            # DenseNet emits low-precision features under AMP, but Linear owns
            # the compute precision.  This is the only permitted feature cast.
            projection_input = features_by_view[view_name].to(dtype=projection.weight.dtype)
            projected_views.append(projection(projection_input))
        visual_tokens = torch.stack(projected_views, dim=2)

        active_geometry = geometry.index_select(dim=2, index=self._active_view_indices)
        geometry_tokens = self._encode_geometry(active_geometry).to(dtype=visual_tokens.dtype)
        view_tokens = self.view_embeddings(self._active_view_indices).to(
            dtype=visual_tokens.dtype
        )

        tokens = self.layer_norm(
            visual_tokens + geometry_tokens + view_tokens.view(1, 1, self.num_views, self.token_dim)
        )
        active_mask = view_mask.index_select(dim=2, index=self._active_view_indices)
        return TokenEncoderOutput(
            tokens=tokens,
            view_mask=active_mask,
            view_names=self.active_views,
        )

    def extra_repr(self) -> str:
        return (
            f"active_views={self.active_views}, feature_dim={self.feature_dim}, "
            f"token_dim={self.token_dim}, geometry_dim={self.geometry_dim}, "
            f"geometry_hidden_dim={self.geometry_hidden_dim}"
        )


__all__ = [
    "CropTokenEncoder",
    "TokenEncoderOutput",
    "VIEW_ORDER",
    "VIEW_TO_INDEX",
]
