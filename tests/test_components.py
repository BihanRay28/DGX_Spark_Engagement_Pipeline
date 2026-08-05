from __future__ import annotations

import numpy as np
import torch
from torch import nn

try:
    from daisee_crop_seca_bilstm.add_positional_metadata_to_cache import (
        build_position_metadata,
    )
    from daisee_crop_seca_bilstm.bilstm_temporal_attention import (
        BiLSTMTemporalAttention,
    )
    from daisee_crop_seca_bilstm.config import VIEWS, TrainConfig
    from daisee_crop_seca_bilstm.dataset import segment_sample_indices
    from daisee_crop_seca_bilstm.densenet121_crop_encoder import (
        DenseNet121CropEncoder,
    )
    from daisee_crop_seca_bilstm.model import DAiSEECropSECABiLSTM
    from daisee_crop_seca_bilstm.seca_token_fusion import (
        SECAViewFusion,
        ViewTokenEncoder,
    )
except ModuleNotFoundError as error:
    if error.name != "daisee_crop_seca_bilstm":
        raise
    from add_positional_metadata_to_cache import build_position_metadata
    from bilstm_temporal_attention import BiLSTMTemporalAttention
    from config import VIEWS, TrainConfig
    from dataset import segment_sample_indices
    from densenet121_crop_encoder import DenseNet121CropEncoder
    from model import DAiSEECropSECABiLSTM
    from seca_token_fusion import SECAViewFusion, ViewTokenEncoder


def test_position_metadata_shapes() -> None:
    count, height, width = 20, 32, 48
    full = np.zeros((count, height, width, 3), dtype=np.uint8)
    face = np.ones((count, 16, 16, 3), dtype=np.uint8)
    eyes = np.ones((count, 8, 16, 3), dtype=np.uint8)
    data = {
        "global_frames": full,
        "face_frames": face,
        "eyes_frames": eyes,
        "global_boxes": np.tile([0, 0, width, height], (count, 1)),
        "face_boxes": np.tile([8, 4, 32, 28], (count, 1)),
        "eyes_boxes": np.tile([12, 8, 28, 16], (count, 1)),
        "frame_indices": np.arange(count) * 5,
    }
    metadata = build_position_metadata(data, token_dim=128)
    assert metadata["roi_geometry"].shape == (count, 3, 7)
    assert metadata["temporal_positional_encoding"].shape == (count, 128)
    assert metadata["view_mask"].shape == (count, 3)


def test_real_cache_consolidated_metadata_contract() -> None:
    count = 12
    data = {
        "view_order": np.asarray(["global", "face", "eyes"]),
        "global": np.zeros((count, 24, 24, 3), dtype=np.uint8),
        "face": np.ones((count, 16, 16, 3), dtype=np.uint8),
        "eyes": np.ones((count, 8, 16, 3), dtype=np.uint8),
        "frame_ids": np.arange(1, count + 1),
        "geometry": np.random.default_rng(1).random((count, 3, 7), dtype=np.float32),
        "view_mask": np.ones((count, 3), dtype=bool),
        "bboxes": np.zeros((count, 3, 4), dtype=np.int32),
    }
    metadata = build_position_metadata(data, token_dim=128)
    assert np.array_equal(metadata["roi_geometry"], data["geometry"])
    assert np.array_equal(metadata["view_mask"], data["view_mask"])
    assert metadata["temporal_positional_encoding"].shape == (count, 128)


def test_epoch_sampling_changes_but_is_reproducible() -> None:
    first = segment_sample_indices(50, 10, True, seed=11)
    repeated = segment_sample_indices(50, 10, True, seed=11)
    next_epoch = segment_sample_indices(50, 10, True, seed=12)
    assert np.array_equal(first, repeated)
    assert not np.array_equal(first, next_epoch)
    assert np.all(np.diff(first) >= 0)


class _HalfPrecisionEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float16))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return torch.ones(
            (len(images), DenseNet121CropEncoder.feature_dim),
            device=images.device,
            dtype=torch.float16,
        ) * self.scale


def test_encode_views_preserves_amp_encoder_dtype() -> None:
    model = DAiSEECropSECABiLSTM.__new__(DAiSEECropSECABiLSTM)
    nn.Module.__init__(model)
    model.config = TrainConfig()
    model.encoders = nn.ModuleDict({view: _HalfPrecisionEncoder() for view in VIEWS})

    batch, time = 2, 3
    images = {
        view: torch.randn(batch, time, 3, 8, 8, dtype=torch.float32) for view in VIEWS
    }
    view_mask = torch.ones(batch, time, len(VIEWS), dtype=torch.bool)
    view_mask[0, 1, 1] = False
    view_mask[1, 2, 2] = False

    features = model._encode_views(images, view_mask)

    for view in VIEWS:
        assert features[view].dtype == torch.float16
        assert features[view].shape == (
            batch,
            time,
            DenseNet121CropEncoder.feature_dim,
        )
    assert torch.count_nonzero(features["face"][0, 1]) == 0
    assert torch.count_nonzero(features["eyes"][1, 2]) == 0

    sum(feature.sum() for feature in features.values()).backward()
    for encoder in model.encoders.values():
        assert encoder.scale.grad is not None
        assert encoder.scale.grad.item() > 0


def test_token_seca_and_temporal_shapes() -> None:
    batch, time, dim = 2, 10, 128
    features = {view: torch.randn(batch, time, 1024) for view in ("global", "face", "eyes")}
    roi = torch.rand(batch, time, 3, 7)
    position = torch.rand(batch, time, dim)
    view_mask = torch.ones(batch, time, 3, dtype=torch.bool)
    view_mask[:, 2:5, 2] = False

    token_encoder = ViewTokenEncoder(1024, dim)
    seca = SECAViewFusion(dim, heads=4)
    temporal = BiLSTMTemporalAttention(dim, hidden_dim=128, layers=2)
    tokens = token_encoder(features, roi, position)
    fused, view_weights = seca(tokens, view_mask)
    clip, time_weights = temporal(fused, torch.ones(batch, time, dtype=torch.bool))

    assert tokens.shape == (batch, time, 3, dim)
    assert fused.shape == (batch, time, dim)
    assert view_weights.shape == (batch, time, 3)
    assert torch.allclose(view_weights[:, 2:5, 2], torch.zeros_like(view_weights[:, 2:5, 2]))
    assert clip.shape == (batch, 256)
    assert time_weights.shape == (batch, time)
