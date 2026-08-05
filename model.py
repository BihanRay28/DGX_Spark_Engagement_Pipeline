"""Complete three-crop DAiSEE SECA-BiLSTM network."""

from __future__ import annotations

from typing import Dict

import torch
from torch import nn

try:
    from .bilstm_temporal_attention import BiLSTMTemporalAttention
    from .config import TASKS, VIEWS, TrainConfig
    from .densenet121_crop_encoder import DenseNet121CropEncoder
    from .seca_token_fusion import SECAViewFusion, ViewTokenEncoder
except ImportError:
    from bilstm_temporal_attention import BiLSTMTemporalAttention
    from config import TASKS, VIEWS, TrainConfig
    from densenet121_crop_encoder import DenseNet121CropEncoder
    from seca_token_fusion import SECAViewFusion, ViewTokenEncoder


class DAiSEECropSECABiLSTM(nn.Module):
    def __init__(self, config: TrainConfig) -> None:
        super().__init__()
        self.config = config

        # The same class is deliberately called three times: independent weights.
        self.encoders = nn.ModuleDict(
            {
                view: DenseNet121CropEncoder(
                    view_name=view,
                    pretrained=config.pretrained_backbones,
                    memory_efficient=config.densenet_memory_efficient,
                )
                for view in VIEWS
            }
        )
        self.token_encoder = ViewTokenEncoder(
            visual_dim=DenseNet121CropEncoder.feature_dim,
            token_dim=config.token_dim,
            dropout=config.seca_dropout,
        )
        self.seca = SECAViewFusion(
            token_dim=config.token_dim,
            heads=config.seca_heads,
            layers=config.seca_layers,
            dropout=config.seca_dropout,
        )
        self.temporal = BiLSTMTemporalAttention(
            input_dim=config.token_dim,
            hidden_dim=config.bilstm_hidden,
            layers=config.bilstm_layers,
            dropout=config.temporal_dropout,
        )
        self.heads = nn.ModuleDict(
            {task: nn.Linear(self.temporal.output_dim, config.num_classes) for task in TASKS}
        )

    def _encode_views(
        self, images: Dict[str, torch.Tensor], view_mask: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        features: Dict[str, torch.Tensor] = {}
        for view_index, view in enumerate(VIEWS):
            batch, time, channels, height, width = images[view].shape
            flattened = images[view].reshape(batch * time, channels, height, width)
            valid = view_mask[:, :, view_index].reshape(-1).bool()
            if view == "global":
                valid = torch.ones_like(valid)
            valid_indices = torch.nonzero(valid, as_tuple=False).squeeze(1)
            if valid_indices.numel() > 0:
                encoded_valid = self.encoders[view](flattened.index_select(0, valid_indices))
                # CUDA autocast can make DenseNet return float16 even though the
                # input images are float32. index_copy requires destination and
                # source to have identical dtypes, so allocate from the encoder
                # output rather than from the input image tensor.
                encoded_flat = encoded_valid.new_zeros(
                    (batch * time, encoded_valid.shape[-1])
                )
                encoded_flat = encoded_flat.index_copy(0, valid_indices, encoded_valid)
            else:
                encoded_flat = flattened.new_zeros(
                    (batch * time, DenseNet121CropEncoder.feature_dim)
                )
            features[view] = encoded_flat.reshape(batch, time, -1)
        return features

    def forward(self, batch: dict) -> dict:
        visual_features = self._encode_views(batch["images"], batch["view_mask"])
        view_tokens = self.token_encoder(
            visual_features,
            batch["roi_geometry"],
            batch["temporal_positional_encoding"],
        )
        fused_frames, view_attention = self.seca(view_tokens, batch["view_mask"])
        clip_vector, temporal_attention = self.temporal(fused_frames, batch["frame_mask"])
        logits = {task: head(clip_vector) for task, head in self.heads.items()}
        return {
            "logits": logits,
            "view_attention": view_attention,
            "temporal_attention": temporal_attention,
            "clip_vector": clip_vector,
        }
