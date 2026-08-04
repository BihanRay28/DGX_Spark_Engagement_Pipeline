"""One DenseNet-121 crop encoder.

DAiSEECropSECABiLSTM instantiates this class three times, producing independent
global, face, and eyes models with no shared CNN weights.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import DenseNet121_Weights, densenet121


class DenseNet121CropEncoder(nn.Module):
    feature_dim = 1024

    def __init__(
        self,
        view_name: str,
        pretrained: bool = False,
        memory_efficient: bool = True,
    ) -> None:
        super().__init__()
        self.view_name = view_name
        weights = DenseNet121_Weights.DEFAULT if pretrained else None
        backbone = densenet121(weights=weights, memory_efficient=memory_efficient)
        self.features = backbone.features

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return a 1024-D GAP feature for [N,3,H,W] crop images."""
        features = self.features(images)
        features = F.relu(features, inplace=True)
        return F.adaptive_avg_pool2d(features, output_size=1).flatten(1)

