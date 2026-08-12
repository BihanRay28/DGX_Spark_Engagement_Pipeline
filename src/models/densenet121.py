"""Shared DenseNet-121 visual backbone for the DAiSEE experiments.

The baseline and crop ablations use this exact encoder design.  Each active
view receives its own instance, so A2 has two independent backbones and A3
has three; their weights are never shared.

Input contract
--------------
``ImageNetNormalize`` in :mod:`src.data.transforms` must run before this
module.  ``forward`` accepts only normalized ``torch.float32`` images in NCHW
layout::

    [N, 3, H, W] -> [N, 1024]

``N`` is normally ``batch_size * num_frames``.  Keeping uint8-to-float
conversion and ImageNet normalization outside the backbone prevents a raw
loader batch from being silently treated as a valid CNN input.  Mixed BF16
execution is enabled later by the training loop's autocast context; the input
to this module remains float32.
"""

from __future__ import annotations

from typing import Final

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import DenseNet121_Weights, densenet121


class DenseNet121Backbone(nn.Module):
    """ImageNet-initialized DenseNet-121 without its classifier head.

    The returned feature dimension is always 1024.  No image preprocessing,
    dtype conversion, temporal reshaping, or classification is performed here;
    those responsibilities belong to their dedicated modules.
    """

    FEATURE_DIM: Final[int] = 1024
    _REQUIRED_CHANNELS: Final[int] = 3

    def __init__(self, *, use_imagenet_weights: bool = True) -> None:
        """Create one independently trainable visual backbone.

        Args:
            use_imagenet_weights: When ``True`` (the experiment default), use
                torchvision's official ImageNet-1K DenseNet-121 weights.  Set
                this to ``False`` only for isolated tests or an explicitly
                declared from-scratch experiment.

        Raises:
            RuntimeError: If requested ImageNet weights cannot be constructed.
                The error is intentionally not converted into a silent random
                initialization, because that would invalidate the experiment.
        """
        super().__init__()
        weights = DenseNet121_Weights.IMAGENET1K_V1 if use_imagenet_weights else None
        try:
            network = densenet121(weights=weights)
        except Exception as error:
            if use_imagenet_weights:
                raise RuntimeError(
                    "Could not initialize DenseNet-121 with ImageNet weights. "
                    "Make the official torchvision weights available on the DGX "
                    "Spark, or explicitly set use_imagenet_weights=False only "
                    "for a documented from-scratch run."
                ) from error
            raise

        self.features = network.features
        self.feature_dim = int(network.classifier.in_features)
        if self.feature_dim != self.FEATURE_DIM:
            raise RuntimeError(
                "Unexpected torchvision DenseNet-121 feature dimension: "
                f"{self.feature_dim}; expected {self.FEATURE_DIM}."
            )
        self.use_imagenet_weights = use_imagenet_weights

    def _validate_input(self, images: Tensor) -> None:
        """Raise a concise error before a low-level convolution traceback."""
        if not isinstance(images, Tensor):
            raise TypeError(
                "DenseNet121Backbone expects a torch.Tensor with shape "
                "[N, 3, H, W]."
            )
        if images.ndim != 4:
            raise ValueError(
                "DenseNet121Backbone expects normalized NCHW images with shape "
                f"[N, 3, H, W], received {tuple(images.shape)}. "
                "Flatten [B, T, 3, H, W] to [B*T, 3, H, W] in the calling model."
            )
        if images.shape[0] <= 0:
            raise ValueError("DenseNet121Backbone received an empty image batch.")
        if images.shape[1] != self._REQUIRED_CHANNELS:
            raise ValueError(
                "DenseNet121Backbone expects three RGB channels at dimension 1, "
                f"received shape {tuple(images.shape)}."
            )
        if images.shape[2] <= 0 or images.shape[3] <= 0:
            raise ValueError(
                "DenseNet121Backbone requires positive image height and width, "
                f"received shape {tuple(images.shape)}."
            )
        if images.dtype != torch.float32:
            raise TypeError(
                "DenseNet121Backbone expects normalized torch.float32 images, "
                f"received {images.dtype}. Run ImageNetNormalize after the "
                "uint8 loader batch and before the CNN."
            )

        model_device = self.features.conv0.weight.device
        if images.device != model_device:
            raise RuntimeError(
                "DenseNet121Backbone device mismatch: images are on "
                f"{images.device}, but the model is on {model_device}. Move the "
                "entire batch and model to the same accelerator before forward()."
            )

    def forward(self, images: Tensor) -> Tensor:
        """Encode normalized NCHW images into 1024-dimensional features."""
        self._validate_input(images)
        feature_maps = self.features(images)
        feature_maps = F.relu(feature_maps, inplace=True)
        pooled = F.adaptive_avg_pool2d(feature_maps, output_size=(1, 1))
        return torch.flatten(pooled, start_dim=1)

    def extra_repr(self) -> str:
        return (
            f"feature_dim={self.feature_dim}, "
            f"use_imagenet_weights={self.use_imagenet_weights}"
        )
