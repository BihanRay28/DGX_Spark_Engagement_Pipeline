"""Tensor layout conversion and accelerator-side ImageNet normalization."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import rotate


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def uint8_hwc_sequence_to_chw(array: np.ndarray) -> Tensor:
    """Create a zero-copy uint8 ``[T,C,H,W]`` view when possible.

    The default DataLoader collator allocates the contiguous batched tensor, so
    copying each sample merely to make this permuted view contiguous is avoided.
    """
    if array.ndim != 4 or array.shape[-1] != 3:
        raise ValueError(f"Expected [T,H,W,3], received {array.shape}")
    if array.dtype != np.uint8:
        raise TypeError(f"Expected uint8 images, received {array.dtype}")
    return torch.from_numpy(array).permute(0, 3, 1, 2)


def rotate_uint8_chw_sequence(images: Tensor, angle_degrees: float) -> Tensor:
    """Rotate a complete ``[T,C,H,W]`` clip sequence by one shared angle.

    Applying one angle to every sampled frame and active view preserves the
    temporal and cross-view synchronization required by SECA.  Rotation stays
    on CPU and in uint8 so the existing accelerator-side normalization remains
    the only uint8-to-float conversion.
    """

    if not isinstance(images, Tensor):
        raise TypeError(f"images must be a torch.Tensor, got {type(images).__name__}.")
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"Expected [T,3,H,W], received {tuple(images.shape)}")
    if images.dtype != torch.uint8:
        raise TypeError(f"Expected torch.uint8 images, received {images.dtype}")
    if isinstance(angle_degrees, bool) or not isinstance(angle_degrees, (int, float)):
        raise TypeError("angle_degrees must be numeric.")
    angle = float(angle_degrees)
    if not np.isfinite(angle):
        raise ValueError(f"angle_degrees must be finite, got {angle_degrees!r}.")
    if angle == 0.0:
        return images
    return rotate(
        images,
        angle=angle,
        interpolation=InterpolationMode.BILINEAR,
        expand=False,
        fill=0,
    )


class ImageNetNormalize(nn.Module):
    """Convert batched uint8 images to normalized floating-point tensors.

    Run this module after the non-blocking host-to-accelerator transfer. Inputs
    may be ``[B,T,C,H,W]`` or ``[N,C,H,W]``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim not in (4, 5) or images.shape[-3] != 3:
            raise ValueError(f"Expected [N,3,H,W] or [B,T,3,H,W], got {tuple(images.shape)}")
        if images.dtype != torch.uint8:
            raise TypeError(f"Expected torch.uint8 input, got {images.dtype}")

        original_shape = images.shape
        flat = images.reshape(-1, *images.shape[-3:]).to(dtype=torch.float32)
        flat = flat.div_(255.0)
        flat = flat.sub_(self.mean).div_(self.std)
        return flat.reshape(original_shape)
