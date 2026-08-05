"""Experiment settings that are independent of filesystem paths."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict


TASKS = ("engagement", "boredom", "confusion", "frustration")
VIEWS = ("global", "face", "eyes")


@dataclass
class TrainConfig:
    run_name: str = "daisee_crop_seca_bilstm_a3"
    seed: int = 42
    num_classes: int = 4

    # Ten segment-random frames are re-sampled for every training epoch.
    frames_per_clip: int = 10
    global_size: int = 224
    face_size: int = 160
    # Preserve the aspect ratio stored in the real cache.
    eyes_height: int = 64
    eyes_width: int = 128

    # Three separate DenseNet-121 instances are trained end-to-end from scratch.
    pretrained_backbones: bool = False
    densenet_memory_efficient: bool = True
    token_dim: int = 128
    seca_heads: int = 4
    seca_layers: int = 1
    seca_dropout: float = 0.20
    bilstm_hidden: int = 128
    bilstm_layers: int = 2
    temporal_dropout: float = 0.30

    batch_size: int = 2
    num_workers: int = 4
    max_epochs: int = 220
    learning_rate: float = 1.0e-4
    weight_decay: float = 1.0e-4
    gradient_clip_norm: float = 5.0
    amp: bool = True

    # Ordinary mean cross-entropy, matching the controlled architecture figure.
    label_smoothing: float = 0.0

    # Stop counting starts only at epoch 150. The score uses loss and macro-F1.
    early_stopping_start_epoch: int = 150
    early_stopping_patience: int = 20
    joint_loss_weight: float = 0.10
    joint_min_delta: float = 1.0e-4

    scheduler_factor: float = 0.5
    scheduler_patience: int = 8
    minimum_learning_rate: float = 1.0e-7

    # Position metadata may be native cache fields or an optional sidecar.
    require_position_metadata: bool = True

    def image_sizes(self) -> Dict[str, tuple[int, int]]:
        return {
            "global": (self.global_size, self.global_size),
            "face": (self.face_size, self.face_size),
            "eyes": (self.eyes_height, self.eyes_width),
        }

    def to_dict(self) -> dict:
        return asdict(self)
