"""Validated experiment presets for the DAiSEE training entry point.

The architecture modules deliberately contain no training policy.  This file
is the single source of truth for run length, frame count, regularization, and
DataLoader sizing so A1, A2, and A3 cannot silently drift apart.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Final


_EXPERIMENTS: Final[tuple[str, ...]] = ("b1", "a1", "a2", "a3")


@dataclass(frozen=True)
class ExperimentPreset:
    """Complete, validated defaults for one experiment.

    ``epochs`` is the maximum run length.  ``minimum_epochs`` is the warm-up
    period during which validation improvements are tracked but early-stopping
    patience is not counted.
    """

    experiment: str
    epochs: int
    minimum_epochs: int
    batch_size: int
    num_frames: int
    learning_rate: float
    weight_decay: float
    dropout: float
    rotation_degrees: float
    num_workers: int
    prefetch_factor: int
    gradient_accumulation_steps: int
    gradient_clip_norm: float
    early_stopping_patience: int | None
    early_stopping_min_delta: float

    def __post_init__(self) -> None:
        normalized = self.experiment.strip().lower() if isinstance(self.experiment, str) else ""
        if normalized not in _EXPERIMENTS:
            raise ValueError(
                f"experiment must be one of {_EXPERIMENTS}, received {self.experiment!r}."
            )
        self._require_positive_int("epochs", self.epochs)
        self._require_nonnegative_int("minimum_epochs", self.minimum_epochs)
        if self.minimum_epochs > self.epochs:
            raise ValueError(
                "minimum_epochs cannot exceed epochs; received "
                f"{self.minimum_epochs} > {self.epochs}."
            )
        self._require_positive_int("batch_size", self.batch_size)
        self._require_positive_int("num_frames", self.num_frames)
        self._require_positive_float("learning_rate", self.learning_rate)
        self._require_nonnegative_float("weight_decay", self.weight_decay)
        self._require_probability("dropout", self.dropout)
        self._require_nonnegative_float("rotation_degrees", self.rotation_degrees)
        if float(self.rotation_degrees) > 180.0:
            raise ValueError("rotation_degrees must be at most 180 degrees.")
        self._require_nonnegative_int("num_workers", self.num_workers)
        self._require_positive_int("prefetch_factor", self.prefetch_factor)
        self._require_positive_int(
            "gradient_accumulation_steps", self.gradient_accumulation_steps
        )
        self._require_nonnegative_float("gradient_clip_norm", self.gradient_clip_norm)
        if self.early_stopping_patience is not None:
            self._require_positive_int(
                "early_stopping_patience", self.early_stopping_patience
            )
        self._require_nonnegative_float(
            "early_stopping_min_delta", self.early_stopping_min_delta
        )

    @staticmethod
    def _require_positive_int(name: str, value: int) -> None:
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}.")

    @staticmethod
    def _require_nonnegative_int(name: str, value: int) -> None:
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")

    @staticmethod
    def _require_positive_float(name: str, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0.0:
            raise ValueError(f"{name} must be a positive number, got {value!r}.")

    @staticmethod
    def _require_nonnegative_float(name: str, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) < 0.0:
            raise ValueError(f"{name} must be a non-negative number, got {value!r}.")

    @staticmethod
    def _require_probability(name: str, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a float in [0, 1), got {value!r}.")
        if not 0.0 <= float(value) < 1.0:
            raise ValueError(f"{name} must be in [0, 1), got {value!r}.")

    @property
    def normalized_experiment(self) -> str:
        return self.experiment.strip().lower()

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values["experiment"] = self.normalized_experiment
        return values


_SHARED_CROP_PRESET: Final[dict[str, Any]] = {
    # A hard maximum keeps unattended DGX runs bounded.  Early stopping cannot
    # activate until all 150 required epochs have completed.
    "epochs": 300,
    "minimum_epochs": 150,
    "batch_size": 4,
    "num_frames": 15,
    "learning_rate": 1.0e-4,
    # torch.optim.Adam uses coupled weight decay, i.e. an L2 penalty.
    "weight_decay": 1.0e-4,
    "dropout": 0.50,
    "rotation_degrees": 10.0,
    "num_workers": 8,
    "prefetch_factor": 2,
    "gradient_accumulation_steps": 1,
    "gradient_clip_norm": 5.0,
    "early_stopping_patience": 10,
    "early_stopping_min_delta": 1.0e-4,
}


def default_experiment_preset(experiment: str) -> ExperimentPreset:
    """Return an independent validated preset for ``b1`` or A1/A2/A3."""

    normalized = experiment.strip().lower() if isinstance(experiment, str) else ""
    if normalized in {"a1", "a2", "a3"}:
        return ExperimentPreset(experiment=normalized, **_SHARED_CROP_PRESET)
    if normalized == "b1":
        # Preserve the historical baseline.  The supervisor's new policy is
        # specifically for the three crop ablations.
        return ExperimentPreset(
            experiment="b1",
            epochs=150,
            minimum_epochs=0,
            batch_size=8,
            num_frames=10,
            learning_rate=1.0e-4,
            weight_decay=1.0e-4,
            dropout=0.10,
            rotation_degrees=0.0,
            num_workers=8,
            prefetch_factor=2,
            gradient_accumulation_steps=1,
            gradient_clip_norm=5.0,
            early_stopping_patience=15,
            early_stopping_min_delta=1.0e-4,
        )
    raise ValueError(f"Unknown experiment {experiment!r}; expected one of: {_EXPERIMENTS}")


__all__ = ["ExperimentPreset", "default_experiment_preset"]
