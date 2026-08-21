"""Temporally ordered segment sampling for DAiSEE clips."""

from __future__ import annotations

import numpy as np


def sample_segment_indices(
    num_frames: int,
    num_samples: int = 10,
    *,
    training: bool,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample one ordered frame from each equal temporal segment.

    Training selects a random frame per segment. Validation and test select the
    segment centre. If a clip contains fewer frames than requested, indices are
    repeated while preserving temporal order.
    """
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")

    segment_starts = np.floor(
        np.arange(num_samples, dtype=np.float64) * num_frames / num_samples
    ).astype(np.int64)
    segment_ends = np.floor(
        np.arange(1, num_samples + 1, dtype=np.float64) * num_frames / num_samples
    ).astype(np.int64)

    indices = np.empty(num_samples, dtype=np.int64)
    if training:
        rng = rng if rng is not None else np.random.default_rng()
        for position, (start, end) in enumerate(zip(segment_starts, segment_ends)):
            indices[position] = (
                rng.integers(start, end, endpoint=False)
                if end > start
                else min(start, num_frames - 1)
            )
    else:
        indices = np.floor(
            (np.arange(num_samples, dtype=np.float64) + 0.5)
            * num_frames
            / num_samples
        ).astype(np.int64)

    return np.clip(indices, 0, num_frames - 1)
