"""Atomic, resumable checkpoint handling for every DAiSEE experiment.

The baseline is an ``nn.ModuleDict`` and crop ablations are
``CropAblationModel`` instances, but both expose a normal ``state_dict``.  This
module therefore treats them uniformly and saves all state needed to continue
the same run safely: model, optimizer, scheduler, AMP scaler, epoch/history,
selection score, configuration snapshot, and random-number states.
"""

from __future__ import annotations

import math
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence

import numpy as np
import torch
from torch import nn


CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class RestoredCheckpoint:
    """Small, validated resume state returned after model state is loaded."""

    path: Path
    experiment: str
    epoch: int
    best_metric: float
    epochs_without_improvement: int
    history: list[dict[str, Any]]
    configuration: dict[str, Any]


def _require_nonnegative_int(name: str, value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")
    return value


def _require_finite_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite float, got {value!r}.")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite, got {converted}.")
    return converted


def capture_rng_state() -> dict[str, Any]:
    """Capture all local RNG streams relevant to a resumed PyTorch process."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """Restore a checkpoint's RNG state when all expected fields are present."""
    if not isinstance(state, Mapping):
        raise TypeError(f"rng_state must be a mapping, received {type(state).__name__}.")
    required = ("python", "numpy", "torch_cpu")
    missing = [key for key in required if key not in state]
    if missing:
        raise ValueError("Checkpoint RNG state is missing field(s): " + ", ".join(missing) + ".")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch_cpu_state = state["torch_cpu"]
    if not isinstance(torch_cpu_state, torch.Tensor) or torch_cpu_state.dtype != torch.uint8:
        raise TypeError("Checkpoint torch_cpu RNG state must be a torch.uint8 tensor.")
    torch.set_rng_state(torch_cpu_state)
    if torch.cuda.is_available() and "torch_cuda_all" in state:
        cuda_state = state["torch_cuda_all"]
        if not isinstance(cuda_state, (list, tuple)):
            raise TypeError("Checkpoint torch_cuda_all RNG state must be a sequence of tensors.")
        torch.cuda.set_rng_state_all(list(cuda_state))


def build_checkpoint_payload(
    *,
    experiment: str,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None,
    scaler: Any | None,
    best_metric: float,
    epochs_without_improvement: int,
    history: Sequence[Mapping[str, Any]],
    configuration: Mapping[str, Any],
) -> dict[str, Any]:
    """Build one complete state payload without writing it yet."""
    if not isinstance(experiment, str) or not experiment.strip():
        raise ValueError("experiment must be a non-empty string.")
    completed_epoch = _require_nonnegative_int("epoch", epoch)
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be nn.Module, received {type(model).__name__}.")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError(
            "optimizer must be torch.optim.Optimizer, received "
            f"{type(optimizer).__name__}."
        )
    if not isinstance(configuration, Mapping):
        raise TypeError(
            "configuration must be a serializable mapping, received "
            f"{type(configuration).__name__}."
        )

    return {
        "checkpoint_version": CHECKPOINT_VERSION,
        "experiment": experiment.strip().lower(),
        "epoch": completed_epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": None if scheduler is None else scheduler.state_dict(),
        "scaler_state": None if scaler is None else scaler.state_dict(),
        "best_metric": _require_finite_float("best_metric", best_metric),
        "epochs_without_improvement": _require_nonnegative_int(
            "epochs_without_improvement", epochs_without_improvement
        ),
        "history": [dict(item) for item in history],
        "configuration": dict(configuration),
        "rng_state": capture_rng_state(),
    }


def atomic_torch_save(payload: Mapping[str, Any], path: str | Path) -> Path:
    """Write one checkpoint atomically so an interrupted save never corrupts it."""
    if not isinstance(payload, Mapping):
        raise TypeError(f"payload must be a mapping, received {type(payload).__name__}.")
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(dict(payload), temporary)
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def _torch_load_checkpoint(path: Path) -> Mapping[str, Any]:
    """Load a checkpoint saved by this module from a trusted local path."""
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        # Compatibility with older PyTorch releases that have no weights_only flag.
        loaded = torch.load(path, map_location="cpu")
    if not isinstance(loaded, Mapping):
        raise TypeError(
            f"Checkpoint {path} must contain a mapping, received {type(loaded).__name__}."
        )
    return loaded


def _move_optimizer_state_to_model_device(
    optimizer: torch.optim.Optimizer,
    model: nn.Module,
) -> None:
    """Move restored optimizer-state tensors beside their model parameters."""
    try:
        model_device = next(model.parameters()).device
    except StopIteration as error:
        raise ValueError("Cannot restore optimizer state for a parameterless model.") from error
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device=model_device)


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    expected_experiment: str | None = None,
    restore_random_states: bool = False,
    strict: bool = True,
) -> RestoredCheckpoint:
    """Restore a saved state, rejecting experiment/configuration mix-ups early.

    Only pass trusted checkpoints created by this project.  PyTorch checkpoints
    are Python serializations and should never be loaded from an unknown source.
    """
    checkpoint_path = Path(path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be nn.Module, received {type(model).__name__}.")
    if not isinstance(strict, bool):
        raise TypeError(f"strict must be bool, received {type(strict).__name__}.")

    payload = _torch_load_checkpoint(checkpoint_path)
    required = (
        "checkpoint_version",
        "experiment",
        "epoch",
        "model_state",
        "best_metric",
        "epochs_without_improvement",
        "history",
        "configuration",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(
            f"Checkpoint {checkpoint_path} is missing required field(s): {', '.join(missing)}."
        )
    if payload["checkpoint_version"] != CHECKPOINT_VERSION:
        raise ValueError(
            f"Checkpoint version {payload['checkpoint_version']!r} is incompatible with "
            f"engine version {CHECKPOINT_VERSION}."
        )
    if not isinstance(payload["experiment"], str):
        raise TypeError("Checkpoint experiment must be a string.")
    checkpoint_experiment = payload["experiment"].strip().lower()
    if expected_experiment is not None:
        normalized_expected = expected_experiment.strip().lower()
        if checkpoint_experiment != normalized_expected:
            raise ValueError(
                f"Checkpoint experiment {checkpoint_experiment!r} does not match requested "
                f"experiment {normalized_expected!r}."
            )

    model_state = payload["model_state"]
    if not isinstance(model_state, Mapping):
        raise TypeError("Checkpoint model_state must be a state-dict mapping.")
    model.load_state_dict(model_state, strict=strict)

    if optimizer is not None:
        if "optimizer_state" not in payload or not isinstance(payload["optimizer_state"], Mapping):
            raise ValueError("Checkpoint has no optimizer_state required for resume.")
        optimizer.load_state_dict(payload["optimizer_state"])
        _move_optimizer_state_to_model_device(optimizer, model)
    if scheduler is not None and payload.get("scheduler_state") is not None:
        scheduler.load_state_dict(payload["scheduler_state"])
    if scaler is not None and payload.get("scaler_state") is not None:
        scaler.load_state_dict(payload["scaler_state"])
    if restore_random_states:
        if "rng_state" not in payload:
            raise ValueError("Checkpoint has no rng_state required for deterministic resume.")
        restore_rng_state(payload["rng_state"])

    history = payload["history"]
    configuration = payload["configuration"]
    if not isinstance(history, list) or any(not isinstance(item, Mapping) for item in history):
        raise TypeError("Checkpoint history must be a list of metric mappings.")
    if not isinstance(configuration, Mapping):
        raise TypeError("Checkpoint configuration must be a mapping.")
    return RestoredCheckpoint(
        path=checkpoint_path,
        experiment=checkpoint_experiment,
        epoch=_require_nonnegative_int("checkpoint epoch", payload["epoch"]),
        best_metric=_require_finite_float("checkpoint best_metric", payload["best_metric"]),
        epochs_without_improvement=_require_nonnegative_int(
            "checkpoint epochs_without_improvement", payload["epochs_without_improvement"]
        ),
        history=[dict(item) for item in history],
        configuration=dict(configuration),
    )


def resolve_resume_checkpoint(
    resume: str | Path | None,
    *,
    output_dir: str | Path,
    latest_filename: str = "latest_checkpoint.pt",
) -> Path | None:
    """Resolve ``auto``/``none``/explicit resume choices without hidden guesses."""
    output_path = Path(output_dir).expanduser().resolve()
    if resume is None:
        return None
    if isinstance(resume, Path):
        candidate = resume.expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"Requested resume checkpoint does not exist: {candidate}")
        return candidate
    if not isinstance(resume, str):
        raise TypeError(
            "resume must be None, a checkpoint path, or 'auto'/'none'; received "
            f"{type(resume).__name__}."
        )
    normalized = resume.strip().lower()
    if normalized in {"", "none", "false", "no", "off"}:
        return None
    if normalized == "auto":
        candidate = output_path / latest_filename
        return candidate if candidate.is_file() else None
    candidate = Path(resume).expanduser().resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"Requested resume checkpoint does not exist: {candidate}")
    return candidate


__all__ = [
    "CHECKPOINT_VERSION",
    "RestoredCheckpoint",
    "atomic_torch_save",
    "build_checkpoint_payload",
    "capture_rng_state",
    "load_checkpoint",
    "resolve_resume_checkpoint",
    "restore_rng_state",
]
