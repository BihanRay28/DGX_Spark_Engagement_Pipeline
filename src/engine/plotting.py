"""Persistent histories, DAiSEE confusion artifacts, and training figures.

The engine writes simple CSV/JSON files first; plots are a convenient rendering
of the same saved numbers, never the only record of an experiment.  That keeps
the DGX run useful even if matplotlib is unavailable in a minimal environment.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from src.data.daisee_dataset import TARGET_ORDER

from .metrics import NUM_CLASSES, NUM_TASKS


def _atomic_text_write(path: Path, content: str) -> Path:
    """Atomically replace one UTF-8 text artifact in its destination directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)
    return path


def write_json(path: str | Path, payload: Any) -> Path:
    """Write a human-readable JSON artifact, rejecting non-serializable state."""
    destination = Path(path).expanduser().resolve()
    content = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    return _atomic_text_write(destination, content + "\n")


def _validate_history(history: Sequence[Mapping[str, Any]]) -> None:
    if not isinstance(history, Sequence):
        raise TypeError(f"history must be a sequence, received {type(history).__name__}.")
    for index, row in enumerate(history):
        if not isinstance(row, Mapping):
            raise TypeError(f"history[{index}] must be a mapping, received {type(row).__name__}.")
        missing = [key for key in ("epoch", "learning_rate", "train", "validation") if key not in row]
        if missing:
            raise ValueError(f"history[{index}] is missing field(s): {', '.join(missing)}.")
        for split in ("train", "validation"):
            split_metrics = row[split]
            if not isinstance(split_metrics, Mapping):
                raise TypeError(f"history[{index}][{split!r}] must be a metrics mapping.")
            for key in ("loss", "mean_macro_f1", "mean_accuracy", "tasks"):
                if key not in split_metrics:
                    raise ValueError(f"history[{index}][{split!r}] is missing {key!r}.")
            if not isinstance(split_metrics["tasks"], Mapping):
                raise TypeError(f"history[{index}][{split!r}]['tasks'] must be a mapping.")
            missing_tasks = [task for task in TARGET_ORDER if task not in split_metrics["tasks"]]
            if missing_tasks:
                raise ValueError(
                    f"history[{index}][{split!r}] is missing DAiSEE task(s): {missing_tasks}."
                )


def _flatten_history_row(row: Mapping[str, Any]) -> dict[str, object]:
    """Flatten nested epoch metrics into one spreadsheet-friendly CSV row."""
    flattened: dict[str, object] = {
        "epoch": row["epoch"],
        "learning_rate": row["learning_rate"],
    }
    for split in ("train", "validation"):
        split_metrics = row[split]
        flattened[f"{split}_loss"] = split_metrics["loss"]
        flattened[f"{split}_mean_macro_f1"] = split_metrics["mean_macro_f1"]
        flattened[f"{split}_mean_accuracy"] = split_metrics["mean_accuracy"]
        for task_name in TARGET_ORDER:
            task_metrics = split_metrics["tasks"][task_name]
            for metric_name in ("loss", "accuracy", "macro_f1", "weighted_f1"):
                flattened[f"{split}_{task_name}_{metric_name}"] = task_metrics[metric_name]
    return flattened


def write_training_history(
    history: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Write ``training_history.json`` and ``training_history.csv`` atomically."""
    _validate_history(history)
    destination = Path(output_dir).expanduser().resolve()
    json_path = write_json(destination / "training_history.json", list(history))
    rows = [_flatten_history_row(row) for row in history]

    csv_path = destination / "training_history.csv"
    if not rows:
        return json_path, _atomic_text_write(csv_path, "epoch,learning_rate\n")
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        prefix=f".{csv_path.name}.",
        suffix=".tmp",
        dir=destination,
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, csv_path)
    return json_path, csv_path


def _validate_confusions(confusions: Tensor) -> Tensor:
    if not isinstance(confusions, Tensor):
        raise TypeError(
            "confusions must be a torch.Tensor [4, 4, 4], received "
            f"{type(confusions).__name__}."
        )
    expected_shape = (NUM_TASKS, NUM_CLASSES, NUM_CLASSES)
    if tuple(confusions.shape) != expected_shape:
        raise ValueError(
            "confusions must have shape [task, true_class, predicted_class] "
            f"{expected_shape}, received {tuple(confusions.shape)}."
        )
    if confusions.dtype != torch.long:
        raise TypeError(f"confusions must use torch.long counts, received {confusions.dtype}.")
    if bool((confusions < 0).any()):
        raise ValueError("confusion matrices cannot contain negative counts.")
    return confusions.detach().to(device="cpu", dtype=torch.long)


def _write_confusion_csv(path: Path, matrix: Tensor, *, normalized: bool) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            writer = csv.writer(handle)
            writer.writerow(["target/prediction", *range(NUM_CLASSES)])
            for target_level in range(NUM_CLASSES):
                values = matrix[target_level].tolist()
                if normalized:
                    writer.writerow([target_level, *(f"{float(value):.8f}" for value in values)])
                else:
                    writer.writerow([target_level, *(int(value) for value in values)])
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)
    return path


def _row_normalize(counts: Tensor) -> Tensor:
    denominator = counts.sum(dim=1, keepdim=True).to(dtype=torch.float64)
    return torch.where(
        denominator > 0,
        counts.to(dtype=torch.float64) / denominator.clamp_min(1.0),
        torch.zeros_like(counts, dtype=torch.float64),
    )


def write_confusion_artifacts(
    confusions: Tensor,
    *,
    output_dir: str | Path,
    prefix: str,
) -> dict[str, Path]:
    """Write per-task count and row-normalized confusion CSVs.

    ``prefix`` should identify the checkpoint/split, e.g. ``validation_latest``,
    ``best_validation``, or ``test``.  The resulting names are compatible with
    the earlier DAiSEE result convention such as
    ``best_validation_boredom_counts.csv``.
    """
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("prefix must be a non-empty filename-safe description.")
    normalized_prefix = prefix.strip().replace(" ", "_")
    counts = _validate_confusions(confusions)
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}
    for task_index, task_name in enumerate(TARGET_ORDER):
        task_slug = task_name.lower()
        count_path = destination / f"{normalized_prefix}_{task_slug}_counts.csv"
        normalized_path = destination / f"{normalized_prefix}_{task_slug}_normalized.csv"
        artifacts[f"{task_slug}_counts"] = _write_confusion_csv(
            count_path, counts[task_index], normalized=False
        )
        artifacts[f"{task_slug}_normalized"] = _write_confusion_csv(
            normalized_path,
            _row_normalize(counts[task_index]),
            normalized=True,
        )
    return artifacts


def _try_import_pyplot():
    try:
        import matplotlib.pyplot as plt

        return plt
    except ImportError:
        warnings.warn(
            "matplotlib is not installed; numeric CSV/JSON artifacts were saved but plots "
            "were skipped.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


def _save_figure(figure: Any, base_path: Path) -> tuple[Path, Path]:
    """Save a rendered plot as both paper-ready PDF and quick-view PNG."""
    png_path = base_path.with_suffix(".png")
    pdf_path = base_path.with_suffix(".pdf")
    figure.savefig(png_path, dpi=180, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    return png_path, pdf_path


def plot_training_curves(
    history: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
) -> dict[str, tuple[Path, Path]]:
    """Render total-loss, mean-metric, and per-task-loss curves from history."""
    _validate_history(history)
    if not history:
        return {}
    plt = _try_import_pyplot()
    if plt is None:
        return {}

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    epochs = [int(row["epoch"]) for row in history]
    generated: dict[str, tuple[Path, Path]] = {}

    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    axis.plot(epochs, [row["train"]["loss"] for row in history], label="Train", linewidth=2)
    axis.plot(
        epochs,
        [row["validation"]["loss"] for row in history],
        label="Validation",
        linewidth=2,
    )
    axis.set(title="Mean four-task cross-entropy", xlabel="Epoch", ylabel="Loss")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    generated["loss_cost_curve"] = _save_figure(figure, destination / "loss_cost_curve")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    for split, label in (("train", "Train"), ("validation", "Validation")):
        axes[0].plot(
            epochs,
            [row[split]["mean_macro_f1"] for row in history],
            label=label,
            linewidth=2,
        )
        axes[1].plot(
            epochs,
            [row[split]["mean_accuracy"] for row in history],
            label=label,
            linewidth=2,
        )
    axes[0].set(title="Mean macro-F1", xlabel="Epoch", ylabel="Macro-F1", ylim=(0.0, 1.0))
    axes[1].set(title="Mean task accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0.0, 1.0))
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    generated["mean_metric_curves"] = _save_figure(figure, destination / "mean_metric_curves")
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), sharex=True)
    for task_index, task_name in enumerate(TARGET_ORDER):
        axis = axes.flat[task_index]
        for split, label in (("train", "Train"), ("validation", "Validation")):
            axis.plot(
                epochs,
                [row[split]["tasks"][task_name]["loss"] for row in history],
                label=label,
                linewidth=1.8,
            )
        axis.set(title=f"{task_name} cross-entropy", xlabel="Epoch", ylabel="Loss")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    generated["task_loss_curves"] = _save_figure(figure, destination / "task_loss_curves")
    plt.close(figure)
    return generated


def plot_confusion_matrices(
    confusions: Tensor,
    *,
    output_dir: str | Path,
    prefix: str,
) -> dict[str, tuple[Path, Path]]:
    """Render count and row-normalized 2x2 panels for all four DAiSEE tasks."""
    counts = _validate_confusions(confusions)
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("prefix must be a non-empty filename-safe description.")
    plt = _try_import_pyplot()
    if plt is None:
        return {}
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    normalized_prefix = prefix.strip().replace(" ", "_")
    generated: dict[str, tuple[Path, Path]] = {}

    for mode, matrices, colorbar_label, value_format in (
        ("counts", counts.to(dtype=torch.float64), "Count", "{:.0f}"),
        ("normalized", torch.stack([_row_normalize(matrix) for matrix in counts]), "Row fraction", "{:.2f}"),
    ):
        figure, axes = plt.subplots(2, 2, figsize=(10.0, 8.0), constrained_layout=True)
        image = None
        for task_index, task_name in enumerate(TARGET_ORDER):
            axis = axes.flat[task_index]
            matrix = matrices[task_index].numpy()
            image = axis.imshow(matrix, cmap="Blues", vmin=0.0, vmax=(1.0 if mode == "normalized" else None))
            axis.set(
                title=task_name,
                xlabel="Predicted level",
                ylabel="True level",
                xticks=range(NUM_CLASSES),
                yticks=range(NUM_CLASSES),
            )
            for true_level in range(NUM_CLASSES):
                for predicted_level in range(NUM_CLASSES):
                    value = matrix[true_level, predicted_level]
                    color = "white" if image.norm(value) > 0.55 else "black"
                    axis.text(
                        predicted_level,
                        true_level,
                        value_format.format(value),
                        ha="center",
                        va="center",
                        color=color,
                        fontsize=9,
                    )
        assert image is not None
        figure.colorbar(image, ax=axes.ravel().tolist(), shrink=0.82, label=colorbar_label)
        figure.suptitle(f"{normalized_prefix.replace('_', ' ').title()} DAiSEE confusion matrices")
        generated[mode] = _save_figure(
            figure, destination / f"{normalized_prefix}_confusion_{mode}"
        )
        plt.close(figure)
    return generated


__all__ = [
    "plot_confusion_matrices",
    "plot_training_curves",
    "write_confusion_artifacts",
    "write_json",
    "write_training_history",
]
