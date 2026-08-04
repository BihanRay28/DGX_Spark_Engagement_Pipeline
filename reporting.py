"""Output folder layout, history files, learning curves, and confusion matrices."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from .config import TASKS
except ImportError:
    from config import TASKS


def make_output_folders(output_root: str | Path, run_name: str) -> dict[str, Path]:
    run = Path(output_root).expanduser().resolve() / run_name
    folders = {
        "run": run,
        "curves": run / "curves",
        "history": run / "history",
        "models": run / "models",
        "confusion_matrices": run / "confusion_matrices",
    }
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    return folders


def atomic_json_dump(payload: object, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
    os.replace(temporary, path)


def save_history(history: Sequence[dict], config: Mapping[str, object], folder: Path) -> None:
    atomic_json_dump({"config": dict(config), "epochs": list(history)}, folder / "history.json")
    rows = []
    for item in history:
        row = {
            "epoch": item["epoch"],
            "learning_rate": item["learning_rate"],
            "joint_score": item["joint_score"],
        }
        for split in ("train", "validation"):
            result = item[split]
            row[f"{split}_loss"] = result["loss"]
            row[f"{split}_mean_accuracy"] = result["mean_accuracy"]
            row[f"{split}_mean_macro_f1"] = result["mean_macro_f1"]
            for task in TASKS:
                for metric in ("loss", "accuracy", "macro_f1"):
                    row[f"{split}_{task}_{metric}"] = result["tasks"][task][metric]
        rows.append(row)
    if not rows:
        return
    path = folder / "history.csv"
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _style_axis(axis: plt.Axes, title: str, ylabel: str) -> None:
    axis.set_title(title)
    axis.set_xlabel("Epoch")
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, ncol=2)


def plot_history(history: Sequence[dict], folder: Path) -> None:
    if not history:
        return
    epochs = [item["epoch"] for item in history]
    colors = dict(zip(TASKS, ("#2878b5", "#e07a1f", "#7b4ab8", "#c23b4b")))

    for metric, ylabel in (
        ("loss", "Cross-entropy"),
        ("macro_f1", "Macro-F1"),
        ("accuracy", "Accuracy"),
    ):
        figure, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
        for axis, split in zip(axes, ("train", "validation")):
            for task in TASKS:
                values = [item[split]["tasks"][task][metric] for item in history]
                axis.plot(epochs, values, label=task.title(), color=colors[task], linewidth=1.8)
            _style_axis(axis, f"{split.title()} - all tasks", ylabel)
        figure.tight_layout()
        figure.savefig(folder / f"all_tasks_{metric}.png", dpi=180, bbox_inches="tight")
        plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for split, linestyle in (("train", "-"), ("validation", "--")):
        axes[0].plot(epochs, [item[split]["loss"] for item in history], linestyle, label=split.title())
        axes[1].plot(
            epochs,
            [item[split]["mean_macro_f1"] for item in history],
            linestyle,
            label=split.title(),
        )
        axes[2].plot(
            epochs,
            [item[split]["mean_accuracy"] for item in history],
            linestyle,
            label=split.title(),
        )
    _style_axis(axes[0], "Overall mean loss", "Cross-entropy")
    _style_axis(axes[1], "Overall mean macro-F1", "Macro-F1")
    _style_axis(axes[2], "Overall mean accuracy", "Accuracy")
    figure.tight_layout()
    figure.savefig(folder / "overall_mean_curves.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_confusion_matrices(result: Mapping[str, object], split: str, folder: Path) -> None:
    split_folder = folder / split
    split_folder.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        matrix = np.asarray(result["tasks"][task]["confusion_matrix"], dtype=np.int64)
        np.save(split_folder / f"{task}_confusion_matrix.npy", matrix)
        figure, axis = plt.subplots(figsize=(5.2, 4.5))
        image = axis.imshow(matrix, cmap="Blues")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        threshold = matrix.max() / 2.0 if matrix.size else 0.0
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(
                    column,
                    row,
                    str(matrix[row, column]),
                    ha="center",
                    va="center",
                    color="white" if matrix[row, column] > threshold else "black",
                )
        axis.set(
            title=f"{split.title()} - {task.title()}",
            xlabel="Predicted level",
            ylabel="True level",
            xticks=range(matrix.shape[1]),
            yticks=range(matrix.shape[0]),
        )
        figure.tight_layout()
        figure.savefig(split_folder / f"{task}_confusion_matrix.png", dpi=180, bbox_inches="tight")
        plt.close(figure)

