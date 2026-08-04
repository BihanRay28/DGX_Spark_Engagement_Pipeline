"""Loss and dependency-light multiclass metrics for four DAiSEE tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np
import torch
from torch.nn import functional as F

try:
    from .config import TASKS
except ImportError:
    from config import TASKS


def multitask_cross_entropy(
    logits: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    task_losses = {
        task: F.cross_entropy(
            logits[task], labels[:, task_index], label_smoothing=label_smoothing
        )
        for task_index, task in enumerate(TASKS)
    }
    total = torch.stack(list(task_losses.values())).mean()
    return total, task_losses


def confusion_matrix(targets: np.ndarray, predictions: np.ndarray, classes: int) -> np.ndarray:
    encoded = targets.astype(np.int64) * classes + predictions.astype(np.int64)
    return np.bincount(encoded, minlength=classes * classes).reshape(classes, classes)


def metrics_from_confusion(matrix: np.ndarray) -> tuple[float, float]:
    true_positive = np.diag(matrix).astype(np.float64)
    precision_denominator = matrix.sum(axis=0).astype(np.float64)
    recall_denominator = matrix.sum(axis=1).astype(np.float64)
    precision = np.divide(
        true_positive,
        precision_denominator,
        out=np.zeros_like(true_positive),
        where=precision_denominator > 0,
    )
    recall = np.divide(
        true_positive,
        recall_denominator,
        out=np.zeros_like(true_positive),
        where=recall_denominator > 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(true_positive),
        where=(precision + recall) > 0,
    )
    accuracy = float(true_positive.sum() / max(matrix.sum(), 1))
    return accuracy, float(np.mean(f1))


@dataclass
class EpochAccumulator:
    num_classes: int
    sample_count: int = 0
    total_loss_sum: float = 0.0
    task_loss_sums: Dict[str, float] = field(
        default_factory=lambda: {task: 0.0 for task in TASKS}
    )
    predictions: Dict[str, list[np.ndarray]] = field(
        default_factory=lambda: {task: [] for task in TASKS}
    )
    targets: Dict[str, list[np.ndarray]] = field(
        default_factory=lambda: {task: [] for task in TASKS}
    )

    def update(
        self,
        total_loss: torch.Tensor,
        task_losses: Dict[str, torch.Tensor],
        logits: Dict[str, torch.Tensor],
        labels: torch.Tensor,
    ) -> None:
        batch_size = int(labels.shape[0])
        self.sample_count += batch_size
        self.total_loss_sum += float(total_loss.detach().item()) * batch_size
        for task_index, task in enumerate(TASKS):
            self.task_loss_sums[task] += float(task_losses[task].detach().item()) * batch_size
            self.predictions[task].append(
                logits[task].detach().argmax(dim=1).cpu().numpy().astype(np.int64)
            )
            self.targets[task].append(
                labels[:, task_index].detach().cpu().numpy().astype(np.int64)
            )

    @property
    def running_loss(self) -> float:
        return self.total_loss_sum / max(self.sample_count, 1)

    def compute(self) -> dict:
        if self.sample_count == 0:
            raise RuntimeError("No samples accumulated")
        task_metrics: Dict[str, dict] = {}
        for task in TASKS:
            predictions = np.concatenate(self.predictions[task])
            targets = np.concatenate(self.targets[task])
            matrix = confusion_matrix(targets, predictions, self.num_classes)
            accuracy, macro_f1 = metrics_from_confusion(matrix)
            task_metrics[task] = {
                "loss": self.task_loss_sums[task] / self.sample_count,
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "confusion_matrix": matrix.tolist(),
            }
        return {
            "loss": self.total_loss_sum / self.sample_count,
            "mean_accuracy": float(np.mean([task_metrics[t]["accuracy"] for t in TASKS])),
            "mean_macro_f1": float(np.mean([task_metrics[t]["macro_f1"] for t in TASKS])),
            "tasks": task_metrics,
            "samples": self.sample_count,
        }

