"""Loss and metric contracts for the crop-based DAiSEE experiments.

The current controlled experiment has exactly one supervision rule for every
model family (``b1``, ``a1``, ``a2``, and ``a3``)::

    L = (CE(Engagement) + CE(Boredom) + CE(Confusion) + CE(Frustration)) / 4

There is deliberately no focal loss, ordinal loss, auxiliary loss, label
smoothing, or implicit class weighting in this module.  Keeping the objective
in one small file prevents the baseline and crop ablations from being trained
against slightly different objectives by accident.

All public boundaries validate the fixed DAiSEE layout before a low-level
PyTorch error can obscure the cause:

    logits:  floating [B, 4, 4], axes [batch, task, class]
    targets: int64    [B, 4], values 0..3

The task axis is always ``TARGET_ORDER`` and the confusion-matrix convention is
``[true_class, predicted_class]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.data.daisee_dataset import TARGET_ORDER


NUM_TASKS: Final[int] = len(TARGET_ORDER)
NUM_CLASSES: Final[int] = 4
_SUPPORTED_LOGIT_DTYPES: Final[tuple[torch.dtype, ...]] = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
)


@dataclass(frozen=True)
class MultiTaskLossOutput:
    """The scalar training objective and its four unweighted components.

    Attributes:
        total_loss: Scalar tensor equal to the arithmetic mean of the four
            ordinary cross-entropies.
        task_losses: Floating tensor ``[4]`` in ``TARGET_ORDER``.  Each entry
            is the mean loss for its task over the current batch.
    """

    total_loss: Tensor
    task_losses: Tensor


@dataclass(frozen=True)
class TaskMetrics:
    """Metrics for one four-level DAiSEE task over a complete epoch."""

    loss: float
    accuracy: float
    macro_f1: float
    weighted_f1: float
    precision_per_class: tuple[float, float, float, float]
    recall_per_class: tuple[float, float, float, float]
    f1_per_class: tuple[float, float, float, float]
    support_per_class: tuple[int, int, int, int]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready representation with no tensors left inside."""
        return {
            "loss": self.loss,
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "weighted_f1": self.weighted_f1,
            "precision_per_class": list(self.precision_per_class),
            "recall_per_class": list(self.recall_per_class),
            "f1_per_class": list(self.f1_per_class),
            "support_per_class": list(self.support_per_class),
        }


@dataclass(frozen=True)
class EpochMetrics:
    """Loss and task metrics accumulated across one complete data split."""

    loss: float
    mean_macro_f1: float
    mean_accuracy: float
    samples: int
    tasks: dict[str, TaskMetrics]

    def to_dict(self) -> dict[str, object]:
        """Return a stable JSON-ready result for history and checkpoints."""
        return {
            "loss": self.loss,
            "mean_macro_f1": self.mean_macro_f1,
            "mean_accuracy": self.mean_accuracy,
            "samples": self.samples,
            "tasks": {task: self.tasks[task].to_dict() for task in TARGET_ORDER},
        }


def _validate_logits_and_targets(logits: Tensor, targets: Tensor) -> tuple[int, torch.device]:
    """Validate the fixed loss contract and return batch size plus device."""
    if not isinstance(logits, Tensor):
        raise TypeError(
            "logits must be a torch.Tensor with shape [B, 4, 4]; received "
            f"{type(logits).__name__}."
        )
    if logits.ndim != 3:
        raise ValueError(
            "logits must have DAiSEE shape [B, 4, 4] with axes "
            "[batch, task, class]; received "
            f"{tuple(logits.shape)}."
        )
    if logits.shape[0] <= 0 or tuple(logits.shape[1:]) != (NUM_TASKS, NUM_CLASSES):
        raise ValueError(
            "logits must have shape [B, 4, 4] with B > 0; received "
            f"{tuple(logits.shape)}."
        )
    if logits.dtype not in _SUPPORTED_LOGIT_DTYPES:
        allowed = ", ".join(str(dtype) for dtype in _SUPPORTED_LOGIT_DTYPES)
        raise TypeError(
            "logits must use an AMP-compatible floating dtype "
            f"({allowed}); received {logits.dtype}."
        )
    if not isinstance(targets, Tensor):
        raise TypeError(
            "targets must be a torch.int64 tensor with shape [B, 4]; received "
            f"{type(targets).__name__}."
        )
    if tuple(targets.shape) != (logits.shape[0], NUM_TASKS):
        raise ValueError(
            "targets must align with logits as [B, 4]; received "
            f"{tuple(targets.shape)} for logits {tuple(logits.shape)}."
        )
    if targets.dtype != torch.int64:
        raise TypeError(
            "targets must use torch.int64 from the DAiSEE loader; received "
            f"{targets.dtype}. Do not cast labels to float for cross-entropy."
        )
    if targets.device != logits.device:
        raise RuntimeError(
            "logits and targets must be on the same device; logits are on "
            f"{logits.device}, targets are on {targets.device}."
        )
    if bool(((targets < 0) | (targets >= NUM_CLASSES)).any()):
        bad = torch.unique(targets[(targets < 0) | (targets >= NUM_CLASSES)]).tolist()
        raise ValueError(
            f"DAiSEE targets must be integers in [0, 3]; found invalid value(s) {bad}."
        )
    return int(logits.shape[0]), logits.device


class MultiTaskCrossEntropy(nn.Module):
    """Plain mean cross-entropy over the four fixed DAiSEE targets.

    Loss arithmetic is intentionally explicit instead of flattening the task
    and class axes.  That makes a future label-order mistake fail at this
    boundary, rather than silently optimising the wrong task/class pairing.
    """

    def forward(self, logits: Tensor, targets: Tensor) -> MultiTaskLossOutput:
        """Calculate ``[CE(E), CE(B), CE(C), CE(F)].mean()`` exactly."""
        _validate_logits_and_targets(logits, targets)

        # Cross entropy is evaluated in FP32 for numerical stability under
        # CUDA BF16/FP16 autocast.  This is the intentional loss boundary;
        # model features and logits otherwise retain their normal AMP flow.
        loss_logits = logits.float()
        per_task_losses = torch.stack(
            [
                F.cross_entropy(loss_logits[:, task_index, :], targets[:, task_index])
                for task_index in range(NUM_TASKS)
            ]
        )
        return MultiTaskLossOutput(
            total_loss=per_task_losses.mean(),
            task_losses=per_task_losses,
        )


def _task_metrics_from_confusion(confusion: Tensor, *, loss: float) -> TaskMetrics:
    """Compute zero-division-safe metrics from one ``[true, predicted]`` matrix."""
    if not isinstance(confusion, Tensor) or tuple(confusion.shape) != (NUM_CLASSES, NUM_CLASSES):
        raise ValueError(
            "confusion must have shape [4, 4] in [true, predicted] order; "
            f"received {getattr(confusion, 'shape', None)}."
        )
    if confusion.dtype != torch.long:
        raise TypeError(f"confusion must use torch.long counts, received {confusion.dtype}.")

    counts = confusion.to(dtype=torch.float64)
    true_positive = counts.diag()
    support = counts.sum(dim=1)
    predicted = counts.sum(dim=0)
    precision = torch.where(predicted > 0, true_positive / predicted, torch.zeros_like(true_positive))
    recall = torch.where(support > 0, true_positive / support, torch.zeros_like(true_positive))
    denominator = precision + recall
    f1 = torch.where(
        denominator > 0,
        2.0 * precision * recall / denominator,
        torch.zeros_like(denominator),
    )
    total = support.sum()
    if total <= 0:
        raise RuntimeError("A task confusion matrix cannot be empty at epoch end.")

    return TaskMetrics(
        loss=float(loss),
        accuracy=float(true_positive.sum() / total),
        macro_f1=float(f1.mean()),
        weighted_f1=float((f1 * support).sum() / total),
        precision_per_class=tuple(float(value) for value in precision.tolist()),  # type: ignore[arg-type]
        recall_per_class=tuple(float(value) for value in recall.tolist()),  # type: ignore[arg-type]
        f1_per_class=tuple(float(value) for value in f1.tolist()),  # type: ignore[arg-type]
        support_per_class=tuple(int(value) for value in support.tolist()),  # type: ignore[arg-type]
    )


class MetricAccumulator:
    """Accumulate exact epoch-level loss and four task confusion matrices.

    The accumulator intentionally stores only detached CPU accounting data:

    - total and per-task loss sums use ``float64``;
    - confusion matrices use ``torch.long``;
    - no computational graph, GPU activation, or per-batch logits are kept.

    This lets training and evaluation share the same metric semantics without
    leaking GPU memory over a full epoch.
    """

    def __init__(self) -> None:
        self.sample_count = 0
        self._loss_sum = 0.0
        self._task_loss_sums = torch.zeros(NUM_TASKS, dtype=torch.float64)
        self._confusions = torch.zeros(
            (NUM_TASKS, NUM_CLASSES, NUM_CLASSES), dtype=torch.long
        )

    @property
    def confusion_matrices(self) -> Tensor:
        """Return a detached CPU copy in ``[task, true, predicted]`` order."""
        return self._confusions.clone()

    @property
    def running_loss(self) -> float:
        """Return the sample-weighted objective seen so far, if any."""
        if self.sample_count == 0:
            return float("nan")
        return self._loss_sum / self.sample_count

    def update(
        self,
        *,
        loss_output: MultiTaskLossOutput,
        logits: Tensor,
        targets: Tensor,
    ) -> None:
        """Add one batch after validating loss, logits, and target alignment."""
        batch_size, _ = _validate_logits_and_targets(logits, targets)
        if not isinstance(loss_output, MultiTaskLossOutput):
            raise TypeError(
                "loss_output must be MultiTaskLossOutput from MultiTaskCrossEntropy; "
                f"received {type(loss_output).__name__}."
            )
        if not isinstance(loss_output.total_loss, Tensor) or loss_output.total_loss.ndim != 0:
            raise ValueError("loss_output.total_loss must be one scalar tensor.")
        if (
            not isinstance(loss_output.task_losses, Tensor)
            or tuple(loss_output.task_losses.shape) != (NUM_TASKS,)
        ):
            raise ValueError("loss_output.task_losses must have shape [4] in TARGET_ORDER.")
        if not torch.isfinite(loss_output.total_loss.detach()):
            raise FloatingPointError(
                f"Cannot accumulate a non-finite loss: {float(loss_output.total_loss.detach())}."
            )
        if not bool(torch.isfinite(loss_output.task_losses.detach()).all()):
            raise FloatingPointError("Cannot accumulate non-finite per-task cross-entropy.")

        self.sample_count += batch_size
        self._loss_sum += float(loss_output.total_loss.detach().to(dtype=torch.float64).cpu()) * batch_size
        self._task_loss_sums += (
            loss_output.task_losses.detach().to(device="cpu", dtype=torch.float64)
            * batch_size
        )

        predictions = logits.detach().argmax(dim=-1).to(device="cpu", dtype=torch.long)
        true_targets = targets.detach().to(device="cpu", dtype=torch.long)
        for task_index in range(NUM_TASKS):
            encoded = (
                true_targets[:, task_index] * NUM_CLASSES
                + predictions[:, task_index]
            )
            counts = torch.bincount(encoded, minlength=NUM_CLASSES * NUM_CLASSES)
            self._confusions[task_index] += counts.reshape(NUM_CLASSES, NUM_CLASSES)

    def compute(self) -> EpochMetrics:
        """Finalize metrics after one non-empty epoch."""
        if self.sample_count <= 0:
            raise RuntimeError("Cannot compute DAiSEE metrics for an empty epoch.")

        tasks: dict[str, TaskMetrics] = {}
        macro_f1_values: list[float] = []
        accuracy_values: list[float] = []
        for task_index, task_name in enumerate(TARGET_ORDER):
            task_metrics = _task_metrics_from_confusion(
                self._confusions[task_index],
                loss=float(self._task_loss_sums[task_index] / self.sample_count),
            )
            tasks[task_name] = task_metrics
            macro_f1_values.append(task_metrics.macro_f1)
            accuracy_values.append(task_metrics.accuracy)

        return EpochMetrics(
            loss=self._loss_sum / self.sample_count,
            mean_macro_f1=sum(macro_f1_values) / NUM_TASKS,
            mean_accuracy=sum(accuracy_values) / NUM_TASKS,
            samples=self.sample_count,
            tasks=tasks,
        )


__all__ = [
    "EpochMetrics",
    "MetricAccumulator",
    "MultiTaskCrossEntropy",
    "MultiTaskLossOutput",
    "NUM_CLASSES",
    "NUM_TASKS",
    "TaskMetrics",
]
