"""Training, evaluation, metrics, checkpoint, and plotting utilities."""

from .checkpointing import RestoredCheckpoint, load_checkpoint, resolve_resume_checkpoint
from .evaluator import (
    DeviceBatch,
    EvaluationResult,
    build_baseline_modules,
    evaluate_epoch,
    forward_experiment,
    prepare_batch,
)
from .metrics import EpochMetrics, MetricAccumulator, MultiTaskCrossEntropy, MultiTaskLossOutput
from .trainer import TrainerConfig, TrainingResult, fit, train_epoch

__all__ = [
    "DeviceBatch",
    "EpochMetrics",
    "EvaluationResult",
    "MetricAccumulator",
    "MultiTaskCrossEntropy",
    "MultiTaskLossOutput",
    "RestoredCheckpoint",
    "TrainerConfig",
    "TrainingResult",
    "build_baseline_modules",
    "evaluate_epoch",
    "fit",
    "forward_experiment",
    "load_checkpoint",
    "prepare_batch",
    "resolve_resume_checkpoint",
    "train_epoch",
]
