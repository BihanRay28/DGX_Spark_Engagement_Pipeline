"""Training orchestration for the current crop-based DAiSEE workflow.

The engine makes the experiment lifecycle explicit and identical for ``b1``
and ``a1/a2/a3``:

1. Direct-NPZ DataLoader returns CPU ``uint8`` images and ``int64`` labels.
2. The engine transfers only active views, then normalizes images on the GPU.
3. The selected model emits ordered logits ``[B, 4, 4]``.
4. Plain mean four-task cross-entropy trains the whole network.
5. Validation mean macro-F1 selects ``best_model.pt``.
6. Every completed epoch writes ``latest_checkpoint.pt`` and history artifacts.
7. The best checkpoint is reloaded before final validation and test evaluation.

There is no semantic-expert, focal, ordinal, auxiliary, or separate baseline
model path in this file.  The baseline remains its visible three-module
``nn.ModuleDict``; crop ablations remain ``CropAblationModel`` objects.
"""

from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable, Mapping

import numpy as np
import torch
from torch import nn

from src.data.daisee_dataset import EXPERIMENT_VIEWS, TARGET_ORDER
from src.data.transforms import ImageNetNormalize

from .checkpointing import (
    RestoredCheckpoint,
    atomic_torch_save,
    build_checkpoint_payload,
    load_checkpoint,
    resolve_resume_checkpoint,
)
from .evaluator import (
    EvaluationResult,
    autocast_context,
    evaluate_epoch,
    forward_experiment,
    prepare_batch,
    write_prediction_csv,
)
from .metrics import EpochMetrics, MetricAccumulator, MultiTaskCrossEntropy
from .plotting import (
    plot_confusion_matrices,
    plot_training_curves,
    write_confusion_artifacts,
    write_json,
    write_training_history,
)


LATEST_CHECKPOINT_FILENAME = "latest_checkpoint.pt"
BEST_CHECKPOINT_FILENAME = "best_model.pt"
CONFIGURATION_FILENAME = "configuration.json"
FINAL_METRICS_FILENAME = "final_metrics.json"
CONTROL_DIRECTORY_NAME = "control"
PAUSE_FILENAME = "PAUSE.txt"
STOP_AFTER_EPOCH_FILENAME = "STOP_AFTER_EPOCH.txt"
STOP_AFTER_SAVE_FILENAME = "STOP_AFTER_SAVE.txt"
CONTROL_README_FILENAME = "README.txt"


@dataclass(frozen=True)
class TrainerConfig:
    """Engine-only settings for one reproducible DAiSEE training run.

    Architecture, optimizer, DataLoader, and model-construction options are
    supplied by the ``experiment_configs.py`` / ``train.py`` layer.
    This dataclass owns only the shared epoch lifecycle and files it produces.
    """

    experiment: str
    output_dir: str | Path
    epochs: int
    minimum_epochs: int = 0
    gradient_accumulation_steps: int = 1
    gradient_clip_norm: float = 5.0
    amp_enabled: bool = True
    amp_dtype: str = "bfloat16"
    early_stopping_patience: int | None = 10
    early_stopping_min_delta: float = 1.0e-4
    resume: str | Path | None = "none"
    seed: int = 42
    deterministic: bool = False
    save_plots: bool = True
    pause_poll_seconds: float = 10.0

    def __post_init__(self) -> None:
        normalized_experiment = self.experiment.strip().lower() if isinstance(self.experiment, str) else ""
        if normalized_experiment not in EXPERIMENT_VIEWS:
            raise ValueError(
                "experiment must be one of "
                f"{tuple(EXPERIMENT_VIEWS)}, received {self.experiment!r}."
            )
        if not isinstance(self.epochs, int) or isinstance(self.epochs, bool) or self.epochs <= 0:
            raise ValueError(f"epochs must be a positive integer, got {self.epochs!r}.")
        if (
            not isinstance(self.minimum_epochs, int)
            or isinstance(self.minimum_epochs, bool)
            or self.minimum_epochs < 0
        ):
            raise ValueError(
                f"minimum_epochs must be a non-negative integer, got {self.minimum_epochs!r}."
            )
        if self.minimum_epochs > self.epochs:
            raise ValueError(
                "minimum_epochs cannot exceed epochs; received "
                f"{self.minimum_epochs} > {self.epochs}."
            )
        if (
            not isinstance(self.gradient_accumulation_steps, int)
            or isinstance(self.gradient_accumulation_steps, bool)
            or self.gradient_accumulation_steps <= 0
        ):
            raise ValueError(
                "gradient_accumulation_steps must be a positive integer, got "
                f"{self.gradient_accumulation_steps!r}."
            )
        if isinstance(self.gradient_clip_norm, bool) or not isinstance(
            self.gradient_clip_norm, (int, float)
        ):
            raise TypeError("gradient_clip_norm must be a non-negative float.")
        if float(self.gradient_clip_norm) < 0.0:
            raise ValueError("gradient_clip_norm must be non-negative.")
        if not isinstance(self.amp_enabled, bool):
            raise TypeError("amp_enabled must be bool.")
        if not isinstance(self.amp_dtype, str) or self.amp_dtype.strip().lower() not in {
            "bfloat16",
            "float16",
        }:
            raise ValueError("amp_dtype must be 'bfloat16' or 'float16'.")
        if self.early_stopping_patience is not None:
            if (
                not isinstance(self.early_stopping_patience, int)
                or isinstance(self.early_stopping_patience, bool)
                or self.early_stopping_patience <= 0
            ):
                raise ValueError(
                    "early_stopping_patience must be a positive integer or None."
                )
        if isinstance(self.early_stopping_min_delta, bool) or not isinstance(
            self.early_stopping_min_delta, (int, float)
        ):
            raise TypeError("early_stopping_min_delta must be a non-negative float.")
        if float(self.early_stopping_min_delta) < 0.0:
            raise ValueError("early_stopping_min_delta must be non-negative.")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise TypeError("seed must be an integer.")
        if not isinstance(self.deterministic, bool) or not isinstance(self.save_plots, bool):
            raise TypeError("deterministic and save_plots must both be bool.")
        if isinstance(self.pause_poll_seconds, bool) or not isinstance(
            self.pause_poll_seconds, (int, float)
        ):
            raise TypeError("pause_poll_seconds must be a positive float.")
        if float(self.pause_poll_seconds) <= 0.0:
            raise ValueError("pause_poll_seconds must be positive.")
        try:
            output_path = Path(self.output_dir).expanduser()
        except TypeError as error:
            raise TypeError("output_dir must be a path-like value.") from error
        if not str(output_path):
            raise ValueError("output_dir cannot be empty.")

    @property
    def normalized_experiment(self) -> str:
        return self.experiment.strip().lower()

    @property
    def resolved_output_dir(self) -> Path:
        return Path(self.output_dir).expanduser().resolve()

    @property
    def torch_amp_dtype(self) -> torch.dtype:
        return (
            torch.bfloat16
            if self.amp_dtype.strip().lower() == "bfloat16"
            else torch.float16
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a checkpoint/JSON-safe representation of this dataclass."""
        return {
            "experiment": self.normalized_experiment,
            "output_dir": str(self.resolved_output_dir),
            "epochs": self.epochs,
            "minimum_epochs": self.minimum_epochs,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "gradient_clip_norm": float(self.gradient_clip_norm),
            "amp_enabled": self.amp_enabled,
            "amp_dtype": self.amp_dtype.strip().lower(),
            "early_stopping_patience": self.early_stopping_patience,
            "early_stopping_min_delta": float(self.early_stopping_min_delta),
            "resume": None if self.resume is None else str(self.resume),
            "seed": self.seed,
            "deterministic": self.deterministic,
            "save_plots": self.save_plots,
            "pause_poll_seconds": float(self.pause_poll_seconds),
        }


@dataclass(frozen=True)
class TrainEpochResult:
    """Detached metrics and timing for a completed training epoch."""

    metrics: EpochMetrics
    batches: int
    optimizer_steps: int
    data_wait_seconds: float
    wall_seconds: float


@dataclass(frozen=True)
class TrainingResult:
    """The final best-checkpoint evaluation and run paths returned by ``fit``."""

    experiment: str
    output_dir: Path
    best_checkpoint: Path
    latest_checkpoint: Path
    best_epoch: int
    best_validation: EvaluationResult
    test: EvaluationResult
    history: tuple[dict[str, Any], ...]


def set_seed(seed: int, *, deterministic: bool) -> None:
    """Seed Python, NumPy, and PyTorch without silently forcing determinism."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer.")
    if not isinstance(deterministic, bool):
        raise TypeError("deterministic must be bool.")
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def select_device(requested_device: str | torch.device | None = None) -> torch.device:
    """Use the requested device or CUDA when the DGX environment exposes it."""
    if requested_device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
    return device


def create_grad_scaler(
    *,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> Any | None:
    """Create a scaler only for CUDA FP16; BF16 does not need loss scaling."""
    if not isinstance(amp_enabled, bool):
        raise TypeError("amp_enabled must be bool.")
    if amp_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("amp_dtype must be torch.float16 or torch.bfloat16.")
    enabled = amp_enabled and device.type == "cuda" and amp_dtype == torch.float16
    if not enabled:
        return None
    try:
        return torch.amp.GradScaler(device="cuda", enabled=True)
    except TypeError:
        try:
            return torch.amp.GradScaler("cuda", enabled=True)
        except TypeError:
            return torch.cuda.amp.GradScaler(enabled=True)


def _model_has_finite_gradients(model: nn.Module) -> bool:
    for parameter in model.parameters():
        if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
            return False
    return True


def _validate_training_inputs(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: MultiTaskCrossEntropy,
    normalizer: ImageNetNormalize,
    gradient_accumulation_steps: int,
    gradient_clip_norm: float,
) -> None:
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be nn.Module, received {type(model).__name__}.")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError(f"optimizer must be torch.optim.Optimizer, got {type(optimizer).__name__}.")
    if not isinstance(criterion, MultiTaskCrossEntropy):
        raise TypeError("criterion must be MultiTaskCrossEntropy for the current plain-CE run.")
    if not isinstance(normalizer, ImageNetNormalize):
        raise TypeError("normalizer must be ImageNetNormalize.")
    if (
        not isinstance(gradient_accumulation_steps, int)
        or isinstance(gradient_accumulation_steps, bool)
        or gradient_accumulation_steps <= 0
    ):
        raise ValueError("gradient_accumulation_steps must be a positive integer.")
    if isinstance(gradient_clip_norm, bool) or not isinstance(gradient_clip_norm, (int, float)):
        raise TypeError("gradient_clip_norm must be a non-negative float.")
    if float(gradient_clip_norm) < 0.0:
        raise ValueError("gradient_clip_norm must be non-negative.")


def train_epoch(
    *,
    model: nn.Module,
    experiment: str,
    loader: Iterable[Mapping[str, Any]],
    optimizer: torch.optim.Optimizer,
    criterion: MultiTaskCrossEntropy,
    device: torch.device,
    normalizer: ImageNetNormalize,
    amp_enabled: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    scaler: Any | None = None,
    gradient_accumulation_steps: int = 1,
    gradient_clip_norm: float = 5.0,
) -> TrainEpochResult:
    """Run one plain-CE training epoch and return detached epoch accounting.

    Gradient accumulation averages the micro-batch mean losses inside each
    accumulation group.  With the normal fixed batch size this is exact; the
    final short DataLoader batch is intentionally treated as one micro-batch,
    matching standard PyTorch accumulation semantics.
    """
    _validate_training_inputs(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        normalizer=normalizer,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_clip_norm=gradient_clip_norm,
    )
    try:
        total_batches = len(loader)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(
            "The training loader must define __len__ so the final gradient "
            "accumulation group can be scaled correctly."
        ) from error
    if total_batches <= 0:
        raise ValueError("The training loader is empty.")

    model.train(True)
    normalizer.eval()
    optimizer.zero_grad(set_to_none=True)
    accumulator = MetricAccumulator()
    data_wait_seconds = 0.0
    optimizer_steps = 0

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    epoch_started = perf_counter()
    iterator = iter(loader)
    for batch_index in range(total_batches):
        wait_started = perf_counter()
        try:
            cpu_batch = next(iterator)
        except StopIteration as error:
            raise RuntimeError(
                "Training loader reported a larger __len__ than the number of batches it yielded."
            ) from error
        data_wait_seconds += perf_counter() - wait_started

        device_batch = prepare_batch(cpu_batch, experiment=experiment, device=device)
        group_start = (batch_index // gradient_accumulation_steps) * gradient_accumulation_steps
        group_size = min(gradient_accumulation_steps, total_batches - group_start)
        is_group_end = (
            batch_index + 1 == total_batches
            or (batch_index + 1) % gradient_accumulation_steps == 0
        )

        with autocast_context(device, enabled=amp_enabled, dtype=amp_dtype):
            output = forward_experiment(
                model,
                experiment=experiment,
                batch=device_batch,
                normalizer=normalizer,
            )
            loss_output = criterion(output.logits, device_batch.targets)

        if not torch.isfinite(loss_output.total_loss.detach()):
            raise FloatingPointError(
                "Non-finite training loss at batch "
                f"{batch_index + 1}/{total_batches}: {float(loss_output.total_loss.detach())}."
            )
        scaled_loss = loss_output.total_loss / group_size
        if scaler is None:
            scaled_loss.backward()
        else:
            scaler.scale(scaled_loss).backward()

        if is_group_end:
            if scaler is not None:
                scaler.unscale_(optimizer)
            if gradient_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=float(gradient_clip_norm),
                    error_if_nonfinite=True,
                )
            elif not _model_has_finite_gradients(model):
                raise FloatingPointError("Non-finite gradient encountered before optimizer.step().")

            if scaler is None:
                optimizer.step()
            else:
                scaler.step(optimizer)
                scaler.update()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1

        accumulator.update(
            loss_output=loss_output,
            logits=output.logits,
            targets=device_batch.targets,
        )

    try:
        next(iterator)
    except StopIteration:
        pass
    else:
        raise RuntimeError(
            "Training loader yielded more batches than its __len__ reports; refusing "
            "to silently skip data."
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return TrainEpochResult(
        metrics=accumulator.compute(),
        batches=total_batches,
        optimizer_steps=optimizer_steps,
        data_wait_seconds=data_wait_seconds,
        wall_seconds=perf_counter() - epoch_started,
    )


def _control_directory(output_dir: Path) -> Path:
    return output_dir / CONTROL_DIRECTORY_NAME


def _initialize_control_directory(output_dir: Path) -> Path:
    """Create the safe control folder and explain signal-file semantics once."""
    control_dir = _control_directory(output_dir)
    control_dir.mkdir(parents=True, exist_ok=True)
    readme = control_dir / CONTROL_README_FILENAME
    if not readme.exists():
        content = (
            "Training control files\n"
            "======================\n\n"
            "PAUSE.txt\n"
            "  Pause safely between epochs. Delete this file to continue.\n\n"
            "STOP_AFTER_EPOCH.txt\n"
            "  If created during an epoch, training saves that epoch's history and\n"
            "  latest checkpoint, then stops. If it already exists before an epoch,\n"
            "  no new epoch begins. Delete it before resuming.\n\n"
            "STOP_AFTER_SAVE.txt\n"
            "  Compatibility alias for a clean stop after the current epoch's save.\n"
            "  It follows the same resume rule: delete it before restarting.\n"
        )
        temporary = readme.with_suffix(".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(readme)
    return control_dir


def _wait_for_control_signal(control_dir: Path, *, poll_seconds: float) -> bool:
    """Honor pause and return whether a clean stop is requested at the boundary."""
    pause_path = control_dir / PAUSE_FILENAME
    announced = False
    while pause_path.exists():
        if not announced:
            print(
                f"Training paused by {pause_path.name}. Delete it to continue.", flush=True
            )
            announced = True
        time.sleep(poll_seconds)
    return any(
        (control_dir / filename).exists()
        for filename in (STOP_AFTER_EPOCH_FILENAME, STOP_AFTER_SAVE_FILENAME)
    )


def _current_learning_rate(optimizer: torch.optim.Optimizer) -> float:
    if not optimizer.param_groups:
        raise RuntimeError("Optimizer has no parameter groups.")
    learning_rate = optimizer.param_groups[0].get("lr")
    if not isinstance(learning_rate, (int, float)):
        raise TypeError(f"Optimizer learning rate must be numeric, got {learning_rate!r}.")
    return float(learning_rate)


def _step_scheduler(scheduler: Any | None, validation_score: float) -> None:
    if scheduler is None:
        return
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(validation_score)
    else:
        scheduler.step()


def _update_early_stopping_counter(
    *,
    epoch: int,
    minimum_epochs: int,
    improved: bool,
    current_count: int,
) -> int:
    """Count patience only after the required minimum epoch has completed."""

    if improved or epoch <= minimum_epochs:
        return 0
    return current_count + 1


def _resume_is_disabled(resume: str | Path | None) -> bool:
    if resume is None:
        return True
    return isinstance(resume, str) and resume.strip().lower() in {
        "",
        "none",
        "false",
        "no",
        "off",
    }


def _trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def _print_epoch_summary(
    *,
    epoch: int,
    total_epochs: int,
    learning_rate: float,
    train_result: TrainEpochResult,
    validation_result: EvaluationResult,
) -> None:
    train_metrics = train_result.metrics
    validation_metrics = validation_result.metrics
    print(
        f"Epoch {epoch:03d}/{total_epochs:03d} | lr={learning_rate:.3e} | "
        f"train loss={train_metrics.loss:.4f}, macro-F1={train_metrics.mean_macro_f1:.4f} | "
        f"val loss={validation_metrics.loss:.4f}, macro-F1={validation_metrics.mean_macro_f1:.4f}",
        flush=True,
    )
    for task_name in TARGET_ORDER:
        task = validation_metrics.tasks[task_name]
        print(
            f"  {task_name:<12} acc={task.accuracy:.4f} | "
            f"macro-F1={task.macro_f1:.4f} | weighted-F1={task.weighted_f1:.4f}",
            flush=True,
        )
    print(
        f"  loader wait: train={train_result.data_wait_seconds:.1f}s, "
        f"validation={validation_result.data_wait_seconds:.1f}s | "
        f"wall: train={train_result.wall_seconds:.1f}s, "
        f"validation={validation_result.wall_seconds:.1f}s",
        flush=True,
    )


def _configuration_snapshot(
    config: TrainerConfig,
    extra_configuration: Mapping[str, Any] | None,
) -> dict[str, Any]:
    snapshot: dict[str, Any] = {"trainer": config.to_dict()}
    if extra_configuration is not None:
        if not isinstance(extra_configuration, Mapping):
            raise TypeError(
                "extra_configuration must be a mapping of JSON-safe experiment settings."
            )
        snapshot["experiment"] = dict(extra_configuration)
    return snapshot


def _validate_resume_configuration(
    restored: RestoredCheckpoint,
    current: Mapping[str, Any],
) -> None:
    """Reject a resume into another ablation even before strict state loading helps."""
    saved_trainer = restored.configuration.get("trainer")
    current_trainer = current.get("trainer")
    if not isinstance(saved_trainer, Mapping) or not isinstance(current_trainer, Mapping):
        return
    saved_experiment = saved_trainer.get("experiment")
    current_experiment = current_trainer.get("experiment")
    if saved_experiment != current_experiment:
        raise ValueError(
            "Checkpoint trainer experiment does not match this run: "
            f"saved={saved_experiment!r}, current={current_experiment!r}."
        )


def fit(
    *,
    model: nn.Module,
    train_loader: Iterable[Mapping[str, Any]],
    validation_loader: Iterable[Mapping[str, Any]],
    test_loader: Iterable[Mapping[str, Any]],
    optimizer: torch.optim.Optimizer,
    config: TrainerConfig,
    scheduler: Any | None = None,
    criterion: MultiTaskCrossEntropy | None = None,
    device: str | torch.device | None = None,
    normalizer: ImageNetNormalize | None = None,
    extra_configuration: Mapping[str, Any] | None = None,
) -> TrainingResult:
    """Run train/validate/checkpoint/final-test for one current experiment.

    ``best_model.pt`` is selected solely by validation mean macro-F1.  This
    function always reloads it before emitting final validation and test files,
    so the reported test result never accidentally comes from the last epoch.
    """
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be nn.Module, received {type(model).__name__}.")
    if not isinstance(config, TrainerConfig):
        raise TypeError(f"config must be TrainerConfig, received {type(config).__name__}.")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError(f"optimizer must be torch.optim.Optimizer, got {type(optimizer).__name__}.")
    resolved_device = select_device(device)
    active_criterion = criterion if criterion is not None else MultiTaskCrossEntropy()
    active_normalizer = normalizer if normalizer is not None else ImageNetNormalize()
    if not isinstance(active_criterion, MultiTaskCrossEntropy):
        raise TypeError("criterion must be MultiTaskCrossEntropy for this controlled CE experiment.")
    if not isinstance(active_normalizer, ImageNetNormalize):
        raise TypeError("normalizer must be ImageNetNormalize.")

    set_seed(config.seed, deterministic=config.deterministic)
    output_dir = config.resolved_output_dir
    if output_dir.is_dir() and any(output_dir.iterdir()) and _resume_is_disabled(config.resume):
        raise RuntimeError(
            "Fresh-run output directory already contains files and resume is disabled: "
            f"{output_dir}. Choose a new --run-name instead of overwriting an experiment."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    control_dir = _initialize_control_directory(output_dir)
    snapshot = _configuration_snapshot(config, extra_configuration)
    write_json(output_dir / CONFIGURATION_FILENAME, snapshot)

    model.to(resolved_device)
    active_criterion.to(resolved_device)
    active_normalizer.to(resolved_device)
    amp_enabled = config.amp_enabled and resolved_device.type == "cuda"
    scaler = create_grad_scaler(
        device=resolved_device,
        amp_enabled=amp_enabled,
        amp_dtype=config.torch_amp_dtype,
    )
    print(f"Device: {resolved_device}", flush=True)
    if resolved_device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(resolved_device)}", flush=True)
    print(
        f"Experiment: {config.normalized_experiment} | AMP: {amp_enabled} "
        f"({config.amp_dtype.strip().lower()}) | trainable parameters: "
        f"{_trainable_parameter_count(model):,}",
        flush=True,
    )
    print(f"Output: {output_dir}", flush=True)

    latest_checkpoint = output_dir / LATEST_CHECKPOINT_FILENAME
    best_checkpoint = output_dir / BEST_CHECKPOINT_FILENAME
    resume_path = resolve_resume_checkpoint(
        config.resume,
        output_dir=output_dir,
        latest_filename=LATEST_CHECKPOINT_FILENAME,
    )
    history: list[dict[str, Any]] = []
    start_epoch = 1
    best_metric = -math.inf
    epochs_without_improvement = 0
    if resume_path is not None:
        restored = load_checkpoint(
            resume_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            expected_experiment=config.normalized_experiment,
            restore_random_states=True,
            strict=True,
        )
        _validate_resume_configuration(restored, snapshot)
        start_epoch = restored.epoch + 1
        best_metric = restored.best_metric
        epochs_without_improvement = restored.epochs_without_improvement
        history = list(restored.history)
        print(
            f"Resumed from {resume_path.name}: next epoch {start_epoch}, "
            f"best validation macro-F1={best_metric:.4f}.",
            flush=True,
        )

    for epoch in range(start_epoch, config.epochs + 1):
        if _wait_for_control_signal(control_dir, poll_seconds=float(config.pause_poll_seconds)):
            print("Clean stop requested before the next epoch.", flush=True)
            break

        learning_rate = _current_learning_rate(optimizer)
        train_result = train_epoch(
            model=model,
            experiment=config.normalized_experiment,
            loader=train_loader,
            optimizer=optimizer,
            criterion=active_criterion,
            device=resolved_device,
            normalizer=active_normalizer,
            amp_enabled=amp_enabled,
            amp_dtype=config.torch_amp_dtype,
            scaler=scaler,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            gradient_clip_norm=float(config.gradient_clip_norm),
        )
        validation_result = evaluate_epoch(
            model=model,
            experiment=config.normalized_experiment,
            loader=validation_loader,
            criterion=active_criterion,
            device=resolved_device,
            normalizer=active_normalizer,
            amp_enabled=amp_enabled,
            amp_dtype=config.torch_amp_dtype,
            collect_predictions=False,
        )
        validation_score = validation_result.metrics.mean_macro_f1
        if not math.isfinite(validation_score):
            raise FloatingPointError(
                f"Validation mean macro-F1 must be finite, received {validation_score}."
            )
        improved = validation_score > best_metric + float(config.early_stopping_min_delta)
        if improved:
            best_metric = validation_score
        epochs_without_improvement = _update_early_stopping_counter(
            epoch=epoch,
            minimum_epochs=config.minimum_epochs,
            improved=improved,
            current_count=epochs_without_improvement,
        )
        _step_scheduler(scheduler, validation_score)

        history.append(
            {
                "epoch": epoch,
                "learning_rate": learning_rate,
                "train": train_result.metrics.to_dict(),
                "validation": validation_result.metrics.to_dict(),
                "timing_seconds": {
                    "train_data_wait": train_result.data_wait_seconds,
                    "train_wall": train_result.wall_seconds,
                    "validation_data_wait": validation_result.data_wait_seconds,
                    "validation_wall": validation_result.wall_seconds,
                },
            }
        )
        write_training_history(history, output_dir)
        write_confusion_artifacts(
            validation_result.confusion_matrices,
            output_dir=output_dir,
            prefix="validation_latest",
        )
        if config.save_plots:
            plot_training_curves(history, output_dir)
            plot_confusion_matrices(
                validation_result.confusion_matrices,
                output_dir=output_dir,
                prefix="validation_latest",
            )

        payload = build_checkpoint_payload(
            experiment=config.normalized_experiment,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            best_metric=best_metric,
            epochs_without_improvement=epochs_without_improvement,
            history=history,
            configuration=snapshot,
        )
        atomic_torch_save(payload, latest_checkpoint)
        if improved:
            atomic_torch_save(payload, best_checkpoint)

        _print_epoch_summary(
            epoch=epoch,
            total_epochs=config.epochs,
            learning_rate=learning_rate,
            train_result=train_result,
            validation_result=validation_result,
        )
        if improved:
            print(
                f"  New best checkpoint: mean validation macro-F1={best_metric:.4f}",
                flush=True,
            )

        if _wait_for_control_signal(control_dir, poll_seconds=float(config.pause_poll_seconds)):
            print("Clean stop requested after checkpoint save.", flush=True)
            break
        if (
            config.early_stopping_patience is not None
            and epochs_without_improvement >= config.early_stopping_patience
        ):
            print(
                f"Early stopping after {epochs_without_improvement} epoch(s) without "
                "validation macro-F1 improvement after the minimum-epoch warm-up.",
                flush=True,
            )
            break

    evaluation_checkpoint = best_checkpoint if best_checkpoint.is_file() else latest_checkpoint
    if not evaluation_checkpoint.is_file():
        raise RuntimeError(
            "No checkpoint is available for final evaluation. Complete at least one epoch "
            "or resume from a valid checkpoint."
        )
    final_state = load_checkpoint(
        evaluation_checkpoint,
        model=model,
        expected_experiment=config.normalized_experiment,
        strict=True,
    )
    best_validation = evaluate_epoch(
        model=model,
        experiment=config.normalized_experiment,
        loader=validation_loader,
        criterion=active_criterion,
        device=resolved_device,
        normalizer=active_normalizer,
        amp_enabled=amp_enabled,
        amp_dtype=config.torch_amp_dtype,
        collect_predictions=True,
    )
    test_result = evaluate_epoch(
        model=model,
        experiment=config.normalized_experiment,
        loader=test_loader,
        criterion=active_criterion,
        device=resolved_device,
        normalizer=active_normalizer,
        amp_enabled=amp_enabled,
        amp_dtype=config.torch_amp_dtype,
        collect_predictions=True,
    )
    write_prediction_csv(
        best_validation.prediction_records, output_dir / "best_validation_predictions.csv"
    )
    write_prediction_csv(test_result.prediction_records, output_dir / "test_predictions.csv")
    write_confusion_artifacts(
        best_validation.confusion_matrices,
        output_dir=output_dir,
        prefix="best_validation",
    )
    write_confusion_artifacts(test_result.confusion_matrices, output_dir=output_dir, prefix="test")
    if config.save_plots:
        plot_training_curves(history, output_dir)
        plot_confusion_matrices(
            best_validation.confusion_matrices,
            output_dir=output_dir,
            prefix="best_validation",
        )
        plot_confusion_matrices(
            test_result.confusion_matrices,
            output_dir=output_dir,
            prefix="test",
        )

    summary = {
        "experiment": config.normalized_experiment,
        "best_epoch": final_state.epoch,
        "best_checkpoint": str(evaluation_checkpoint),
        "best_validation": best_validation.metrics.to_dict(),
        "test": test_result.metrics.to_dict(),
        "trainable_parameters": _trainable_parameter_count(model),
    }
    write_json(output_dir / FINAL_METRICS_FILENAME, summary)
    print(
        f"Final best epoch {final_state.epoch} | validation macro-F1="
        f"{best_validation.metrics.mean_macro_f1:.4f} | test macro-F1="
        f"{test_result.metrics.mean_macro_f1:.4f}",
        flush=True,
    )
    return TrainingResult(
        experiment=config.normalized_experiment,
        output_dir=output_dir,
        best_checkpoint=evaluation_checkpoint,
        latest_checkpoint=latest_checkpoint,
        best_epoch=final_state.epoch,
        best_validation=best_validation,
        test=test_result,
        history=tuple(history),
    )


__all__ = [
    "BEST_CHECKPOINT_FILENAME",
    "CONFIGURATION_FILENAME",
    "FINAL_METRICS_FILENAME",
    "LATEST_CHECKPOINT_FILENAME",
    "TrainEpochResult",
    "TrainerConfig",
    "TrainingResult",
    "create_grad_scaler",
    "fit",
    "select_device",
    "set_seed",
    "train_epoch",
]
