"""Shared forward and evaluation engine for baseline and crop ablations.

This module is the only place that knows how the DataLoader's uint8 batch is
turned into the two model families:

``b1``
    ``global uint8 -> GPU ImageNetNormalize -> DenseNet -> temporal pool -> heads``

``a1/a2/a3``
    ``active uint8 views -> GPU ImageNetNormalize -> CropAblationModel -> heads``

It intentionally does *not* define a ``BaselineModel`` class.  The baseline is
registered as a normal ``nn.ModuleDict`` containing its own backbone, temporal
pooler, and classification heads, exactly as agreed.  The engine supplies the
small amount of wiring needed for training, validation, testing, optimizers,
and checkpoints to treat that component group as one experiment.
"""

from __future__ import annotations

import csv
import os
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Final, Iterable, Literal, Mapping, Sequence

import torch
from torch import Tensor, nn

from src.data.daisee_dataset import EXPERIMENT_VIEWS, TARGET_ORDER, VIEW_ORDER
from src.data.transforms import ImageNetNormalize
from src.models.classification_heads import FourTaskClassificationHeads
from src.models.crop_model import CropAblationModel
from src.models.densenet121 import DenseNet121Backbone
from src.models.temporal_attention import TemporalAttentionPooler

from .metrics import EpochMetrics, MetricAccumulator, MultiTaskCrossEntropy


ExperimentName = Literal["b1", "a1", "a2", "a3"]
_EXPERIMENT_NAMES: Final[tuple[ExperimentName, ...]] = ("b1", "a1", "a2", "a3")
_NUM_VIEWS: Final[int] = len(VIEW_ORDER)
_GEOMETRY_DIM: Final[int] = 7


@dataclass(frozen=True)
class DeviceBatch:
    """A validated DataLoader batch after explicit device transfer.

    Image tensors deliberately remain ``torch.uint8`` at this boundary.  The
    only accepted conversion happens in :class:`ImageNetNormalize` immediately
    before the CNNs.  This keeps the CPU loader light and makes accidental
    early float conversion easy to diagnose.
    """

    images_by_view: dict[str, Tensor]
    targets: Tensor
    geometry: Tensor | None
    view_mask: Tensor | None
    sequence_mask: Tensor | None
    clip_ids: tuple[str, ...]
    person_ids: tuple[str, ...]
    frame_ids: Tensor | None

    @property
    def batch_size(self) -> int:
        return int(self.targets.shape[0])

    @property
    def num_frames(self) -> int:
        return int(self.images_by_view["global"].shape[1])


@dataclass(frozen=True)
class ForwardPassOutput:
    """The common model result needed by loss, metrics, and prediction export."""

    logits: Tensor
    temporal_attention_weights: Tensor
    sequence_mask: Tensor


@dataclass(frozen=True)
class PredictionRecord:
    """One evaluation prediction with raw DAiSEE level labels and probabilities."""

    clip_id: str
    person_id: str
    frame_ids: tuple[int, ...]
    targets: tuple[int, int, int, int]
    predictions: tuple[int, int, int, int]
    probabilities: tuple[tuple[float, float, float, float], ...]

    def to_csv_row(self) -> dict[str, object]:
        """Return deterministic columns aligned with ``TARGET_ORDER``."""
        row: dict[str, object] = {
            "clip_id": self.clip_id,
            "person_id": self.person_id,
            "frame_ids": ";".join(str(frame_id) for frame_id in self.frame_ids),
        }
        for task_index, task_name in enumerate(TARGET_ORDER):
            row[f"{task_name}_target"] = self.targets[task_index]
            row[f"{task_name}_prediction"] = self.predictions[task_index]
            for level, probability in enumerate(self.probabilities[task_index]):
                row[f"{task_name}_probability_{level}"] = probability
        return row


@dataclass(frozen=True)
class EvaluationResult:
    """Complete, detached result of validation or test evaluation."""

    metrics: EpochMetrics
    confusion_matrices: Tensor
    prediction_records: tuple[PredictionRecord, ...]
    batches: int
    data_wait_seconds: float
    wall_seconds: float


def _normalize_experiment(experiment: str) -> ExperimentName:
    if not isinstance(experiment, str):
        raise TypeError(
            "experiment must be one of 'b1', 'a1', 'a2', 'a3'; received "
            f"{type(experiment).__name__}."
        )
    normalized = experiment.strip().lower()
    if normalized not in _EXPERIMENT_NAMES:
        raise ValueError(
            f"Unknown experiment {experiment!r}; expected one of {_EXPERIMENT_NAMES}."
        )
    return normalized  # type: ignore[return-value]


def _require_tensor(batch: Mapping[str, Any], key: str) -> Tensor:
    if key not in batch:
        raise KeyError(f"DataLoader batch is missing required key {key!r}.")
    value = batch[key]
    if not isinstance(value, Tensor):
        raise TypeError(
            f"DataLoader batch key {key!r} must be a torch.Tensor, received "
            f"{type(value).__name__}."
        )
    return value


def _validate_uint8_images(images: Tensor, *, view_name: str) -> tuple[int, int]:
    if images.ndim != 5:
        raise ValueError(
            f"{view_name!r} images must have loader shape [B, T, 3, H, W], "
            f"received {tuple(images.shape)}."
        )
    if images.shape[0] <= 0 or images.shape[1] <= 0:
        raise ValueError(
            f"{view_name!r} images require positive B and T, received {tuple(images.shape)}."
        )
    if images.shape[2] != 3 or images.shape[3] <= 0 or images.shape[4] <= 0:
        raise ValueError(
            f"{view_name!r} images must have RGB shape [B, T, 3, H, W], "
            f"received {tuple(images.shape)}."
        )
    if images.dtype != torch.uint8:
        raise TypeError(
            f"{view_name!r} images must remain torch.uint8 from the NPZ loader, "
            f"received {images.dtype}. Move uint8 tensors first; ImageNetNormalize "
            "performs the only image dtype conversion on the accelerator."
        )
    return int(images.shape[0]), int(images.shape[1])


def _coerce_string_metadata(
    value: Any,
    *,
    key: str,
    batch_size: int,
) -> tuple[str, ...]:
    """Normalize optional default-collated string metadata without guessing IDs."""
    if value is None:
        return tuple("" for _ in range(batch_size))
    if isinstance(value, str):
        values: Sequence[Any] = (value,)
    elif isinstance(value, Sequence):
        values = value
    else:
        raise TypeError(
            f"Optional batch metadata {key!r} must be a string sequence, received "
            f"{type(value).__name__}."
        )
    if len(values) != batch_size:
        raise ValueError(
            f"Optional batch metadata {key!r} must contain B={batch_size} values, "
            f"received {len(values)}."
        )
    if any(not isinstance(item, str) for item in values):
        raise TypeError(f"Optional batch metadata {key!r} must contain only strings.")
    return tuple(str(item) for item in values)


def prepare_batch(
    batch: Mapping[str, Any],
    *,
    experiment: str,
    device: torch.device,
) -> DeviceBatch:
    """Validate a raw loader batch and move only model inputs to ``device``.

    The function does not normalize, cast, resize, or mutate any tensor.  A
    dtype mismatch therefore points directly to the loader/device boundary.
    """
    if not isinstance(batch, Mapping):
        raise TypeError(
            "DataLoader must yield a mapping of named tensors, received "
            f"{type(batch).__name__}."
        )
    selected_experiment = _normalize_experiment(experiment)
    active_views = EXPERIMENT_VIEWS[selected_experiment]

    images_by_view: dict[str, Tensor] = {}
    batch_size: int | None = None
    num_frames: int | None = None
    for view_name in active_views:
        images = _require_tensor(batch, view_name)
        current_batch_size, current_num_frames = _validate_uint8_images(
            images, view_name=view_name
        )
        if batch_size is None:
            batch_size, num_frames = current_batch_size, current_num_frames
        elif (current_batch_size, current_num_frames) != (batch_size, num_frames):
            raise ValueError(
                "All active crop views must share [B, T]; "
                f"{view_name!r} has {(current_batch_size, current_num_frames)}, expected "
                f"{(batch_size, num_frames)}."
            )
        images_by_view[view_name] = images

    assert batch_size is not None and num_frames is not None
    targets = _require_tensor(batch, "targets")
    if tuple(targets.shape) != (batch_size, len(TARGET_ORDER)):
        raise ValueError(
            "targets must have loader shape [B, 4] in "
            f"{TARGET_ORDER} order; received {tuple(targets.shape)}."
        )
    if targets.dtype != torch.int64:
        raise TypeError(
            "targets must be torch.int64 from the DAiSEE loader; received "
            f"{targets.dtype}."
        )
    if bool(((targets < 0) | (targets > 3)).any()):
        invalid_values = torch.unique(targets[(targets < 0) | (targets > 3)]).tolist()
        raise ValueError(f"targets must contain DAiSEE levels 0..3; found {invalid_values}.")

    geometry: Tensor | None = None
    view_mask: Tensor | None = None
    if selected_experiment != "b1":
        geometry = _require_tensor(batch, "geometry")
        view_mask = _require_tensor(batch, "view_mask")
        if tuple(geometry.shape) != (batch_size, num_frames, _NUM_VIEWS, _GEOMETRY_DIM):
            raise ValueError(
                "geometry must have loader shape [B, T, 3, 7], received "
                f"{tuple(geometry.shape)}."
            )
        if geometry.dtype != torch.float32:
            raise TypeError(
                "geometry must remain torch.float32 from the loader, received "
                f"{geometry.dtype}."
            )
        if tuple(view_mask.shape) != (batch_size, num_frames, _NUM_VIEWS):
            raise ValueError(
                "view_mask must have loader shape [B, T, 3], received "
                f"{tuple(view_mask.shape)}."
            )
        if view_mask.dtype != torch.bool:
            raise TypeError(
                "view_mask must remain torch.bool from the loader, received "
                f"{view_mask.dtype}."
            )

    sequence_mask: Tensor | None = None
    if "sequence_mask" in batch:
        sequence_mask = _require_tensor(batch, "sequence_mask")
        if tuple(sequence_mask.shape) != (batch_size, num_frames):
            raise ValueError(
                "sequence_mask must have shape [B, T] aligned with images; received "
                f"{tuple(sequence_mask.shape)}."
            )
        if sequence_mask.dtype != torch.bool:
            raise TypeError(
                "sequence_mask must be torch.bool with True=frame and False=padding; "
                f"received {sequence_mask.dtype}."
            )

    frame_ids: Tensor | None = None
    if "frame_ids" in batch:
        frame_ids = _require_tensor(batch, "frame_ids")
        if tuple(frame_ids.shape) != (batch_size, num_frames):
            raise ValueError(
                "frame_ids must have shape [B, T] when supplied, received "
                f"{tuple(frame_ids.shape)}."
            )
        if frame_ids.dtype != torch.int64:
            raise TypeError(f"frame_ids must use torch.int64, received {frame_ids.dtype}.")
        # IDs are evaluation metadata, not model input; do not waste device memory on them.
        frame_ids = frame_ids.detach().to(device="cpu", dtype=torch.int64)

    non_blocking = device.type == "cuda"
    return DeviceBatch(
        images_by_view={
            view_name: images.to(device=device, non_blocking=non_blocking)
            for view_name, images in images_by_view.items()
        },
        targets=targets.to(device=device, non_blocking=non_blocking),
        geometry=(
            geometry.to(device=device, non_blocking=non_blocking)
            if geometry is not None
            else None
        ),
        view_mask=(
            view_mask.to(device=device, non_blocking=non_blocking)
            if view_mask is not None
            else None
        ),
        sequence_mask=(
            sequence_mask.to(device=device, non_blocking=non_blocking)
            if sequence_mask is not None
            else None
        ),
        clip_ids=_coerce_string_metadata(batch.get("clip_id"), key="clip_id", batch_size=batch_size),
        person_ids=_coerce_string_metadata(
            batch.get("person_id"), key="person_id", batch_size=batch_size
        ),
        frame_ids=frame_ids,
    )


def build_baseline_modules(
    *,
    use_imagenet_weights: bool = True,
    temporal_attention_hidden_dim: int = TemporalAttentionPooler.DEFAULT_ATTENTION_HIDDEN_DIM,
    temporal_attention_dropout: float = TemporalAttentionPooler.DEFAULT_DROPOUT,
) -> nn.ModuleDict:
    """Create the registered components for the direct-DenseNet baseline.

    This is intentionally a component container rather than a ``BaselineModel``
    wrapper.  It can be passed directly to an optimizer and checkpointed as one
    ``nn.Module`` while the explicit forward path stays visible in
    :func:`forward_experiment`.
    """
    if not isinstance(use_imagenet_weights, bool):
        raise TypeError(
            "use_imagenet_weights must be bool, received "
            f"{type(use_imagenet_weights).__name__}."
        )
    return nn.ModuleDict(
        {
            "backbone": DenseNet121Backbone(use_imagenet_weights=use_imagenet_weights),
            "temporal_pooler": TemporalAttentionPooler(
                input_dim=DenseNet121Backbone.FEATURE_DIM,
                attention_hidden_dim=temporal_attention_hidden_dim,
                dropout=temporal_attention_dropout,
            ),
            "classification_heads": FourTaskClassificationHeads(
                input_dim=DenseNet121Backbone.FEATURE_DIM
            ),
        }
    )


def _resolve_baseline_modules(
    model: nn.Module,
) -> tuple[nn.Module, nn.Module, nn.Module]:
    if not isinstance(model, nn.ModuleDict):
        raise TypeError(
            "b1 must be supplied as the nn.ModuleDict returned by "
            "build_baseline_modules(), not as a CropAblationModel or an implicit "
            "BaselineModel wrapper."
        )
    required = ("backbone", "temporal_pooler", "classification_heads")
    missing = [name for name in required if name not in model]
    if missing:
        raise ValueError(
            "b1 ModuleDict is missing required module(s): " + ", ".join(missing) + "."
        )
    return model["backbone"], model["temporal_pooler"], model["classification_heads"]


def _normalizer_device(normalizer: ImageNetNormalize) -> torch.device:
    try:
        return normalizer.mean.device
    except AttributeError as error:
        raise TypeError(
            "normalizer must be ImageNetNormalize with registered ImageNet buffers."
        ) from error


def forward_experiment(
    model: nn.Module,
    *,
    experiment: str,
    batch: DeviceBatch,
    normalizer: ImageNetNormalize,
    return_cross_view_attention: bool = False,
) -> ForwardPassOutput:
    """Run one already-transferred batch through either current model family."""
    selected_experiment = _normalize_experiment(experiment)
    expected_device = batch.targets.device
    if _normalizer_device(normalizer) != expected_device:
        raise RuntimeError(
            "ImageNetNormalize and the transferred batch must share a device; "
            f"normalizer is on {_normalizer_device(normalizer)}, batch is on {expected_device}."
        )

    normalized_views = {
        view_name: normalizer(images)
        for view_name, images in batch.images_by_view.items()
    }

    if selected_experiment == "b1":
        if return_cross_view_attention:
            raise ValueError("b1 has no cross-view SECA attention to return.")
        backbone, temporal_pooler, classification_heads = _resolve_baseline_modules(model)
        global_images = normalized_views["global"]
        batch_size, num_frames = global_images.shape[:2]
        flattened = global_images.reshape(batch_size * num_frames, *global_images.shape[2:])
        frame_features = backbone(flattened)
        expected_feature_shape = (
            batch_size * num_frames,
            DenseNet121Backbone.FEATURE_DIM,
        )
        if tuple(frame_features.shape) != expected_feature_shape:
            raise RuntimeError(
                "b1 backbone must return [B*T, 1024]; received "
                f"{tuple(frame_features.shape)}, expected {expected_feature_shape}."
            )
        temporal_output = temporal_pooler(
            frame_features.reshape(batch_size, num_frames, DenseNet121Backbone.FEATURE_DIM),
            batch.sequence_mask,
        )
        classification_output = classification_heads(temporal_output)
        return ForwardPassOutput(
            logits=classification_output.logits,
            temporal_attention_weights=temporal_output.attention_weights,
            sequence_mask=temporal_output.sequence_mask,
        )

    if not isinstance(model, CropAblationModel):
        raise TypeError(
            f"{selected_experiment} must use CropAblationModel; received "
            f"{type(model).__name__}."
        )
    if model.experiment_name != selected_experiment:
        raise ValueError(
            f"CropAblationModel is configured as {model.experiment_name!r}, but "
            f"the engine was asked to run {selected_experiment!r}."
        )
    if batch.geometry is None or batch.view_mask is None:
        raise RuntimeError(
            f"{selected_experiment} requires geometry and view_mask in DeviceBatch."
        )
    crop_output = model(
        normalized_views,
        batch.geometry,
        batch.view_mask,
        batch.sequence_mask,
        return_cross_view_attention=return_cross_view_attention,
    )
    return ForwardPassOutput(
        logits=crop_output.logits,
        temporal_attention_weights=crop_output.temporal_attention.attention_weights,
        sequence_mask=crop_output.temporal_attention.sequence_mask,
    )


def autocast_context(
    device: torch.device,
    *,
    enabled: bool,
    dtype: torch.dtype = torch.bfloat16,
):
    """Return CUDA autocast only when it is both requested and supported.

    DGX Spark runs use CUDA BF16 by default.  CPU/MPS execution deliberately
    remains float32 here so local correctness runs do not acquire a different
    dtype path from the training environment.
    """
    if not isinstance(enabled, bool):
        raise TypeError(f"enabled must be bool, received {type(enabled).__name__}.")
    if dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("AMP dtype must be torch.bfloat16 or torch.float16.")
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=dtype, enabled=True)
    return nullcontext()


def _prediction_records_from_batch(
    *,
    batch: DeviceBatch,
    logits: Tensor,
) -> tuple[PredictionRecord, ...]:
    """Detach a batch of predictions in a CSV-ready, architecture-neutral form."""
    probabilities = torch.softmax(logits.detach().float(), dim=-1).to(device="cpu")
    predictions = probabilities.argmax(dim=-1).to(dtype=torch.int64)
    targets = batch.targets.detach().to(device="cpu", dtype=torch.int64)
    if tuple(probabilities.shape) != (batch.batch_size, len(TARGET_ORDER), 4):
        raise RuntimeError(
            "Prediction export expected logits/probabilities [B, 4, 4], received "
            f"{tuple(probabilities.shape)}."
        )

    records: list[PredictionRecord] = []
    for sample_index in range(batch.batch_size):
        sample_frame_ids: tuple[int, ...]
        if batch.frame_ids is None:
            sample_frame_ids = ()
        else:
            sample_frame_ids = tuple(int(value) for value in batch.frame_ids[sample_index].tolist())
        records.append(
            PredictionRecord(
                clip_id=batch.clip_ids[sample_index],
                person_id=batch.person_ids[sample_index],
                frame_ids=sample_frame_ids,
                targets=tuple(int(value) for value in targets[sample_index].tolist()),  # type: ignore[arg-type]
                predictions=tuple(int(value) for value in predictions[sample_index].tolist()),  # type: ignore[arg-type]
                probabilities=tuple(
                    tuple(float(value) for value in probabilities[sample_index, task].tolist())
                    for task in range(len(TARGET_ORDER))
                ),  # type: ignore[arg-type]
            )
        )
    return tuple(records)


def evaluate_epoch(
    *,
    model: nn.Module,
    experiment: str,
    loader: Iterable[Mapping[str, Any]],
    criterion: MultiTaskCrossEntropy,
    device: torch.device,
    normalizer: ImageNetNormalize,
    amp_enabled: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    collect_predictions: bool = False,
) -> EvaluationResult:
    """Evaluate validation or test data using the exact shared loss/metrics path."""
    if not isinstance(criterion, MultiTaskCrossEntropy):
        raise TypeError(
            "criterion must be MultiTaskCrossEntropy so every split uses the "
            "same ordinary four-task cross-entropy."
        )
    if not isinstance(collect_predictions, bool):
        raise TypeError(
            "collect_predictions must be bool, received "
            f"{type(collect_predictions).__name__}."
        )
    _normalize_experiment(experiment)

    was_training = model.training
    normalizer_was_training = normalizer.training
    model.eval()
    normalizer.eval()
    accumulator = MetricAccumulator()
    prediction_records: list[PredictionRecord] = []
    data_wait_seconds = 0.0
    batches = 0

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    epoch_started = perf_counter()
    iterator = iter(loader)
    try:
        while True:
            wait_started = perf_counter()
            try:
                cpu_batch = next(iterator)
            except StopIteration:
                break
            data_wait_seconds += perf_counter() - wait_started
            batches += 1

            device_batch = prepare_batch(cpu_batch, experiment=experiment, device=device)
            with torch.no_grad():
                with autocast_context(device, enabled=amp_enabled, dtype=amp_dtype):
                    output = forward_experiment(
                        model,
                        experiment=experiment,
                        batch=device_batch,
                        normalizer=normalizer,
                    )
                    loss_output = criterion(output.logits, device_batch.targets)

            accumulator.update(
                loss_output=loss_output,
                logits=output.logits,
                targets=device_batch.targets,
            )
            if collect_predictions:
                prediction_records.extend(
                    _prediction_records_from_batch(batch=device_batch, logits=output.logits)
                )
    finally:
        model.train(was_training)
        normalizer.train(normalizer_was_training)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_seconds = perf_counter() - epoch_started
    return EvaluationResult(
        metrics=accumulator.compute(),
        confusion_matrices=accumulator.confusion_matrices,
        prediction_records=tuple(prediction_records),
        batches=batches,
        data_wait_seconds=data_wait_seconds,
        wall_seconds=wall_seconds,
    )


def write_prediction_csv(
    records: Sequence[PredictionRecord],
    path: str | Path,
) -> Path:
    """Atomically write the complete prediction table for best validation/test."""
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["clip_id", "person_id", "frame_ids"]
    for task_name in TARGET_ORDER:
        fieldnames.extend(
            [
                f"{task_name}_target",
                f"{task_name}_prediction",
                *(f"{task_name}_probability_{level}" for level in range(4)),
            ]
        )
    with tempfile.NamedTemporaryFile(
        mode="w",
        newline="",
        encoding="utf-8",
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for record in records:
                writer.writerow(record.to_csv_row())
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, destination)
    return destination


__all__ = [
    "DeviceBatch",
    "EvaluationResult",
    "ExperimentName",
    "ForwardPassOutput",
    "PredictionRecord",
    "autocast_context",
    "build_baseline_modules",
    "evaluate_epoch",
    "forward_experiment",
    "prepare_batch",
    "write_prediction_csv",
]
