"""Final command-line entry point for the DAiSEE crop ablation study.

Run from the project root, for example::

    python -m src.train --experiment a3

The direct-NPZ loader, model forwards, cross-entropy, metrics, checkpoints,
and final best-checkpoint evaluation are intentionally delegated to their
dedicated modules.  This file only assembles a reproducible run.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence


# Supports both ``python -m src.train`` and ``python src/train.py`` from any
# working directory without changing the package imports used everywhere else.
if __package__ in {None, ""}:
    _PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

import torch

from src.data.daisee_dataset import (
    CacheInventory,
    EXPERIMENT_VIEWS,
    DAiSEECropDataset,
    build_dataloader,
    validate_crop_cache,
)
from src.engine.evaluator import build_baseline_modules
from src.engine.trainer import TrainerConfig, fit, select_device
from src.experiment_configs import ExperimentPreset, default_experiment_preset
from src.models.crop_model import CropAblationModel
from src.paths import ProjectPaths


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"Expected an integer, got {text!r}.") from error
    if value <= 0:
        raise argparse.ArgumentTypeError(f"Expected a positive integer, got {value}.")
    return value


def _nonnegative_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"Expected a number, got {text!r}.") from error
    if value < 0.0:
        raise argparse.ArgumentTypeError(f"Expected a non-negative number, got {value}.")
    return value


def _positive_float(text: str) -> float:
    value = _nonnegative_float(text)
    if value <= 0.0:
        raise argparse.ArgumentTypeError(f"Expected a positive number, got {value}.")
    return value


def _scheduler_factor(text: str) -> float:
    value = _positive_float(text)
    if value >= 1.0:
        raise argparse.ArgumentTypeError(
            f"scheduler-factor must be greater than 0 and smaller than 1, got {value}."
        )
    return value


def _dropout(text: str) -> float:
    value = _nonnegative_float(text)
    if value >= 1.0:
        raise argparse.ArgumentTypeError(f"dropout must be in [0, 1), got {value}.")
    return value


def _nonnegative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"Expected an integer, got {text!r}.") from error
    if value < 0:
        raise argparse.ArgumentTypeError(f"Expected a non-negative integer, got {value}.")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train one controlled DAiSEE experiment: b1, a1, a2, or a3. "
            "The best checkpoint is selected only by validation mean macro-F1."
        )
    )
    parser.add_argument("--experiment", required=True, choices=tuple(EXPERIMENT_VIEWS))
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help=(
            "Directory containing daisee_crop_cache_v1/, Labels/, src/, and the "
            "regularized output directory."
        ),
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Output subdirectory name; defaults to a unique timestamped fresh-run name.",
    )
    parser.add_argument("--epochs", type=_positive_int, default=None)
    parser.add_argument("--minimum-epochs", type=_nonnegative_int, default=None)
    parser.add_argument("--batch-size", type=_positive_int, default=None)
    parser.add_argument("--num-frames", type=_positive_int, default=None)
    parser.add_argument("--num-workers", type=_nonnegative_int, default=None)
    parser.add_argument("--prefetch-factor", type=_positive_int, default=None)
    parser.add_argument(
        "--worker-start-method",
        choices=("spawn", "forkserver"),
        default="spawn",
        help=(
            "Safe multiprocessing method for loader workers. 'spawn' is the "
            "DGX/Linux default because workers start after CUDA initialization."
        ),
    )
    parser.add_argument(
        "--loader-timeout-seconds",
        type=_nonnegative_float,
        default=120.0,
        help="Fail clearly if a worker cannot yield a batch within this many seconds.",
    )
    parser.add_argument("--learning-rate", type=_positive_float, default=None)
    parser.add_argument("--weight-decay", type=_nonnegative_float, default=None)
    parser.add_argument(
        "--dropout",
        type=_dropout,
        default=None,
        help="Shared SECA/BiLSTM/temporal dropout for A1/A2/A3 (default: 0.50).",
    )
    parser.add_argument(
        "--rotation-degrees",
        type=_nonnegative_float,
        default=None,
        help="Maximum absolute synchronized training rotation (default: 10 degrees).",
    )
    parser.add_argument("--gradient-accumulation-steps", type=_positive_int, default=None)
    parser.add_argument("--gradient-clip-norm", type=_nonnegative_float, default=None)
    parser.add_argument("--early-stopping-patience", type=_positive_int, default=None)
    parser.add_argument("--early-stopping-min-delta", type=_nonnegative_float, default=None)
    parser.add_argument("--device", default=None, help="Default: CUDA when available, otherwise CPU.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument(
        "--resume",
        default="none",
        help="Defaults to none for a fresh ablation; use an explicit checkpoint only intentionally.",
    )
    parser.add_argument("--amp-dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--disable-amp", action="store_true")
    parser.add_argument("--no-imagenet-weights", action="store_true")
    parser.add_argument("--no-pin-memory", action="store_true")
    parser.add_argument("--no-persistent-workers", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--scheduler",
        choices=("none", "plateau"),
        default="plateau",
        help="'plateau' uses validation macro-F1 in max mode.",
    )
    parser.add_argument("--scheduler-patience", type=_positive_int, default=5)
    parser.add_argument("--scheduler-factor", type=_scheduler_factor, default=0.5)
    return parser


def _override_preset(preset: ExperimentPreset, args: argparse.Namespace) -> ExperimentPreset:
    """Return a validated preset after applying only explicit CLI overrides."""

    values = preset.to_dict()
    for name in (
        "epochs",
        "minimum_epochs",
        "batch_size",
        "num_frames",
        "num_workers",
        "prefetch_factor",
        "learning_rate",
        "weight_decay",
        "dropout",
        "rotation_degrees",
        "gradient_accumulation_steps",
        "gradient_clip_norm",
        "early_stopping_patience",
        "early_stopping_min_delta",
    ):
        supplied = getattr(args, name)
        if supplied is not None:
            values[name] = supplied
    return ExperimentPreset(**values)  # type: ignore[arg-type]


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
) -> torch.optim.lr_scheduler.ReduceLROnPlateau | None:
    if args.scheduler == "none":
        return None
    # The engine calls scheduler.step(validation_mean_macro_f1), hence max mode
    # is essential.  Using the PyTorch default (min) would decay incorrectly.
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=args.scheduler_factor,
        patience=args.scheduler_patience,
        threshold=args.early_stopping_min_delta
        if args.early_stopping_min_delta is not None
        else default_experiment_preset(args.experiment).early_stopping_min_delta,
    )


def _build_model(
    experiment: str,
    *,
    use_imagenet_weights: bool,
    dropout: float,
) -> torch.nn.Module:
    if experiment == "b1":
        return build_baseline_modules(
            use_imagenet_weights=use_imagenet_weights,
            temporal_attention_dropout=dropout,
        )
    return CropAblationModel(
        active_views=EXPERIMENT_VIEWS[experiment],
        use_imagenet_weights=use_imagenet_weights,
        seca_dropout=dropout,
        bilstm_dropout=dropout,
        temporal_attention_dropout=dropout,
    )


def _build_optimizer(
    model: torch.nn.Module,
    preset: ExperimentPreset,
) -> torch.optim.Adam:
    """Use Adam's coupled weight decay as the requested L2 regularization."""

    return torch.optim.Adam(
        model.parameters(),
        lr=preset.learning_rate,
        weight_decay=preset.weight_decay,
    )


def _default_run_name(experiment: str) -> str:
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    return f"{experiment}_regularized_10f_{timestamp}"


def _is_gb10_device(device: torch.device) -> bool:
    """Return whether ``device`` is the DGX Spark's integrated GB10 GPU."""

    if device.type != "cuda":
        return False
    return "GB10" in torch.cuda.get_device_name(device).upper()


def _resolve_pin_memory(device: torch.device, *, explicitly_disabled: bool) -> bool:
    """Avoid the discrete-GPU pinned-transfer path on GB10 unified memory."""

    return (
        device.type == "cuda"
        and not explicitly_disabled
        and not _is_gb10_device(device)
    )


def _extra_configuration(
    *,
    paths: ProjectPaths,
    preset: ExperimentPreset,
    args: argparse.Namespace,
    device: torch.device,
    pin_memory: bool,
    cache_inventory: CacheInventory,
    datasets: dict[str, DAiSEECropDataset],
) -> dict[str, Any]:
    return {
        "data": {
            "project_root": str(paths.root),
            "cache": str(paths.cache),
            "cache_manifest": str(cache_inventory.manifest.path),
            "cache_schema_version": cache_inventory.manifest.schema_version,
            "cache_archive_counts": dict(cache_inventory.split_archive_counts),
            "cache_archive_total": cache_inventory.archive_total,
            "labels": str(paths.labels),
            "target_order": ["Engagement", "Boredom", "Confusion", "Frustration"],
            "cache_label_pairing": {
                split: {
                    "archive_count": dataset.pairing.archive_count,
                    "label_count": dataset.pairing.label_count,
                    "matched_count": dataset.pairing.matched_count,
                    "labels_without_archives": list(dataset.pairing.labels_without_archives),
                    "archives_without_labels": list(dataset.pairing.archives_without_labels),
                }
                for split, dataset in datasets.items()
            },
            "num_frames": preset.num_frames,
            "training_rotation_degrees": preset.rotation_degrees,
            "validation_test_rotation_degrees": 0.0,
            "num_workers": preset.num_workers,
            "prefetch_factor": preset.prefetch_factor,
            "pin_memory": pin_memory,
            "pin_memory_policy": (
                "disabled for GB10 unified memory"
                if _is_gb10_device(device)
                else "explicitly disabled"
                if args.no_pin_memory
                else "enabled for discrete CUDA transfer"
                if pin_memory
                else "not applicable on CPU"
            ),
            "persistent_workers": not args.no_persistent_workers,
            "worker_start_method": args.worker_start_method,
            "loader_timeout_seconds": args.loader_timeout_seconds,
            "worker_torch_threads": 1 if preset.num_workers > 0 else None,
        },
        "model": {
            "experiment": preset.normalized_experiment,
            "active_views": list(EXPERIMENT_VIEWS[preset.normalized_experiment]),
            "backbone": "DenseNet-121",
            "imagenet_weights": not args.no_imagenet_weights,
            "token_dim": 128 if preset.normalized_experiment != "b1" else None,
            "bilstm": "2-layer bidirectional, hidden_size=128" if preset.normalized_experiment != "b1" else None,
            "dropout": preset.dropout,
            "dropout_locations": (
                ["SECA", "BiLSTM inter-layer", "temporal attention"]
                if preset.normalized_experiment in {"a2", "a3"}
                else ["BiLSTM inter-layer", "temporal attention"]
                if preset.normalized_experiment == "a1"
                else ["temporal attention"]
            ),
        },
        "optimization": {
            "optimizer": "Adam with coupled L2 weight decay",
            "learning_rate": preset.learning_rate,
            "l2_coefficient": preset.weight_decay,
            "scheduler": args.scheduler,
            "scheduler_factor": args.scheduler_factor if args.scheduler == "plateau" else None,
            "scheduler_patience": args.scheduler_patience if args.scheduler == "plateau" else None,
            "loss": "mean of four ordinary cross-entropies",
            "checkpoint_selection": "validation mean macro-F1",
            "minimum_epochs_before_patience": preset.minimum_epochs,
        },
        "preset": preset.to_dict(),
    }


def run(args: argparse.Namespace) -> int:
    experiment = args.experiment.strip().lower()
    preset = _override_preset(default_experiment_preset(experiment), args)
    paths = ProjectPaths.from_root(args.project_root)
    paths.validate_inputs()
    cache_inventory = validate_crop_cache(paths, active_views=EXPERIMENT_VIEWS[experiment])
    device = select_device(args.device)

    run_name = args.run_name.strip() if isinstance(args.run_name, str) else ""
    if not run_name:
        run_name = _default_run_name(experiment)
    if Path(run_name).name != run_name or run_name in {".", ".."}:
        raise ValueError("run-name must be one simple output-directory name, not a path.")
    output_dir = paths.regularized_outputs / run_name

    datasets = {
        split: DAiSEECropDataset(
            split=split,
            experiment=experiment,
            paths=paths,
            num_frames=preset.num_frames,
            rotation_degrees=preset.rotation_degrees if split == "train" else 0.0,
        )
        for split in ("train", "validation", "test")
    }
    print(cache_inventory.summary(), flush=True)
    print(
        "Cache/ground-truth pairing: "
        + " | ".join(datasets[split].pairing.summary() for split in ("train", "validation", "test")),
        flush=True,
    )
    pin_memory = _resolve_pin_memory(
        device,
        explicitly_disabled=args.no_pin_memory,
    )
    loader_options = {
        "batch_size": preset.batch_size,
        "num_workers": preset.num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": not args.no_persistent_workers,
        "prefetch_factor": preset.prefetch_factor,
        "multiprocessing_context": args.worker_start_method,
        "timeout_seconds": args.loader_timeout_seconds,
        "seed": args.seed,
    }
    train_loader = build_dataloader(datasets["train"], shuffle=True, **loader_options)
    validation_loader = build_dataloader(datasets["validation"], shuffle=False, **loader_options)
    test_loader = build_dataloader(datasets["test"], shuffle=False, **loader_options)

    model = _build_model(
        experiment,
        use_imagenet_weights=not args.no_imagenet_weights,
        dropout=preset.dropout,
    )
    optimizer = _build_optimizer(model, preset)
    scheduler = _build_scheduler(optimizer, args)
    trainer_config = TrainerConfig(
        experiment=experiment,
        output_dir=output_dir,
        epochs=preset.epochs,
        minimum_epochs=preset.minimum_epochs,
        gradient_accumulation_steps=preset.gradient_accumulation_steps,
        gradient_clip_norm=preset.gradient_clip_norm,
        amp_enabled=not args.disable_amp,
        amp_dtype=args.amp_dtype,
        early_stopping_patience=preset.early_stopping_patience,
        early_stopping_min_delta=preset.early_stopping_min_delta,
        resume=args.resume,
        seed=args.seed,
        deterministic=args.deterministic,
        save_plots=not args.no_plots,
    )

    print(
        f"Preparing {experiment}: train={len(datasets['train']):,}, "
        f"validation={len(datasets['validation']):,}, test={len(datasets['test']):,} "
        f"| batch_size={preset.batch_size}, frames={preset.num_frames}, "
        f"rotation=+/-{preset.rotation_degrees:g} degrees, dropout={preset.dropout:.2f}, "
        f"minimum_epochs={preset.minimum_epochs}, patience={preset.early_stopping_patience}, "
        f"workers={preset.num_workers} ({args.worker_start_method}), "
        f"prefetch={preset.prefetch_factor}, pin_memory={pin_memory}",
        flush=True,
    )
    fit(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=trainer_config,
        device=device,
        extra_configuration=_extra_configuration(
            paths=paths,
            preset=preset,
            args=args,
            device=device,
            pin_memory=pin_memory,
            cache_inventory=cache_inventory,
            datasets=datasets,
        ),
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(2, f"Training setup failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
