"""Real-data preflight test for a DAiSEE experiment before a DGX run.

It loads one batch from Train, Validation, and Test, then performs one real
forward/loss/backward/optimizer-step on the selected architecture.  It is not
a training run and does not write checkpoints or model outputs.

Examples::

    python tests/test.py --experiment a3 --device cuda
    python tests/test.py --all-experiments --device cuda
    python -m tests.test --experiment b1 --device cpu --no-imagenet-weights
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence


if __package__ in {None, ""}:
    _PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

import torch

from src.data.daisee_dataset import (
    EXPERIMENT_VIEWS,
    DAiSEECropDataset,
    build_dataloader,
    validate_crop_cache,
)
from src.data.transforms import ImageNetNormalize
from src.engine.evaluator import (
    autocast_context,
    evaluate_epoch,
    forward_experiment,
    prepare_batch,
)
from src.engine.metrics import MultiTaskCrossEntropy
from src.engine.trainer import select_device
from src.experiment_configs import default_experiment_preset
from src.paths import ProjectPaths
from src.train import _build_model, _build_optimizer


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"Expected an integer, got {text!r}.") from error
    if value <= 0:
        raise argparse.ArgumentTypeError(f"Expected a positive integer, got {value}.")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one real DAiSEE batch through the final loader/model/engine contracts."
    )
    choice_group = parser.add_mutually_exclusive_group(required=True)
    choice_group.add_argument("--experiment", choices=tuple(EXPERIMENT_VIEWS))
    choice_group.add_argument("--all-experiments", action="store_true")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--batch-size", type=_positive_int, default=1)
    parser.add_argument("--num-frames", type=_positive_int, default=10)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp-dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--disable-amp", action="store_true")
    parser.add_argument(
        "--no-imagenet-weights",
        action="store_true",
        help="Use only for a code-path test when official torchvision weights are unavailable.",
    )
    parser.add_argument(
        "--skip-backward",
        action="store_true",
        help="Check loader and forward/loss contracts without allocating gradients.",
    )
    return parser


def _resolve_device(requested: str) -> torch.device:
    return select_device(None if requested.strip().lower() == "auto" else requested)


def _first_batch(
    dataset: DAiSEECropDataset,
    *,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> dict[str, Any]:
    if num_workers < 0:
        raise ValueError("num-workers cannot be negative.")
    loader = build_dataloader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=False,
        persistent_workers=False,
        prefetch_factor=2,
        seed=seed,
    )
    try:
        batch = next(iter(loader))
    except StopIteration as error:
        raise RuntimeError(f"{dataset.split} DataLoader produced no batches.") from error
    if not isinstance(batch, dict):
        raise TypeError(f"Expected DataLoader dict batch, received {type(batch).__name__}.")
    return batch


def _assert_finite_gradients(model: torch.nn.Module) -> None:
    bad_names: list[str] = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
            bad_names.append(name)
    if bad_names:
        preview = ", ".join(bad_names[:5])
        raise FloatingPointError(f"Non-finite gradients after backward: {preview}.")


def _run_experiment(
    *,
    experiment: str,
    paths: ProjectPaths,
    device: torch.device,
    batch_size: int,
    num_frames: int,
    num_workers: int,
    seed: int,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    use_imagenet_weights: bool,
    skip_backward: bool,
) -> None:
    print(f"\n=== Preflight: {experiment} on {device} ===", flush=True)
    preset = default_experiment_preset(experiment)
    datasets = {
        split: DAiSEECropDataset(
            split=split,
            experiment=experiment,
            paths=paths,
            num_frames=num_frames,
            rotation_degrees=preset.rotation_degrees if split == "train" else 0.0,
            stochastic_sampling=False,
        )
        for split in ("train", "validation", "test")
    }
    batches = {
        split: _first_batch(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            seed=seed,
        )
        for split, dataset in datasets.items()
    }
    print(
        "Loaded one batch from every split: "
        + ", ".join(f"{name}={len(dataset):,}" for name, dataset in datasets.items()),
        flush=True,
    )
    print(
        "Cache/ground-truth pairing: "
        + " | ".join(datasets[split].pairing.summary() for split in ("train", "validation", "test")),
        flush=True,
    )

    model = _build_model(
        experiment,
        use_imagenet_weights=use_imagenet_weights,
        dropout=preset.dropout,
    ).to(device)
    normalizer = ImageNetNormalize().to(device)
    criterion = MultiTaskCrossEntropy().to(device)
    optimizer = _build_optimizer(model, preset)
    active_amp = amp_enabled and device.type == "cuda"
    started = perf_counter()

    model.train(True)
    train_batch = prepare_batch(batches["train"], experiment=experiment, device=device)
    with autocast_context(device, enabled=active_amp, dtype=amp_dtype):
        train_output = forward_experiment(
            model,
            experiment=experiment,
            batch=train_batch,
            normalizer=normalizer,
        )
        loss_output = criterion(train_output.logits, train_batch.targets)
    expected_logits = (train_batch.batch_size, 4, 4)
    if tuple(train_output.logits.shape) != expected_logits:
        raise AssertionError(
            f"{experiment} returned logits {tuple(train_output.logits.shape)}, "
            f"expected {expected_logits}."
        )
    if train_output.logits.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise AssertionError(f"Unexpected logit dtype: {train_output.logits.dtype}.")
    if not bool(torch.isfinite(loss_output.total_loss.detach())):
        raise FloatingPointError("The preflight cross-entropy loss is non-finite.")
    if not skip_backward:
        loss_output.total_loss.backward()
        _assert_finite_gradients(model)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    model.eval()
    with torch.no_grad():
        validation = evaluate_epoch(
            model=model,
            experiment=experiment,
            loader=[batches["validation"]],
            criterion=criterion,
            device=device,
            normalizer=normalizer,
            amp_enabled=active_amp,
            amp_dtype=amp_dtype,
            collect_predictions=True,
        )
        test = evaluate_epoch(
            model=model,
            experiment=experiment,
            loader=[batches["test"]],
            criterion=criterion,
            device=device,
            normalizer=normalizer,
            amp_enabled=active_amp,
            amp_dtype=amp_dtype,
            collect_predictions=True,
        )
    if validation.metrics.samples != train_batch.batch_size:
        raise AssertionError("Validation sample count did not match the checked batch.")
    if test.metrics.samples != train_batch.batch_size:
        raise AssertionError("Test sample count did not match the checked batch.")
    if len(validation.prediction_records) != train_batch.batch_size:
        raise AssertionError("Validation prediction export contract failed.")
    if len(test.prediction_records) != train_batch.batch_size:
        raise AssertionError("Test prediction export contract failed.")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - started
    print(
        f"PASS {experiment}: logits={expected_logits}, loss={float(loss_output.total_loss):.4f}, "
        f"validation macro-F1={validation.metrics.mean_macro_f1:.4f}, "
        f"test macro-F1={test.metrics.mean_macro_f1:.4f}, {elapsed:.1f}s",
        flush=True,
    )

    del optimizer, criterion, normalizer, model, batches, datasets
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.num_workers < 0:
            raise ValueError("num-workers cannot be negative.")
        paths = ProjectPaths.from_root(args.project_root)
        paths.validate_inputs()
        device = _resolve_device(args.device)
        experiments = tuple(EXPERIMENT_VIEWS) if args.all_experiments else (args.experiment,)
        active_views = tuple(
            dict.fromkeys(view for experiment in experiments for view in EXPERIMENT_VIEWS[experiment])
        )
        cache_inventory = validate_crop_cache(paths, active_views=active_views)
        amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
        print(
            f"PyTorch {torch.__version__} | device={device} | frames={args.num_frames} | "
            f"batch_size={args.batch_size} | ImageNet weights={not args.no_imagenet_weights}",
            flush=True,
        )
        print(cache_inventory.summary(), flush=True)
        for experiment in experiments:
            _run_experiment(
                experiment=experiment,
                paths=paths,
                device=device,
                batch_size=args.batch_size,
                num_frames=args.num_frames,
                num_workers=args.num_workers,
                seed=args.seed,
                amp_enabled=not args.disable_amp,
                amp_dtype=amp_dtype,
                use_imagenet_weights=not args.no_imagenet_weights,
                skip_backward=args.skip_backward,
            )
        print("\nAll requested DAiSEE preflight checks passed.", flush=True)
        return 0
    except (FileNotFoundError, RuntimeError, TypeError, ValueError, AssertionError, FloatingPointError) as error:
        parser.exit(2, f"Preflight failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
