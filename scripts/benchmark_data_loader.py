"""Benchmark DAiSEE NPZ loading before committing to a long DGX run.

This script never creates a model or CUDA context.  It compares steady-state
clip throughput for several worker counts using the exact sampling, rotation,
collation, spawn, and prefetch path used by training.
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from time import perf_counter
from typing import Sequence


if __package__ in {None, ""}:
    _PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.daisee_dataset import DAiSEECropDataset, build_dataloader
from src.experiment_configs import default_experiment_preset
from src.paths import ProjectPaths


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"Expected a positive integer, got {value}.")
    return value


def _nonnegative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"Expected a non-negative integer, got {value}.")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare real DAiSEE DataLoader throughput without starting training."
    )
    parser.add_argument("--experiment", choices=("a1", "a2", "a3"), default="a3")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--workers", nargs="+", type=_nonnegative_int, default=[0, 2, 4, 8])
    parser.add_argument("--batches", type=_positive_int, default=20)
    parser.add_argument("--warmup-batches", type=_positive_int, default=3)
    parser.add_argument("--batch-size", type=_positive_int, default=None)
    parser.add_argument("--num-frames", type=_positive_int, default=None)
    parser.add_argument("--prefetch-factor", type=_positive_int, default=2)
    parser.add_argument("--loader-timeout-seconds", type=float, default=120.0)
    return parser


def _benchmark_worker_count(
    *,
    dataset: DAiSEECropDataset,
    workers: int,
    batch_size: int,
    batches: int,
    warmup_batches: int,
    prefetch_factor: int,
    timeout_seconds: float,
) -> dict[str, float | int]:
    loader = build_dataloader(
        dataset,
        batch_size=batch_size,
        num_workers=workers,
        shuffle=True,
        pin_memory=False,
        persistent_workers=False,
        prefetch_factor=prefetch_factor,
        multiprocessing_context="spawn",
        timeout_seconds=timeout_seconds,
        seed=42,
    )
    available_batches = len(loader)
    required_batches = warmup_batches + batches
    if available_batches < required_batches:
        raise ValueError(
            f"Requested {required_batches} batches, but the loader contains only "
            f"{available_batches}."
        )

    iterator = iter(loader)
    first_started = perf_counter()
    first_batch = next(iterator)
    first_batch_seconds = perf_counter() - first_started
    del first_batch

    for _ in range(max(0, warmup_batches - 1)):
        next(iterator)

    timed_started = perf_counter()
    clips = 0
    for _ in range(batches):
        batch = next(iterator)
        clips += int(batch["targets"].shape[0])
        del batch
    elapsed = perf_counter() - timed_started

    del iterator, loader
    gc.collect()
    return {
        "workers": workers,
        "first_batch_seconds": first_batch_seconds,
        "timed_seconds": elapsed,
        "clips": clips,
        "clips_per_second": clips / elapsed,
        "batches_per_second": batches / elapsed,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    preset = default_experiment_preset(args.experiment)
    paths = ProjectPaths.from_root(args.project_root)
    paths.validate_inputs(splits=("train",))
    batch_size = args.batch_size or preset.batch_size
    num_frames = args.num_frames or preset.num_frames
    dataset = DAiSEECropDataset(
        split="train",
        experiment=args.experiment,
        paths=paths,
        num_frames=num_frames,
        rotation_degrees=preset.rotation_degrees,
    )

    print(
        f"Data benchmark: experiment={args.experiment}, clips={len(dataset):,}, "
        f"batch_size={batch_size}, frames={num_frames}, "
        f"rotation=+/-{preset.rotation_degrees:g} degrees",
        flush=True,
    )
    rows: list[dict[str, float | int]] = []
    for workers in dict.fromkeys(args.workers):
        print(f"  testing workers={workers} ...", flush=True)
        row = _benchmark_worker_count(
            dataset=dataset,
            workers=workers,
            batch_size=batch_size,
            batches=args.batches,
            warmup_batches=args.warmup_batches,
            prefetch_factor=args.prefetch_factor,
            timeout_seconds=args.loader_timeout_seconds,
        )
        rows.append(row)
        print(
            f"    first batch={row['first_batch_seconds']:.2f}s | "
            f"steady={row['clips_per_second']:.2f} clips/s "
            f"({row['batches_per_second']:.2f} batches/s)",
            flush=True,
        )

    best = max(rows, key=lambda row: float(row["clips_per_second"]))
    print(
        f"Recommended worker count from this data-only benchmark: {best['workers']} "
        f"({best['clips_per_second']:.2f} clips/s).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
