"""Train the complete DAiSEE crop-based SECA + 2-layer BiLSTM architecture."""

from __future__ import annotations

import argparse
import os
import platform
import random
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

try:
    from .config import TASKS, TrainConfig
    from .dataset import DAiSEECropCacheDataset, seed_worker
    from .metrics import EpochAccumulator, multitask_cross_entropy
    from .model import DAiSEECropSECABiLSTM
    from .paths import CACHE_ROOT, LABELS_ROOT, OUTPUT_ROOT, RESUME_CHECKPOINT
    from .reporting import (
        atomic_json_dump,
        make_output_folders,
        plot_history,
        save_confusion_matrices,
        save_history,
    )
except ImportError:
    from config import TASKS, TrainConfig
    from dataset import DAiSEECropCacheDataset, seed_worker
    from metrics import EpochAccumulator, multitask_cross_entropy
    from model import DAiSEECropSECABiLSTM
    from paths import CACHE_ROOT, LABELS_ROOT, OUTPUT_ROOT, RESUME_CHECKPOINT
    from reporting import (
        atomic_json_dump,
        make_output_folders,
        plot_history,
        save_confusion_matrices,
        save_history,
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but this PyTorch installation cannot see a CUDA GPU")
    return device


def move_to_device(value: object, device: torch.device) -> object:
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=device.type == "cuda")
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    return value


def make_loader(
    dataset: DAiSEECropCacheDataset,
    config: TrainConfig,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    generator = torch.Generator().manual_seed(config.seed)
    arguments = dict(
        dataset=dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=False,
        # Workers restart each epoch and therefore receive dataset.set_epoch(epoch).
        persistent_workers=False,
    )
    if config.num_workers > 0:
        arguments["prefetch_factor"] = 2
    return DataLoader(**arguments)


def make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_context(device: torch.device, enabled: bool):
    try:
        return torch.amp.autocast(device_type=device.type, enabled=enabled)
    except AttributeError:
        return torch.cuda.amp.autocast(enabled=enabled)


def run_epoch(
    model: DAiSEECropSECABiLSTM,
    loader: DataLoader,
    device: torch.device,
    config: TrainConfig,
    epoch: int,
    optimizer: Optional[AdamW] = None,
    scaler: Optional[object] = None,
) -> dict:
    training = optimizer is not None
    model.train(training)
    accumulator = EpochAccumulator(config.num_classes)
    phase = "Train" if training else "Validation"
    amp_enabled = bool(config.amp and device.type == "cuda")

    progress = tqdm(
        loader,
        desc=f"Epoch {epoch:03d}/{config.max_epochs:03d} {phase}",
        dynamic_ncols=True,
        leave=False,
        position=0,
    )
    for cpu_batch in progress:
        batch = move_to_device(cpu_batch, device)
        labels: torch.Tensor = batch["labels"]
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with autocast_context(device, amp_enabled):
                output = model(batch)
                total_loss, task_losses = multitask_cross_entropy(
                    output["logits"], labels, config.label_smoothing
                )
            if training:
                assert scaler is not None
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
                scaler.step(optimizer)
                scaler.update()

        accumulator.update(total_loss, task_losses, output["logits"], labels)
        progress.set_postfix(loss=f"{accumulator.running_loss:.4f}", refresh=False)
    progress.close()
    return accumulator.compute()


def joint_validation_score(validation: dict, config: TrainConfig) -> float:
    """Higher is better; both requested validation signals affect every score."""
    return float(validation["mean_macro_f1"] - config.joint_loss_weight * validation["loss"])


def atomic_torch_save(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def checkpoint_payload(
    epoch: int,
    model: DAiSEECropSECABiLSTM,
    optimizer: AdamW,
    scheduler: ReduceLROnPlateau,
    scaler: object,
    config: TrainConfig,
    history: list[dict],
    best_joint_score: float,
    early_stop_wait: int,
) -> dict:
    return {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "config": config.to_dict(),
        "history": history,
        "best_joint_score": best_joint_score,
        "early_stop_wait": early_stop_wait,
    }


def load_checkpoint(
    path: Path,
    model: DAiSEECropSECABiLSTM,
    optimizer: AdamW,
    scheduler: ReduceLROnPlateau,
    scaler: object,
    device: torch.device,
) -> dict:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    scheduler.load_state_dict(checkpoint["scheduler_state"])
    scaler.load_state_dict(checkpoint.get("scaler_state", {}))
    return checkpoint


def previous_epoch_summary(record: dict, wait: int, patience: int) -> str:
    train = record["train"]
    validation = record["validation"]
    task_f1 = ", ".join(
        f"{task[0].upper()}={validation['tasks'][task]['macro_f1']:.3f}" for task in TASKS
    )
    return (
        "Previous epoch output | "
        f"epoch={record['epoch']:03d} lr={record['learning_rate']:.2e} | "
        f"train loss={train['loss']:.4f}, mF1={train['mean_macro_f1']:.4f} | "
        f"val loss={validation['loss']:.4f}, mF1={validation['mean_macro_f1']:.4f} | "
        f"joint={record['joint_score']:.5f} | val task mF1 [{task_f1}] | "
        f"early-stop wait={wait}/{patience}"
    )


@torch.inference_mode()
def evaluate_fixed(
    model: DAiSEECropSECABiLSTM,
    loader: DataLoader,
    device: torch.device,
    config: TrainConfig,
    label: str,
) -> dict:
    model.eval()
    accumulator = EpochAccumulator(config.num_classes)
    amp_enabled = bool(config.amp and device.type == "cuda")
    progress = tqdm(loader, desc=label, dynamic_ncols=True, leave=False)
    for cpu_batch in progress:
        batch = move_to_device(cpu_batch, device)
        with autocast_context(device, amp_enabled):
            output = model(batch)
            total_loss, task_losses = multitask_cross_entropy(
                output["logits"], batch["labels"], config.label_smoothing
            )
        accumulator.update(total_loss, task_losses, output["logits"], batch["labels"])
        progress.set_postfix(loss=f"{accumulator.running_loss:.4f}", refresh=False)
    progress.close()
    return accumulator.compute()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default=CACHE_ROOT)
    parser.add_argument(
        "--labels-root",
        default=LABELS_ROOT,
        help="Directory containing TrainLabels.csv, ValidationLabels.csv, TestLabels.csv",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional custom clip-level CSV/JSON label manifest; overrides --labels-root",
    )
    parser.add_argument("--output-root", default=OUTPUT_ROOT)
    parser.add_argument("--resume", default=RESUME_CHECKPOINT)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:0, or cpu")
    parser.add_argument("--pretrained-backbones", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    missing = [
        name
        for name, value in (
            ("CACHE_ROOT/--cache-root", args.cache_root),
            ("LABELS_ROOT/--labels-root", args.manifest or args.labels_root),
            ("OUTPUT_ROOT/--output-root", args.output_root),
        )
        if not value
    ]
    if missing:
        raise SystemExit("Set the following paths in paths.py or on the command line: " + ", ".join(missing))

    config = TrainConfig()
    if args.run_name:
        config.run_name = args.run_name
    if args.epochs is not None:
        config.max_epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.workers is not None:
        config.num_workers = args.workers
    if args.pretrained_backbones:
        config.pretrained_backbones = True
    if args.no_amp:
        config.amp = False
    if config.max_epochs < config.early_stopping_start_epoch:
        tqdm.write(
            f"Note: max_epochs={config.max_epochs}; early stopping cannot activate before "
            f"epoch {config.early_stopping_start_epoch}."
        )

    seed_everything(config.seed)
    device = resolve_device(args.device)
    folders = make_output_folders(args.output_root, config.run_name)
    history_path = folders["history"] / "history.json"
    if history_path.exists() and not args.resume:
        raise SystemExit(
            f"Run folder already contains history: {folders['run']}. Resume it or choose a new --run-name."
        )

    tqdm.write(
        f"Device: {device} | OS: {platform.system()} | AMP: {config.amp and device.type == 'cuda'}"
    )
    label_source = args.manifest or args.labels_root
    datasets = {
        split: DAiSEECropCacheDataset(args.cache_root, label_source, split, config)
        for split in ("train", "validation", "test")
    }
    loaders = {
        split: make_loader(
            dataset,
            config,
            shuffle=split == "train",
            device=device,
        )
        for split, dataset in datasets.items()
    }
    tqdm.write(
        "Clips | " + " | ".join(f"{split}={len(dataset)}" for split, dataset in datasets.items())
    )
    unmatched = {
        split: dataset.unmatched_label_count
        for split, dataset in datasets.items()
        if dataset.unmatched_label_count
    }
    if unmatched:
        tqdm.write(
            "Label rows without a cached clip were skipped | "
            + " | ".join(f"{split}={count}" for split, count in unmatched.items())
        )

    model = DAiSEECropSECABiLSTM(config).to(device)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.scheduler_factor,
        patience=config.scheduler_patience,
        min_lr=config.minimum_learning_rate,
    )
    scaler = make_grad_scaler(config.amp and device.type == "cuda")

    history: list[dict] = []
    start_epoch = 1
    best_joint_score = -float("inf")
    early_stop_wait = 0
    resume_path = Path(args.resume).expanduser().resolve() if args.resume else None
    if resume_path:
        checkpoint = load_checkpoint(resume_path, model, optimizer, scheduler, scaler, device)
        start_epoch = int(checkpoint["epoch"]) + 1
        history = list(checkpoint.get("history", []))
        best_joint_score = float(checkpoint.get("best_joint_score", -float("inf")))
        early_stop_wait = int(checkpoint.get("early_stop_wait", 0))
        tqdm.write(f"Resumed after epoch {start_epoch - 1}.")

    latest_path = folders["models"] / "latest_model.pt"
    best_path = folders["models"] / "best_model.pt"
    stopped_early = False

    for epoch in range(start_epoch, config.max_epochs + 1):
        datasets["train"].set_epoch(epoch)
        train_result = run_epoch(
            model, loaders["train"], device, config, epoch, optimizer=optimizer, scaler=scaler
        )
        validation_result = run_epoch(model, loaders["validation"], device, config, epoch)
        scheduler.step(validation_result["loss"])

        score = joint_validation_score(validation_result, config)
        improved = score > best_joint_score + config.joint_min_delta
        if improved:
            best_joint_score = score
            early_stop_wait = 0
        elif epoch >= config.early_stopping_start_epoch:
            early_stop_wait += 1
        else:
            early_stop_wait = 0

        record = {
            "epoch": epoch,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "joint_score": score,
            "train": train_result,
            "validation": validation_result,
        }
        history.append(record)
        save_history(history, config.to_dict(), folders["history"])
        plot_history(history, folders["curves"])

        payload = checkpoint_payload(
            epoch,
            model,
            optimizer,
            scheduler,
            scaler,
            config,
            history,
            best_joint_score,
            early_stop_wait,
        )
        atomic_torch_save(payload, latest_path)
        if improved:
            atomic_torch_save(payload, best_path)

        tqdm.write(previous_epoch_summary(record, early_stop_wait, config.early_stopping_patience))
        if (
            epoch >= config.early_stopping_start_epoch
            and early_stop_wait >= config.early_stopping_patience
        ):
            stopped_early = True
            tqdm.write(
                f"Joint early stopping at epoch {epoch}: neither the combined loss/F1 score "
                f"nor its best checkpoint improved for {early_stop_wait} counted epochs."
            )
            break

    if not best_path.exists():
        if resume_path is None:
            raise RuntimeError("No best checkpoint was created")
        tqdm.write("Best checkpoint is absent in this run folder; evaluating the supplied resume checkpoint.")
        evaluation_checkpoint = resume_path
    else:
        evaluation_checkpoint = best_path
    best = torch.load(evaluation_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state"])

    validation_best = evaluate_fixed(
        model, loaders["validation"], device, config, "Best checkpoint - Validation"
    )
    test_best = evaluate_fixed(model, loaders["test"], device, config, "Best checkpoint - Test")
    final_evaluation = {
        "best_epoch": int(best["epoch"]),
        "stopped_early": stopped_early,
        "joint_score_definition": "mean_macro_f1 - joint_loss_weight * mean_cross_entropy",
        "joint_loss_weight": config.joint_loss_weight,
        "validation": validation_best,
        "test": test_best,
    }
    atomic_json_dump(final_evaluation, folders["history"] / "final_evaluation.json")
    save_confusion_matrices(validation_best, "validation", folders["confusion_matrices"])
    save_confusion_matrices(test_best, "test", folders["confusion_matrices"])
    tqdm.write(
        f"Finished. Best epoch={best['epoch']} | test loss={test_best['loss']:.4f} | "
        f"test mean macro-F1={test_best['mean_macro_f1']:.4f}"
    )
    tqdm.write(f"Outputs: {folders['run']}")


if __name__ == "__main__":
    # Required for Windows DataLoader spawn; harmless on Ubuntu/Linux.
    main()
