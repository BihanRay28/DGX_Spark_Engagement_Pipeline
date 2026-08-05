"""Validate the extracted cache and DAiSEE labels before GPU training.

This intentionally uses only Python, NumPy, and the existing cache helper. It
does not initialize DenseNet or allocate CUDA memory.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

try:
    from .add_positional_metadata_to_cache import FRAME_KEYS, _first, build_position_metadata
    from .config import TASKS, VIEWS
    from .paths import CACHE_ROOT, LABELS_ROOT
except ImportError:
    from add_positional_metadata_to_cache import FRAME_KEYS, _first, build_position_metadata
    from config import TASKS, VIEWS
    from paths import CACHE_ROOT, LABELS_ROOT


LABEL_FILES = {
    "train": "TrainLabels.csv",
    "validation": "ValidationLabels.csv",
    "test": "TestLabels.csv",
}
LABEL_COLUMNS = {
    "engagement": "Engagement",
    "boredom": "Boredom",
    "confusion": "Confusion",
    "frustration": "Frustration",
}


def _normal_key(value: object) -> str:
    return "".join(character for character in str(value).casefold() if character.isalnum())


def _value(record: Mapping[str, object], names: Iterable[str]) -> object:
    normalized = {_normal_key(key): value for key, value in record.items()}
    for name in names:
        value = normalized.get(_normal_key(name))
        if value not in (None, ""):
            return value
    raise KeyError(f"Missing one of: {tuple(names)}")


def _clip_id(value: object) -> str:
    name = str(value).replace("\\", "/").rsplit("/", 1)[-1]
    for suffix in (".npz", ".avi", ".mp4"):
        if name.casefold().endswith(suffix):
            return name[: -len(suffix)]
    return name


def _find_file(directory: Path, filename: str) -> Path:
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Labels directory not found: {directory}. Add the top-level Labels folder "
            "to the GitHub repository; do not modify the already-sent cache."
        )
    for child in directory.iterdir():
        if child.is_file() and child.name.casefold() == filename.casefold():
            return child
    raise FileNotFoundError(f"Missing {filename} in {directory}")


def _cache_index(root: Path, split: str) -> dict[str, Path]:
    split_directory = next(
        (child for child in root.iterdir() if child.is_dir() and child.name.casefold() == split),
        None,
    )
    if split_directory is None:
        raise FileNotFoundError(f"Missing cache split directory: {split}")
    index: dict[str, Path] = {}
    for path in split_directory.rglob("*.npz"):
        if path.name.endswith(".positions.npz"):
            continue
        clip = _clip_id(path.name)
        if clip in index:
            raise RuntimeError(f"Duplicate cache clip ID {clip}: {index[clip]} and {path}")
        index[clip] = path
    return index


def _label_index(path: Path) -> dict[str, tuple[int, ...]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    labels: dict[str, tuple[int, ...]] = {}
    for row_number, row in enumerate(rows, start=2):
        clip = _clip_id(_value(row, ("ClipID", "clip_id", "video")))
        values = tuple(int(_value(row, (LABEL_COLUMNS[task], task))) for task in TASKS)
        if any(value not in range(4) for value in values):
            raise ValueError(f"{path}:{row_number}: labels must be 0..3, got {values}")
        if clip in labels:
            raise ValueError(f"{path}:{row_number}: duplicate ClipID {clip}")
        labels[clip] = values
    return labels


def _validate_cache(path: Path) -> None:
    with np.load(path, allow_pickle=False) as loaded:
        cache = {key: loaded[key] for key in loaded.files}
    for view in VIEWS:
        frames = _first(cache, FRAME_KEYS[view])
        if frames is None:
            raise KeyError(f"{path}: missing {view} crop array")
    metadata = build_position_metadata(cache, token_dim=128)
    frame_count = len(_first(cache, FRAME_KEYS["global"]))
    if metadata["roi_geometry"].shape != (frame_count, 3, 7):
        raise ValueError(f"{path}: invalid geometry shape")
    if metadata["temporal_positional_encoding"].shape != (frame_count, 128):
        raise ValueError(f"{path}: invalid temporal encoding shape")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default=CACHE_ROOT)
    parser.add_argument("--labels-root", default=LABELS_ROOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_root = Path(args.cache_root).expanduser().resolve()
    labels_root = Path(args.labels_root).expanduser().resolve()
    if not cache_root.is_dir():
        raise SystemExit(f"Cache root not found: {cache_root}")

    print(f"Cache root: {cache_root}")
    print(f"Labels root: {labels_root}")
    total_usable = 0
    for split, label_filename in LABEL_FILES.items():
        cache = _cache_index(cache_root, split)
        labels = _label_index(_find_file(labels_root, label_filename))
        usable = sorted(cache.keys() & labels.keys())
        cache_without_label = sorted(cache.keys() - labels.keys())
        label_without_cache = sorted(labels.keys() - cache.keys())
        if not usable:
            raise RuntimeError(f"{split}: no cache IDs matched label ClipIDs")
        _validate_cache(cache[usable[0]])
        total_usable += len(usable)
        print(
            f"{split:10s} cache={len(cache):4d} labels={len(labels):4d} "
            f"usable={len(usable):4d} cache_without_label={len(cache_without_label):3d} "
            f"label_without_cache={len(label_without_cache):3d}"
        )

    print(f"Total usable clips: {total_usable}")
    print("Cache/label/position preflight: PASS")


if __name__ == "__main__":
    main()
