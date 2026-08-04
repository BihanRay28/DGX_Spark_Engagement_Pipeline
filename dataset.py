"""DAiSEE crop-cache dataset with epoch-dependent ten-frame sampling."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

try:
    from .add_positional_metadata_to_cache import FRAME_KEYS, _first
    from .config import TASKS, VIEWS, TrainConfig
except ImportError:
    from add_positional_metadata_to_cache import FRAME_KEYS, _first
    from config import TASKS, VIEWS, TrainConfig


LABEL_ALIASES = {
    "engagement": ("engagement", "Engagement", "engagement_label"),
    "boredom": ("boredom", "Boredom", "boredom_label"),
    "confusion": ("confusion", "Confusion", "confusion_label"),
    "frustration": ("frustration", "Frustration", "frustration_label"),
}


def _value(record: Mapping[str, object], names: Iterable[str], required: bool = True) -> object:
    for name in names:
        if name in record and record[name] not in (None, ""):
            return record[name]
    if required:
        raise KeyError(f"Missing one of required fields: {tuple(names)}")
    return ""


def _records_from_json(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [dict(item) for item in payload]
    if isinstance(payload, dict):
        for list_key in ("records", "clips", "data", "samples"):
            if isinstance(payload.get(list_key), list):
                return [dict(item) for item in payload[list_key]]
        records = []
        for clip_id, item in payload.items():
            if isinstance(item, dict):
                record = dict(item)
                record.setdefault("clip_id", clip_id)
                records.append(record)
        if records:
            return records
    raise ValueError("JSON manifest must be a record list or a clip_id -> record mapping")


def load_manifest(path: Path) -> list[dict]:
    if path.suffix.lower() == ".json":
        return _records_from_json(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def normalize_split(value: object) -> str:
    split = str(value).strip().lower()
    aliases = {"train": "train", "training": "train", "val": "validation", "valid": "validation", "validation": "validation", "test": "test", "testing": "test"}
    if split not in aliases:
        raise ValueError(f"Unknown split {value!r}; expected Train, Validation, or Test")
    return aliases[split]


def _canonical_clip_id(value: object) -> str:
    text = str(value).replace("\\", "/").rstrip("/")
    name = text.rsplit("/", 1)[-1]
    for suffix in (".npz", ".avi", ".mp4"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
    return name


def _build_cache_index(cache_root: Path) -> Dict[str, list[Path]]:
    index: Dict[str, list[Path]] = {}
    for path in cache_root.rglob("*.npz"):
        if path.name.endswith(".positions.npz"):
            continue
        index.setdefault(_canonical_clip_id(path.name), []).append(path)
    return index


def _resolve_cache_path(record: Mapping[str, object], cache_root: Path, index: Dict[str, list[Path]]) -> Path:
    explicit = _value(record, ("cache_path", "cache_relpath", "npz_path", "path"), required=False)
    if explicit:
        candidate = Path(str(explicit)).expanduser()
        if not candidate.is_absolute():
            candidate = cache_root / candidate
        if candidate.exists():
            return candidate.resolve()
        raise FileNotFoundError(f"Manifest cache path does not exist: {candidate}")

    clip_id = _canonical_clip_id(_value(record, ("clip_id", "clip", "video_id", "video")))
    candidates = index.get(clip_id, [])
    if len(candidates) == 1:
        return candidates[0].resolve()
    if not candidates:
        raise FileNotFoundError(f"No .npz cache found for clip_id={clip_id!r}")
    raise RuntimeError(
        f"Multiple caches match clip_id={clip_id!r}: {candidates}. Add cache_path to the manifest."
    )


def _sample_seed(base_seed: int, epoch: int, clip_id: str) -> int:
    digest = hashlib.blake2b(f"{base_seed}:{epoch}:{clip_id}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def segment_sample_indices(
    frame_count: int,
    sample_count: int,
    training: bool,
    seed: int,
) -> np.ndarray:
    if frame_count <= 0:
        raise ValueError("A clip cache cannot contain zero frames")
    if frame_count < sample_count:
        # Deterministic repetition keeps the tensor shape valid for damaged/short clips.
        return np.rint(np.linspace(0, frame_count - 1, sample_count)).astype(np.int64)
    boundaries = np.linspace(0, frame_count, sample_count + 1, dtype=np.int64)
    if training:
        # Mixed-radix enumeration gives a different combination on consecutive
        # epochs (until every possible 10-segment combination is exhausted).
        # Non-overlapping segments also guarantee 10 distinct frames per clip.
        combination_code = int(seed)
        selected = []
        for index in range(sample_count):
            lower, upper = int(boundaries[index]), int(boundaries[index + 1])
            width = max(upper - lower, 1)
            selected.append(lower + (combination_code % width))
            combination_code //= width
        return np.asarray(selected, dtype=np.int64)
    return np.asarray(
        [(boundaries[i] + boundaries[i + 1] - 1) // 2 for i in range(sample_count)],
        dtype=np.int64,
    )


def _to_pil(frame: np.ndarray) -> Image.Image:
    array = np.asarray(frame)
    if array.ndim != 3:
        raise ValueError(f"Expected one HWC/CHW image, received {array.shape}")
    if array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = np.moveaxis(array, 0, -1)
    if np.issubdtype(array.dtype, np.floating):
        if np.nanmax(array) <= 1.0:
            array = array * 255.0
        array = np.clip(array, 0.0, 255.0).astype(np.uint8)
    elif array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if array.shape[-1] == 4:
        array = array[..., :3]
    return Image.fromarray(array, mode="RGB")


def make_transform(size: int, training: bool) -> transforms.Compose:
    operations: list[object] = [transforms.Resize((size, size), antialias=True)]
    # Do not independently flip/jitter synchronized views: that would make the
    # global, face, and eyes tokens describe different augmentations of frame t.
    # Temporal re-sampling already provides controlled training variation.
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return transforms.Compose(operations)


class DAiSEECropCacheDataset(Dataset):
    """Reads synchronized global/face/eyes arrays from one .npz per clip."""

    def __init__(
        self,
        cache_root: str | Path,
        manifest_path: str | Path,
        split: str,
        config: TrainConfig,
    ) -> None:
        self.cache_root = Path(cache_root).expanduser().resolve()
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        self.split = normalize_split(split)
        self.config = config
        self.training = self.split == "train"
        self.epoch = 0

        if not self.cache_root.is_dir():
            raise NotADirectoryError(self.cache_root)
        if not self.manifest_path.is_file():
            raise FileNotFoundError(self.manifest_path)

        raw_records = load_manifest(self.manifest_path)
        cache_index = _build_cache_index(self.cache_root)
        self.records: list[dict] = []
        for raw in raw_records:
            record_split = normalize_split(_value(raw, ("split", "Split", "partition")))
            if record_split != self.split:
                continue
            clip_id = _canonical_clip_id(_value(raw, ("clip_id", "clip", "video_id", "video")))
            labels = [int(_value(raw, LABEL_ALIASES[task])) for task in TASKS]
            if any(label < 0 or label >= config.num_classes for label in labels):
                raise ValueError(f"Labels must be 0..{config.num_classes - 1}: {clip_id} -> {labels}")
            self.records.append(
                {
                    "clip_id": clip_id,
                    "cache_path": _resolve_cache_path(raw, self.cache_root, cache_index),
                    "labels": labels,
                }
            )
        if not self.records:
            raise RuntimeError(f"Manifest contains no records for split={self.split!r}")

        self.transforms = {
            view: make_transform(config.image_sizes()[view], self.training) for view in VIEWS
        }

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def _load_metadata(self, cache_path: Path, cache: Mapping[str, np.ndarray]) -> dict:
        required = ("roi_geometry", "temporal_positional_encoding", "view_mask")
        if all(name in cache for name in required):
            return {name: np.asarray(cache[name]) for name in required}
        sidecar = cache_path.with_suffix(cache_path.suffix + ".positions.npz")
        if sidecar.is_file():
            with np.load(sidecar, allow_pickle=False) as loaded:
                return {name: np.asarray(loaded[name]) for name in required}
        if self.config.require_position_metadata:
            raise FileNotFoundError(
                f"Position metadata missing for {cache_path}. Run add_positional_metadata_to_cache.py first."
            )
        count = len(_first(cache, FRAME_KEYS["global"]))
        return {
            "roi_geometry": np.zeros((count, 3, 7), dtype=np.float32),
            "temporal_positional_encoding": np.zeros((count, self.config.token_dim), dtype=np.float32),
            "view_mask": np.ones((count, 3), dtype=bool),
        }

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        cache_path: Path = record["cache_path"]
        with np.load(cache_path, allow_pickle=False) as loaded:
            cache = {key: loaded[key] for key in loaded.files}
        metadata = self._load_metadata(cache_path, cache)

        global_frames = _first(cache, FRAME_KEYS["global"])
        if global_frames is None:
            raise KeyError(f"Global frames missing from {cache_path}")
        frame_count = len(global_frames)
        sample_indices = segment_sample_indices(
            frame_count,
            self.config.frames_per_clip,
            self.training,
            _sample_seed(self.config.seed, 0, record["clip_id"]) + self.epoch,
        )

        images: Dict[str, torch.Tensor] = {}
        for view_index, view in enumerate(VIEWS):
            frames = _first(cache, FRAME_KEYS[view])
            if frames is None:
                # Missing crops are represented by zero images and masked out of SECA.
                size = self.config.image_sizes()[view]
                images[view] = torch.zeros((len(sample_indices), 3, size, size), dtype=torch.float32)
                metadata["view_mask"][:, view_index] = False
                continue
            if len(frames) != frame_count:
                raise ValueError(f"{cache_path}: {view} has {len(frames)} frames, global has {frame_count}")
            images[view] = torch.stack(
                [self.transforms[view](_to_pil(frames[position])) for position in sample_indices]
            )

        roi = np.asarray(metadata["roi_geometry"], dtype=np.float32)
        temporal = np.asarray(metadata["temporal_positional_encoding"], dtype=np.float32)
        mask = np.asarray(metadata["view_mask"], dtype=bool)
        if roi.shape != (frame_count, len(VIEWS), 7):
            raise ValueError(f"{cache_path}: expected roi_geometry {(frame_count, 3, 7)}, got {roi.shape}")
        if temporal.shape != (frame_count, self.config.token_dim):
            raise ValueError(
                f"{cache_path}: expected temporal encoding {(frame_count, self.config.token_dim)}, got {temporal.shape}"
            )
        if mask.shape != (frame_count, len(VIEWS)):
            raise ValueError(f"{cache_path}: expected view_mask {(frame_count, 3)}, got {mask.shape}")
        mask[:, 0] = True  # Global is the guaranteed fallback branch.

        return {
            "clip_id": record["clip_id"],
            "images": images,
            "roi_geometry": torch.from_numpy(roi[sample_indices].copy()),
            "temporal_positional_encoding": torch.from_numpy(temporal[sample_indices].copy()),
            "view_mask": torch.from_numpy(mask[sample_indices].copy()),
            "frame_mask": torch.ones(len(sample_indices), dtype=torch.bool),
            "frame_indices": torch.from_numpy(sample_indices.copy()),
            "labels": torch.tensor(record["labels"], dtype=torch.long),
        }


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
