"""Optimized direct-NPZ DataLoader for all four DAiSEE experiments."""

from __future__ import annotations

import csv
import json
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info

from src.paths import ProjectPaths, normalize_split

from .frame_sampling import sample_segment_indices
from .transforms import rotate_uint8_chw_sequence, uint8_hwc_sequence_to_chw


VIEW_ORDER: Final[tuple[str, ...]] = ("global", "face", "eyes")
EXPERIMENT_VIEWS: Final[Mapping[str, tuple[str, ...]]] = {
    "b1": ("global",),
    "a1": ("global",),
    "a2": ("global", "face"),
    "a3": ("global", "face", "eyes"),
}
TARGET_ORDER: Final[tuple[str, ...]] = (
    "Engagement",
    "Boredom",
    "Confusion",
    "Frustration",
)
SAFE_MULTIPROCESSING_CONTEXTS: Final[tuple[str, ...]] = ("spawn", "forkserver")
VIDEO_FILENAME_SUFFIXES: Final[tuple[str, ...]] = (
    ".avi",
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
)


@dataclass(frozen=True)
class ClipRecord:
    clip_id: str
    person_id: str
    archive_path: Path
    targets: tuple[int, int, int, int]


@dataclass(frozen=True)
class CropCacheManifest:
    """Validated cache-level metadata written by the crop-cache builder.

    The manifest is intentionally *not* used to construct individual archive
    paths: schema v1 contains aggregate metadata only, not a clip-ID index.
    Individual samples are therefore discovered from the real ``.npz`` files
    on disk and joined to the label CSV solely for their ground-truth targets.
    """

    path: Path
    schema_version: int
    clips_total: int
    valid_existing: int
    cached_views: tuple[str, ...]
    requested_views: tuple[str, ...]
    missing: int
    failed: int
    stale: int

    def validate_health(self) -> None:
        if self.schema_version != 1:
            raise ValueError(
                f"Unsupported crop-cache manifest schema_version={self.schema_version} "
                f"in {self.path}; expected 1."
            )
        if self.clips_total <= 0:
            raise ValueError(f"Manifest clips_total must be positive in {self.path}.")
        if self.valid_existing != self.clips_total:
            raise ValueError(
                f"Manifest inventory is incomplete in {self.path}: "
                f"valid_existing={self.valid_existing}, clips_total={self.clips_total}."
            )
        problems = {
            "missing": self.missing,
            "failed": self.failed,
            "stale": self.stale,
        }
        nonzero = {name: value for name, value in problems.items() if value != 0}
        if nonzero:
            detail = ", ".join(f"{name}={value}" for name, value in nonzero.items())
            raise ValueError(f"Crop-cache manifest is not clean in {self.path}: {detail}.")

    def validate_active_views(self, active_views: Sequence[str]) -> None:
        unavailable = sorted(set(active_views).difference(self.cached_views))
        if unavailable:
            raise ValueError(
                f"Crop-cache manifest {self.path} does not contain the required view(s) "
                f"{unavailable}; cached_views={list(self.cached_views)}."
            )


@dataclass(frozen=True)
class CacheInventory:
    """A manifest-validated count of actual archive files for all three splits."""

    manifest: CropCacheManifest
    split_archive_counts: tuple[tuple[str, int], ...]

    @property
    def archive_total(self) -> int:
        return sum(count for _, count in self.split_archive_counts)

    def summary(self) -> str:
        split_text = ", ".join(
            f"{split}={count:,}" for split, count in self.split_archive_counts
        )
        return (
            f"Cache manifest verified: {self.archive_total:,}/{self.manifest.clips_total:,} "
            f"NPZ archives ({split_text})."
        )


@dataclass(frozen=True)
class CacheLabelPairing:
    """Audit of the cache-to-ground-truth join for one DAiSEE split."""

    split: str
    archive_count: int
    label_count: int
    matched_count: int
    labels_without_archives: tuple[str, ...]
    archives_without_labels: tuple[str, ...]

    def summary(self) -> str:
        text = (
            f"{self.split}: cache={self.archive_count:,}, labels={self.label_count:,}, "
            f"matched={self.matched_count:,}"
        )
        if self.labels_without_archives:
            text += f", labels skipped (no archive)={len(self.labels_without_archives):,}"
        if self.archives_without_labels:
            text += f", archives without labels={len(self.archives_without_labels):,}"
        return text


def _manifest_integer(payload: Mapping[str, Any], key: str, path: Path) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Manifest key {key!r} must be a non-negative integer in {path}.")
    return value


def _manifest_views(payload: Mapping[str, Any], key: str, path: Path) -> tuple[str, ...]:
    value = payload.get(key)
    if not isinstance(value, list) or not value or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError(f"Manifest key {key!r} must be a non-empty list of view names in {path}.")
    views = tuple(item.strip() for item in value)
    if len(set(views)) != len(views):
        raise ValueError(f"Manifest key {key!r} contains duplicate view names in {path}.")
    return views


@lru_cache(maxsize=8)
def _load_crop_cache_manifest_cached(manifest_text: str) -> CropCacheManifest:
    path = Path(manifest_text)
    if not path.is_file():
        raise FileNotFoundError(f"Crop-cache manifest not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in crop-cache manifest {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Crop-cache manifest must contain one JSON object: {path}")

    return CropCacheManifest(
        path=path,
        schema_version=_manifest_integer(payload, "schema_version", path),
        clips_total=_manifest_integer(payload, "clips_total", path),
        valid_existing=_manifest_integer(payload, "valid_existing", path),
        cached_views=_manifest_views(payload, "cached_views", path),
        requested_views=_manifest_views(payload, "requested_views", path),
        missing=_manifest_integer(payload, "missing", path),
        failed=_manifest_integer(payload, "failed", path),
        stale=_manifest_integer(payload, "stale", path),
    )


def load_crop_cache_manifest(paths: ProjectPaths) -> CropCacheManifest:
    """Load the cache manifest without trusting its old absolute source path.

    ``cache_root`` inside the JSON records where the cache was built.  It is
    metadata, not a location that should be used after the cache is copied to
    a project folder or a DGX machine.
    """

    return _load_crop_cache_manifest_cached(str(paths.cache_manifest().resolve()))


@lru_cache(maxsize=16)
def _scan_flat_archives_cached(split_root_text: str) -> tuple[tuple[str, str], ...]:
    """Return ``(clip_id, archive_path)`` pairs from a real cache split.

    The canonical on-disk format is ``<split>/<person_id>/<clip_id>.npz``.
    This scan is the authoritative per-clip inventory; it never guesses a
    filename from a label row.
    """

    split_root = Path(split_root_text)
    if not split_root.is_dir():
        raise FileNotFoundError(f"Cache split not found: {split_root}")

    pairs: list[tuple[str, str]] = []
    seen_clip_ids: dict[str, Path] = {}
    for person_dir in sorted(path for path in split_root.iterdir() if path.is_dir()):
        person_id = person_dir.name
        for archive_path in sorted(person_dir.iterdir()):
            if not archive_path.is_file() or archive_path.suffix.lower() != ".npz":
                continue
            clip_id = archive_path.stem.strip()
            if not clip_id:
                raise ValueError(f"Empty archive filename in {person_dir}.")
            if not clip_id.startswith(person_id):
                raise ValueError(
                    f"Cache archive is in the wrong person folder: {archive_path}. "
                    f"Expected its filename to start with {person_id!r}."
                )
            previous = seen_clip_ids.get(clip_id)
            if previous is not None:
                raise ValueError(
                    f"Duplicate cache ClipID {clip_id!r}: {previous} and {archive_path}."
                )
            seen_clip_ids[clip_id] = archive_path
            pairs.append((clip_id, str(archive_path)))
    if not pairs:
        raise ValueError(f"No flat .npz archives found under {split_root}.")
    return tuple(pairs)


def _archive_index(split_root: Path) -> dict[str, Path]:
    return {
        clip_id: Path(archive_path)
        for clip_id, archive_path in _scan_flat_archives_cached(str(split_root.resolve()))
    }


def validate_crop_cache(
    paths: ProjectPaths,
    *,
    active_views: Sequence[str],
) -> CacheInventory:
    """Validate manifest health and inventory all real NPZ archives once.

    This is intentionally separate from label handling: cache files define the
    usable examples, while the CSVs merely provide ground-truth targets for
    the clips that are actually present.
    """

    manifest = load_crop_cache_manifest(paths)
    manifest.validate_health()
    manifest.validate_active_views(active_views)

    split_counts = tuple(
        (split, len(_archive_index(paths.split_cache(split))))
        for split in ("train", "validation", "test")
    )
    inventory = CacheInventory(manifest=manifest, split_archive_counts=split_counts)
    if inventory.archive_total != manifest.clips_total:
        raise ValueError(
            f"Cache inventory does not match {manifest.path}: found "
            f"{inventory.archive_total:,} NPZ archives, but clips_total is "
            f"{manifest.clips_total:,}."
        )
    if inventory.archive_total != manifest.valid_existing:
        raise ValueError(
            f"Cache inventory does not match valid_existing in {manifest.path}: "
            f"found {inventory.archive_total:,}, expected {manifest.valid_existing:,}."
        )
    return inventory


def _clean_clip_id(raw_clip_id: str) -> str:
    """Convert a raw DAiSEE video filename into its cache clip identifier.

    Label CSVs may contain the original video filename (for example,
    ``2026140111.mp4``), whereas crop archives are always named from the bare
    numeric identifier (``2026140111.npz``).  Never let a video suffix become
    part of the cache filename.
    """
    clip_id = raw_clip_id.strip()
    lower_clip_id = clip_id.lower()
    for suffix in VIDEO_FILENAME_SUFFIXES:
        if lower_clip_id.endswith(suffix):
            clip_id = clip_id[: -len(suffix)]
            break
    if not clip_id:
        raise ValueError("Encountered an empty ClipID")
    return clip_id


def _read_label_targets(labels_path: Path) -> dict[str, tuple[int, int, int, int]]:
    if not labels_path.is_file():
        raise FileNotFoundError(f"Label CSV not found: {labels_path}")

    labels: dict[str, tuple[int, int, int, int]] = {}
    seen_clip_ids: set[str] = set()

    with labels_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {labels_path}")
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        required = {"ClipID", *TARGET_ORDER}
        absent = required.difference(reader.fieldnames)
        if absent:
            raise ValueError(f"Missing CSV columns {sorted(absent)} in {labels_path}")

        for row_number, raw_row in enumerate(reader, start=2):
            row = {
                key.strip(): value.strip() if value is not None else ""
                for key, value in raw_row.items()
                if key is not None
            }
            clip_id = _clean_clip_id(row["ClipID"])
            if clip_id in seen_clip_ids:
                raise ValueError(f"Duplicate ClipID {clip_id!r} at CSV row {row_number}")
            seen_clip_ids.add(clip_id)

            try:
                targets = tuple(int(row[name]) for name in TARGET_ORDER)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid target at CSV row {row_number}: {raw_row}") from error
            if any(target < 0 or target > 3 for target in targets):
                raise ValueError(f"Targets must be in [0,3] at CSV row {row_number}: {targets}")
            labels[clip_id] = targets  # type: ignore[assignment]

    if not labels:
        raise ValueError(f"No label rows found in {labels_path}")
    return labels


def _format_id_preview(clip_ids: Sequence[str], *, limit: int = 10) -> str:
    preview = "\n".join(f"  - {clip_id}" for clip_id in clip_ids[:limit])
    remainder = len(clip_ids) - limit
    return f"{preview}\n  ... and {remainder} more" if remainder > 0 else preview


def _read_records(
    labels_path: Path,
    split_root: Path,
    *,
    verify_paths: bool,
    strict_label_coverage: bool,
) -> tuple[list[ClipRecord], CacheLabelPairing]:
    """Join the real cache inventory to label targets for one split.

    A label without an archive cannot become a training sample.  It is skipped
    by default and reported explicitly, which is the only sensible handling of
    the known DAiSEE ``2100552061`` label row.  An archive without a label is
    always an error because it has no ground truth.
    """

    labels = _read_label_targets(labels_path)
    archives = _archive_index(split_root)
    label_ids = set(labels)
    archive_ids = set(archives)
    labels_without_archives = tuple(sorted(label_ids.difference(archive_ids)))
    archives_without_labels = tuple(sorted(archive_ids.difference(label_ids)))
    pairing = CacheLabelPairing(
        split=split_root.name,
        archive_count=len(archives),
        label_count=len(labels),
        matched_count=len(label_ids.intersection(archive_ids)),
        labels_without_archives=labels_without_archives,
        archives_without_labels=archives_without_labels,
    )

    if archives_without_labels:
        raise ValueError(
            f"{pairing.split} cache has {len(archives_without_labels)} archive(s) without "
            f"ground-truth labels in {labels_path}:\n{_format_id_preview(archives_without_labels)}"
        )
    if labels_without_archives:
        message = (
            f"{pairing.split} labels contain {len(labels_without_archives)} clip(s) without "
            f"a matching cached NPZ archive. They cannot be sampled and will be excluded:"
            f"\n{_format_id_preview(labels_without_archives)}"
        )
        if strict_label_coverage:
            raise FileNotFoundError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)

    records: list[ClipRecord] = []
    for clip_id in sorted(archive_ids):
        archive_path = archives[clip_id]
        if verify_paths and not archive_path.is_file():
            raise FileNotFoundError(f"Cache archive disappeared while indexing: {archive_path}")
        records.append(
            ClipRecord(
                clip_id=clip_id,
                person_id=archive_path.parent.name,
                archive_path=archive_path,
                targets=labels[clip_id],
            )
        )
    if not records:
        raise ValueError(f"No cache/label pairs found for {split_root}.")
    return records, pairing


class DAiSEECropDataset(Dataset[dict[str, Any]]):
    """Load cached crop views and DAiSEE labels for one experiment.

    Image members remain uint8 on CPU. Only members listed by the experiment are
    accessed, which avoids decompressing unused face or eye arrays.
    """

    def __init__(
        self,
        *,
        split: str,
        experiment: str,
        paths: ProjectPaths | None = None,
        num_frames: int = 10,
        rotation_degrees: float = 0.0,
        stochastic_sampling: bool | None = None,
        verify_paths: bool = True,
        strict_label_coverage: bool = False,
        validate_archives: bool = True,
    ) -> None:
        super().__init__()
        self.split = normalize_split(split)
        self.experiment = experiment.strip().lower()
        if self.experiment not in EXPERIMENT_VIEWS:
            choices = ", ".join(EXPERIMENT_VIEWS)
            raise ValueError(f"Unknown experiment {experiment!r}; expected one of: {choices}")
        if num_frames <= 0:
            raise ValueError(f"num_frames must be positive, got {num_frames}")
        if isinstance(rotation_degrees, bool) or not isinstance(
            rotation_degrees, (int, float)
        ):
            raise TypeError("rotation_degrees must be a non-negative number.")
        if not np.isfinite(float(rotation_degrees)) or float(rotation_degrees) < 0.0:
            raise ValueError(
                f"rotation_degrees must be finite and non-negative, got {rotation_degrees}."
            )
        if float(rotation_degrees) > 180.0:
            raise ValueError("rotation_degrees must be at most 180 degrees.")

        self.paths = paths if paths is not None else ProjectPaths.from_root()
        self.views = EXPERIMENT_VIEWS[self.experiment]
        self.manifest = load_crop_cache_manifest(self.paths)
        self.manifest.validate_health()
        self.manifest.validate_active_views(self.views)
        self.num_frames = num_frames
        self.rotation_degrees = float(rotation_degrees)
        self.stochastic_sampling = (
            self.split == "train" if stochastic_sampling is None else stochastic_sampling
        )
        self.validate_archives = validate_archives
        self.records, self.pairing = _read_records(
            self.paths.split_labels(self.split),
            self.paths.split_cache(self.split),
            verify_paths=verify_paths,
            strict_label_coverage=strict_label_coverage,
        )
        self._rng: np.random.Generator | None = None
        self._rng_seed: int | None = None

    def __len__(self) -> int:
        return len(self.records)

    def _worker_rng(self) -> np.random.Generator:
        worker = get_worker_info()
        seed = worker.seed if worker is not None else torch.initial_seed()
        seed %= 2**32
        if self._rng is None or self._rng_seed != seed:
            self._rng = np.random.default_rng(seed)
            self._rng_seed = seed
        return self._rng

    def _validate_archive_keys(self, archive: np.lib.npyio.NpzFile, record: ClipRecord) -> None:
        required = {*self.views, "frame_ids", "geometry", "view_mask", "view_order"}
        absent = required.difference(archive.files)
        if absent:
            raise ValueError(f"{record.archive_path} is missing NPZ keys: {sorted(absent)}")
        stored_view_order = tuple(str(value) for value in archive["view_order"].tolist())
        if stored_view_order != VIEW_ORDER:
            raise ValueError(
                f"Unexpected view_order in {record.archive_path}: {stored_view_order}; "
                f"expected {VIEW_ORDER}"
            )

    def _validate_metadata(
        self,
        record: ClipRecord,
        frame_ids: np.ndarray,
        geometry: np.ndarray,
        view_mask: np.ndarray,
    ) -> int:
        num_available = int(frame_ids.shape[0])
        if num_available <= 0:
            raise ValueError(f"Archive contains no frames: {record.archive_path}")
        if geometry.shape != (num_available, 3, 7):
            raise ValueError(
                f"Invalid geometry shape in {record.archive_path}: {geometry.shape}"
            )
        if view_mask.shape != (num_available, 3):
            raise ValueError(
                f"Invalid view_mask shape in {record.archive_path}: {view_mask.shape}"
            )
        return num_available

    @staticmethod
    def _validate_view(
        record: ClipRecord, view: str, array: np.ndarray, num_available: int
    ) -> None:
        if array.shape[0] != num_available or array.ndim != 4 or array.shape[-1] != 3:
            raise ValueError(f"Invalid {view} shape in {record.archive_path}: {array.shape}")
        if array.dtype != np.uint8:
            raise TypeError(f"Invalid {view} dtype in {record.archive_path}: {array.dtype}")

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        with np.load(record.archive_path, allow_pickle=False) as archive:
            if self.validate_archives:
                self._validate_archive_keys(archive, record)

            # Each member is accessed exactly once. NPZ access inflates the whole
            # selected member, so validation must reuse the loaded array.
            frame_ids = archive["frame_ids"]
            geometry = archive["geometry"]
            view_mask = archive["view_mask"]
            num_available = int(frame_ids.shape[0])
            if self.validate_archives:
                num_available = self._validate_metadata(
                    record, frame_ids, geometry, view_mask
                )

            frame_indices = sample_segment_indices(
                num_available,
                self.num_frames,
                training=self.stochastic_sampling,
                rng=self._worker_rng(),
            )
            rotation_angle = (
                float(
                    self._worker_rng().uniform(
                        -self.rotation_degrees, self.rotation_degrees
                    )
                )
                if self.rotation_degrees > 0.0
                else 0.0
            )
            sample: dict[str, Any] = {
                "clip_id": record.clip_id,
                "person_id": record.person_id,
                "frame_indices": torch.from_numpy(frame_indices),
                "frame_ids": torch.from_numpy(frame_ids[frame_indices]),
                "geometry": torch.from_numpy(geometry[frame_indices]).to(torch.float32),
                "view_mask": torch.from_numpy(view_mask[frame_indices]).to(torch.bool),
                "targets": torch.tensor(record.targets, dtype=torch.int64),
            }
            for view in self.views:
                # Load, validate, and reduce one view at a time to avoid retaining
                # all three full 50-frame members simultaneously in A3 workers.
                view_array = archive[view]
                if self.validate_archives:
                    self._validate_view(record, view, view_array, num_available)
                images = uint8_hwc_sequence_to_chw(view_array[frame_indices])
                sample[view] = rotate_uint8_chw_sequence(images, rotation_angle)
        return sample


def _initialize_dataloader_worker(worker_id: int) -> None:
    """Keep each spawned NPZ/rotation worker single-threaded and reproducible.

    ``torchvision.rotate`` can otherwise create a full OpenMP team inside every
    worker.  Eight workers times a host-sized thread team badly oversubscribes
    the DGX Spark CPU and can starve the process that feeds CUDA.
    """

    if not isinstance(worker_id, int) or isinstance(worker_id, bool) or worker_id < 0:
        raise ValueError(f"worker_id must be a non-negative integer, got {worker_id!r}.")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch permits setting inter-op threads only before parallel work
        # starts.  A freshly spawned worker normally takes the branch above;
        # this fallback remains safe if a backend initialized it during import.
        pass
    np.random.seed(torch.initial_seed() % (2**32))


def build_dataloader(
    dataset: DAiSEECropDataset,
    *,
    batch_size: int,
    num_workers: int = 8,
    shuffle: bool | None = None,
    drop_last: bool = False,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 2,
    multiprocessing_context: str = "spawn",
    timeout_seconds: float = 120.0,
    seed: int = 42,
) -> DataLoader[dict[str, Any]]:
    """Construct a reproducible DataLoader safe for CUDA on Linux.

    Worker processes use ``spawn`` by default.  The training engine moves the
    model to CUDA before the first loader iterator is created, so Linux's
    default ``fork`` method can inherit a live CUDA/thread-pool state and hang
    before yielding the first batch.  ``spawn`` starts clean workers instead.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if num_workers < 0:
        raise ValueError(f"num_workers cannot be negative, got {num_workers}")
    if prefetch_factor <= 0:
        raise ValueError(f"prefetch_factor must be positive, got {prefetch_factor}")
    if multiprocessing_context not in SAFE_MULTIPROCESSING_CONTEXTS:
        raise ValueError(
            "multiprocessing_context must be one of "
            f"{SAFE_MULTIPROCESSING_CONTEXTS}, got {multiprocessing_context!r}."
        )
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise TypeError("timeout_seconds must be a non-negative number.")
    if not np.isfinite(float(timeout_seconds)) or float(timeout_seconds) < 0.0:
        raise ValueError(
            f"timeout_seconds must be finite and non-negative, got {timeout_seconds!r}."
        )

    generator = torch.Generator()
    generator.manual_seed(seed)
    kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": dataset.split == "train" if shuffle is None else shuffle,
        "num_workers": num_workers,
        "drop_last": drop_last,
        "pin_memory": pin_memory,
        "generator": generator,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = persistent_workers
        kwargs["prefetch_factor"] = prefetch_factor
        kwargs["multiprocessing_context"] = multiprocessing_context
        kwargs["timeout"] = float(timeout_seconds)
        kwargs["worker_init_fn"] = _initialize_dataloader_worker
    return DataLoader(**kwargs)
