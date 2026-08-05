"""Add deterministic temporal and ROI positional metadata to crop caches.

The learned ROI MLP belongs in the model and must not be frozen into a cache.
This script stores its deterministic inputs instead:

* roi_geometry: [N, 3, 7] = cx, cy, w, h, area, quality, valid
* temporal_position: [N], normalized from 0 to 1
* temporal_positional_encoding: [N, token_dim], fixed Fourier features
* view_mask: [N, 3], ordered global, face, eyes

By default a small ``<clip>.positions.npz`` sidecar is written. This avoids
rewriting every large compressed pixel cache. ``--write-mode inplace`` performs
an atomic rewrite when metadata must physically live in the original .npz.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional

import numpy as np

try:
    from tqdm.auto import tqdm
except ImportError:  # Cache augmentation remains usable before optional UI packages.
    def tqdm(iterable, **_kwargs):
        return iterable

try:
    from .config import VIEWS
    from .paths import CACHE_ROOT
except ImportError:  # Allows: python add_positional_metadata_to_cache.py
    from config import VIEWS
    from paths import CACHE_ROOT


FRAME_KEYS: Mapping[str, tuple[str, ...]] = {
    "global": ("global_frames", "global", "frames_global", "frames"),
    "face": ("face_frames", "face", "frames_face"),
    "eyes": ("eyes_frames", "eye_frames", "eyes", "eye", "frames_eyes"),
}
BOX_KEYS: Mapping[str, tuple[str, ...]] = {
    "global": ("global_boxes", "global_bbox", "global_bboxes"),
    "face": ("face_boxes", "face_bbox", "face_bboxes"),
    "eyes": ("eyes_boxes", "eye_boxes", "eyes_bbox", "eye_bbox"),
}
MASK_KEYS: Mapping[str, tuple[str, ...]] = {
    "global": ("global_mask", "global_valid"),
    "face": ("face_mask", "face_valid"),
    "eyes": ("eyes_mask", "eye_mask", "eyes_valid", "eye_valid"),
}
QUALITY_KEYS: Mapping[str, tuple[str, ...]] = {
    "global": ("global_quality", "global_confidence"),
    "face": ("face_quality", "face_confidence"),
    "eyes": ("eyes_quality", "eye_quality", "eyes_confidence", "eye_confidence"),
}


def _first(data: Mapping[str, np.ndarray], names: Iterable[str]) -> Optional[np.ndarray]:
    for name in names:
        if name in data:
            return np.asarray(data[name])
    return None


def _frame_count(data: Mapping[str, np.ndarray]) -> int:
    for view in VIEWS:
        frames = _first(data, FRAME_KEYS[view])
        if frames is not None:
            if frames.ndim < 3:
                raise ValueError(f"{view} frame array must have at least 3 dimensions")
            return int(frames.shape[0])
    raise KeyError(f"No frame array found. Expected one of: {dict(FRAME_KEYS)}")


def _height_width(frames: np.ndarray) -> tuple[int, int]:
    if frames.ndim != 4:
        raise ValueError(f"Expected [N,H,W,C] or [N,C,H,W], received {frames.shape}")
    if frames.shape[-1] in (1, 3, 4):
        return int(frames.shape[1]), int(frames.shape[2])
    if frames.shape[1] in (1, 3, 4):
        return int(frames.shape[2]), int(frames.shape[3])
    raise ValueError(f"Cannot identify channel dimension in {frames.shape}")


def _view_indices(data: Mapping[str, np.ndarray]) -> list[int]:
    """Return indices that reorder cache views into global, face, eyes."""
    if "view_order" not in data:
        return list(range(len(VIEWS)))
    order = [str(value).strip().lower() for value in np.asarray(data["view_order"]).tolist()]
    if set(order) != set(VIEWS) or len(order) != len(VIEWS):
        raise ValueError(f"Unsupported view_order={order!r}; expected {list(VIEWS)!r}")
    return [order.index(view) for view in VIEWS]


def _original_size(data: Mapping[str, np.ndarray]) -> tuple[float, float]:
    if "original_size" in data:
        size = np.asarray(data["original_size"]).reshape(-1)
        if size.size >= 2:
            return float(size[1]), float(size[0])  # stored [H,W]
    if "frame_width" in data and "frame_height" in data:
        return float(np.asarray(data["frame_width"]).item()), float(
            np.asarray(data["frame_height"]).item()
        )
    # The real cache stores consolidated [N,3,4] xyxy boxes. The global box is
    # the full original frame and therefore preserves its true width/height.
    if "bboxes" in data:
        boxes = np.asarray(data["bboxes"])
        if boxes.ndim == 3 and boxes.shape[1:] == (len(VIEWS), 4):
            global_index = _view_indices(data)[0]
            global_boxes = boxes[:, global_index].astype(np.float32)
            width = float(np.max(global_boxes[:, 2]))
            height = float(np.max(global_boxes[:, 3]))
            if width > 0 and height > 0:
                return width, height
    global_frames = _first(data, FRAME_KEYS["global"])
    if global_frames is None:
        raise KeyError("Original image size and global frames are both missing")
    height, width = _height_width(global_frames)
    return float(width), float(height)


def temporal_fourier_encoding(position: np.ndarray, dimension: int) -> np.ndarray:
    if dimension % 2:
        raise ValueError("token_dim must be even for sine/cosine pairs")
    position = np.asarray(position, dtype=np.float32).reshape(-1, 1)
    # Transformer-style sine/cosine code. Scale normalized time back to an
    # ordered step range; unlike integer-cycle Fourier bands, frame 0 and the
    # final frame cannot collapse to identical encodings.
    steps = position * max(len(position) - 1, 1)
    exponent = np.arange(dimension // 2, dtype=np.float32) / max(dimension // 2 - 1, 1)
    inverse_frequency = np.exp(-np.log(10000.0) * exponent).reshape(1, -1)
    phase = steps * inverse_frequency
    return np.concatenate([np.sin(phase), np.cos(phase)], axis=1).astype(np.float32)


def _infer_valid(frames: Optional[np.ndarray], count: int) -> np.ndarray:
    if frames is None:
        return np.zeros(count, dtype=bool)
    if len(frames) != count:
        raise ValueError(f"Frame count mismatch: expected {count}, received {len(frames)}")
    flat = np.asarray(frames).reshape(count, -1)
    return np.any(flat != 0, axis=1)


def _boxes_to_geometry(
    boxes: np.ndarray,
    quality: np.ndarray,
    valid: np.ndarray,
    width: float,
    height: float,
    box_format: str,
) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if box_format == "xywh":
        x1, y1, w, h = boxes.T
    else:
        x1, y1, x2, y2 = boxes.T
        w = x2 - x1
        h = y2 - y1
    w = np.clip(w, 0.0, width)
    h = np.clip(h, 0.0, height)
    cx = np.clip(x1 + 0.5 * w, 0.0, width) / max(width, 1.0)
    cy = np.clip(y1 + 0.5 * h, 0.0, height) / max(height, 1.0)
    wn = w / max(width, 1.0)
    hn = h / max(height, 1.0)
    area = wn * hn
    geometry = np.stack(
        [cx, cy, wn, hn, area, np.clip(quality, 0.0, 1.0), valid.astype(np.float32)],
        axis=1,
    )
    geometry[~valid] = 0.0
    return geometry.astype(np.float32)


def build_position_metadata(
    data: Mapping[str, np.ndarray],
    token_dim: int = 128,
    box_format: str = "xyxy",
    missing_box_policy: str = "error",
) -> Dict[str, np.ndarray]:
    count = _frame_count(data)
    view_indices = _view_indices(data)

    # Native cache contract: geometry is already the architecture's exact
    # [cx/W, cy/H, w/W, h/H, area, quality, valid] representation.
    native_geometry = _first(data, ("roi_geometry", "geometry"))
    native_mask = _first(data, ("view_mask",))
    if native_geometry is not None:
        native_geometry = np.asarray(native_geometry, dtype=np.float32)
        if native_geometry.shape != (count, len(VIEWS), 7):
            raise ValueError(
                f"Native geometry must be {(count, len(VIEWS), 7)}, got {native_geometry.shape}"
            )
        roi_geometry = native_geometry[:, view_indices].copy()
        if native_mask is None:
            view_mask = roi_geometry[:, :, 6].astype(bool)
        else:
            native_mask = np.asarray(native_mask, dtype=bool)
            if native_mask.shape != (count, len(VIEWS)):
                raise ValueError(
                    f"Native view_mask must be {(count, len(VIEWS))}, got {native_mask.shape}"
                )
            view_mask = native_mask[:, view_indices].copy()
        view_mask[:, 0] = True
    else:
        width, height = _original_size(data)
        view_mask = np.zeros((count, len(VIEWS)), dtype=bool)
        roi_geometry = np.zeros((count, len(VIEWS), 7), dtype=np.float32)

        consolidated_boxes = _first(data, ("bboxes",))
        if consolidated_boxes is not None:
            consolidated_boxes = np.asarray(consolidated_boxes)
            if consolidated_boxes.shape != (count, len(VIEWS), 4):
                raise ValueError(
                    f"Consolidated bboxes must be {(count, len(VIEWS), 4)}, "
                    f"got {consolidated_boxes.shape}"
                )
            consolidated_boxes = consolidated_boxes[:, view_indices]

        for view_index, view in enumerate(VIEWS):
            frames = _first(data, FRAME_KEYS[view])
            mask = _first(data, MASK_KEYS[view])
            valid = _infer_valid(frames, count) if mask is None else np.asarray(mask, dtype=bool).reshape(-1)
            if native_mask is not None:
                valid = np.asarray(native_mask[:, view_indices[view_index]], dtype=bool)
            if len(valid) != count:
                raise ValueError(f"{view} mask has {len(valid)} rows; expected {count}")
            if view == "global":
                valid[:] = True

            quality = _first(data, QUALITY_KEYS[view])
            quality_array = valid.astype(np.float32) if quality is None else np.asarray(
                quality, dtype=np.float32
            ).reshape(-1)
            if len(quality_array) != count:
                raise ValueError(f"{view} quality has {len(quality_array)} rows; expected {count}")

            boxes = _first(data, BOX_KEYS[view])
            if boxes is None and consolidated_boxes is not None:
                boxes = consolidated_boxes[:, view_index]
            if boxes is None:
                if view == "global" or missing_box_policy == "full-frame":
                    boxes = np.tile(np.array([0.0, 0.0, width, height], dtype=np.float32), (count, 1))
                elif not np.any(valid):
                    boxes = np.zeros((count, 4), dtype=np.float32)
                else:
                    raise KeyError(
                        f"Missing original-frame {view} boxes. Crop pixels cannot reconstruct true ROI "
                        "position. Add a recognized bbox key or use --missing-box-policy full-frame "
                        "only if crop-local geometry is intentionally acceptable."
                    )

            view_mask[:, view_index] = valid
            roi_geometry[:, view_index] = _boxes_to_geometry(
                boxes, quality_array, valid, width, height, box_format
            )

    frame_indices = _first(data, ("frame_indices", "frame_ids", "indices"))
    if frame_indices is None:
        frame_indices = np.arange(count, dtype=np.int64)
    frame_indices = np.asarray(frame_indices).reshape(-1)
    if len(frame_indices) != count:
        raise ValueError(f"frame_indices has {len(frame_indices)} rows; expected {count}")
    minimum, maximum = float(np.min(frame_indices)), float(np.max(frame_indices))
    denominator = max(maximum - minimum, 1.0)
    temporal_position = ((frame_indices.astype(np.float32) - minimum) / denominator).astype(np.float32)

    return {
        "roi_geometry": roi_geometry,
        "temporal_position": temporal_position,
        "temporal_positional_encoding": temporal_fourier_encoding(temporal_position, token_dim),
        "view_mask": view_mask,
        "position_frame_indices": frame_indices.astype(np.int64),
        "position_schema_version": np.asarray(1, dtype=np.int16),
    }


def _write_sidecar(cache_path: Path, metadata: Mapping[str, np.ndarray]) -> Path:
    output = cache_path.with_suffix(cache_path.suffix + ".positions.npz")
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **metadata)
    os.replace(temporary, output)
    return output


def _write_inplace(cache_path: Path, data: Mapping[str, np.ndarray], metadata: Mapping[str, np.ndarray]) -> Path:
    descriptor, temporary_name = tempfile.mkstemp(prefix=cache_path.stem + ".", suffix=".npz", dir=cache_path.parent)
    os.close(descriptor)
    try:
        merged = dict(data)
        merged.update(metadata)
        with open(temporary_name, "wb") as handle:
            np.savez_compressed(handle, **merged)
        os.replace(temporary_name, cache_path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return cache_path


def process_cache(
    cache_path: Path,
    token_dim: int,
    box_format: str,
    missing_box_policy: str,
    write_mode: str,
) -> Path:
    with np.load(cache_path, allow_pickle=False) as loaded:
        data = {key: loaded[key] for key in loaded.files}
    metadata = build_position_metadata(data, token_dim, box_format, missing_box_policy)
    if write_mode == "inplace":
        return _write_inplace(cache_path, data, metadata)
    return _write_sidecar(cache_path, metadata)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default=CACHE_ROOT)
    parser.add_argument("--glob", default="**/*.npz")
    parser.add_argument("--token-dim", type=int, default=128)
    parser.add_argument("--box-format", choices=("xyxy", "xywh"), default="xyxy")
    parser.add_argument("--missing-box-policy", choices=("error", "full-frame"), default="error")
    parser.add_argument("--write-mode", choices=("sidecar", "inplace"), default="sidecar")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.cache_root:
        raise SystemExit("Set CACHE_ROOT in paths.py or pass --cache-root")
    root = Path(args.cache_root).expanduser().resolve()
    caches = sorted(
        path for path in root.glob(args.glob) if not path.name.endswith(".positions.npz")
    )
    if not caches:
        raise SystemExit(f"No cache files matched {args.glob!r} below {root}")

    failures = []
    progress = tqdm(caches, desc="Positional metadata", dynamic_ncols=True)
    for cache_path in progress:
        sidecar = cache_path.with_suffix(cache_path.suffix + ".positions.npz")
        if args.write_mode == "sidecar" and sidecar.exists() and not args.overwrite:
            continue
        try:
            process_cache(
                cache_path,
                args.token_dim,
                args.box_format,
                args.missing_box_policy,
                args.write_mode,
            )
        except Exception as error:  # Continue to report every incompatible clip.
            failures.append((cache_path, str(error)))

    if failures:
        report = "\n".join(f"- {path}: {message}" for path, message in failures[:20])
        raise SystemExit(f"{len(failures)} cache(s) failed:\n{report}")
    print(f"Position metadata ready for {len(caches)} cache files.")


if __name__ == "__main__":
    main()
