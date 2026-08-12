"""Project path resolution for the DAiSEE crop experiments.

The default project root is the parent directory of ``src``. Set
``EASCA_PROJECT_ROOT`` only when the data and source tree are intentionally
stored elsewhere.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


SPLIT_DIRECTORY = {
    "train": "Train",
    "validation": "Validation",
    "test": "Test",
}

# The cache builder writes the canonical names above.  Accept the common
# ``Valid`` variant as a read-only compatibility fallback when a cache has
# already been copied under that name.  This matters on DGX/Linux where the
# filesystem is case-sensitive.
SPLIT_DIRECTORY_CANDIDATES = {
    "train": ("Train", "train"),
    "validation": ("Validation", "Valid", "validation", "valid", "Val", "val"),
    "test": ("Test", "test"),
}

LABEL_FILENAME = {
    "train": "TrainLabels.csv",
    "validation": "ValidationLabels.csv",
    "test": "TestLabels.csv",
}


def normalize_split(split: str) -> str:
    """Return the canonical lowercase name for a dataset split."""
    normalized = split.strip().lower()
    aliases = {"val": "validation", "valid": "validation"}
    normalized = aliases.get(normalized, normalized)
    if normalized not in SPLIT_DIRECTORY:
        choices = ", ".join(SPLIT_DIRECTORY)
        raise ValueError(f"Unknown split {split!r}; expected one of: {choices}")
    return normalized


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved locations used by every experiment."""

    root: Path
    cache: Path
    labels: Path
    src: Path
    outputs: Path
    regularized_outputs: Path

    @classmethod
    def from_root(cls, root: str | Path | None = None) -> "ProjectPaths":
        if root is None:
            root = os.environ.get("EASCA_PROJECT_ROOT")
        resolved_root = (
            Path(root).expanduser().resolve()
            if root is not None
            else Path(__file__).resolve().parents[1]
        )
        return cls(
            root=resolved_root,
            cache=resolved_root / "daisee_crop_cache_v1",
            labels=resolved_root / "Labels",
            src=resolved_root / "src",
            outputs=resolved_root / "outputs",
            regularized_outputs=resolved_root / "outputs_regularized_15frame",
        )

    def split_cache(self, split: str) -> Path:
        normalized = normalize_split(split)
        canonical = self.cache / SPLIT_DIRECTORY[normalized]
        if canonical.is_dir():
            return canonical
        for directory_name in SPLIT_DIRECTORY_CANDIDATES[normalized]:
            candidate = self.cache / directory_name
            if candidate.is_dir():
                return candidate
        return canonical

    def split_labels(self, split: str) -> Path:
        return self.labels / LABEL_FILENAME[normalize_split(split)]

    def cache_manifest(self) -> Path:
        """Return the cache manifest shipped with the crop archives.

        The canonical filename is ``crop_cache_manifest.json``.  A single
        suffixed copy such as ``crop_cache_manifest(1).json`` is accepted so a
        browser download can be used without a manual rename.  Multiple
        candidates are deliberately rejected: selecting one silently would
        make a training run non-reproducible.
        """

        canonical = self.cache / "crop_cache_manifest.json"
        if canonical.is_file() or not self.cache.is_dir():
            return canonical
        candidates = sorted(self.cache.glob("crop_cache_manifest*.json"))
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            names = ", ".join(path.name for path in candidates)
            raise ValueError(
                f"Multiple crop cache manifests found in {self.cache}: {names}. "
                "Keep only the manifest belonging to this cache."
            )
        return canonical

    def validate_inputs(self, splits: tuple[str, ...] = ("train", "validation", "test")) -> None:
        """Fail early with all missing required input locations."""
        missing: list[Path] = []
        if not self.cache.is_dir():
            missing.append(self.cache)
        if not self.labels.is_dir():
            missing.append(self.labels)
        manifest = self.cache_manifest()
        if not manifest.is_file():
            missing.append(manifest)
        for split in splits:
            cache_dir = self.split_cache(split)
            labels_file = self.split_labels(split)
            if not cache_dir.is_dir():
                missing.append(cache_dir)
            if not labels_file.is_file():
                missing.append(labels_file)
        if missing:
            formatted = "\n".join(f"  - {path}" for path in missing)
            raise FileNotFoundError(f"Required DAiSEE inputs are missing:\n{formatted}")


PATHS = ProjectPaths.from_root()
