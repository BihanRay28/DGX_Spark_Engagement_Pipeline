"""Portable repository-relative paths for the GitHub handoff.

Both layouts below are supported:

1. the recommended package directory ``repo/daisee_crop_seca_bilstm/``;
2. a flattened handoff where these Python files are directly in ``repo/``.
"""

from pathlib import Path


MODULE_DIR = Path(__file__).resolve().parent


def _find_repo_root() -> Path:
    """Locate the folder containing the cache ZIP/folder without OS-specific paths."""
    candidates = (MODULE_DIR, MODULE_DIR.parent)
    for candidate in candidates:
        if (candidate / "daisee_crop_cache_v1").exists():
            return candidate
        if (candidate / "daisee_crop_cache_v1.zip").is_file():
            return candidate
    # Normal installed/source-package layout before the data is copied.
    return MODULE_DIR.parent


REPO_ROOT = _find_repo_root()

# Optional archive supplied beside the code in the repository root.
# The model does not read from the ZIP; extract it before training.
DATA_ZIP_PATH = REPO_ROOT / "daisee_crop_cache_v1.zip"

# Extracted cache folder in the repository root. It must directly contain
# Train/, Validation/, Test/, and crop_cache_manifest.json. It does not need
# to be modified after being copied to the training machine.
CACHE_ROOT = REPO_ROOT / "daisee_crop_cache_v1"

# The cache-build JSON is only a summary and contains no training labels.
CACHE_BUILD_MANIFEST = CACHE_ROOT / "crop_cache_manifest.json"

# Keep the three small official DAiSEE label CSVs with the GitHub code rather
# than modifying/re-sending the large cache archive:
# Labels/TrainLabels.csv
# Labels/ValidationLabels.csv
# Labels/TestLabels.csv
LABELS_ROOT = REPO_ROOT / "Labels"

# Training creates curves, histories, checkpoints, and confusion matrices here.
OUTPUT_ROOT = REPO_ROOT / "outputs"

# Leave empty to start a new run; set to a checkpoint path to resume.
RESUME_CHECKPOINT = ""
