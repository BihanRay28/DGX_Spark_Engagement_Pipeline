"""Portable repository-relative paths for the GitHub handoff."""

from pathlib import Path


# Automatically resolves the repository directory after it is cloned.
REPO_ROOT = Path(__file__).resolve().parent.parent

# Optional archive supplied beside the code in the repository root.
# The model does not read from the ZIP; extract it before training.
DATA_ZIP_PATH = REPO_ROOT / "daisee_crop_cache_v1.zip"

# Extracted cache folder in the repository root. It must directly contain
# Train/, Validation/, Test/, and crop_cache_manifest.json.
CACHE_ROOT = REPO_ROOT / "daisee_crop_cache_v1"

# Manifest supplied inside the extracted cache folder.
MANIFEST_PATH = CACHE_ROOT / "crop_cache_manifest.json"

# Training creates curves, histories, checkpoints, and confusion matrices here.
OUTPUT_ROOT = REPO_ROOT / "outputs"

# Leave empty to start a new run; set to a checkpoint path to resume.
RESUME_CHECKPOINT = ""
