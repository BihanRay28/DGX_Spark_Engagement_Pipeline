# DAiSEE direct-NPZ data layer

This bundle implements only the shared path and data-loading layer for `b1`,
`a1`, `a2`, and `a3`. It does not implement or alter the models or trainer.

Expected root layout:

```text
project_root/
├── daisee_crop_cache_v1/
│   ├── crop_cache_manifest.json
│   └── {Train,Validation,Test}/<person_id>/<clip_id>.npz
├── Labels/{TrainLabels,ValidationLabels,TestLabels}.csv
└── src/
```

`crop_cache_manifest.json` is required.  Its `cache_root` field records the
machine where the cache was built and is treated as metadata after copying the
cache elsewhere.  The loader validates its schema, clean status, declared
views, and total archive count against the real `.npz` files.  A lone browser
download named `crop_cache_manifest(1).json` is also accepted.

The manifest is an aggregate summary; it does **not** list a path for every
clip.  Therefore the dataset index is built by scanning the real flat NPZ
layout first.  The label CSVs are joined afterwards and are used only for the
four DAiSEE ground-truth targets.  Video suffixes such as `.avi` and `.mp4`
are removed from `ClipID` before that join.

If a label row has no corresponding archive, it cannot be sampled and is
explicitly reported as skipped.  This handles the known training label
`2100552061` without fabricating `2100552061.npz`; the count and ID are saved
in each run's configuration.  An archive without a label is always an error,
because a supervised training target would be missing.

Basic use:

```python
from src.data import DAiSEECropDataset, build_dataloader

dataset = DAiSEECropDataset(
    split="train",
    experiment="a3",
    num_frames=15,
    rotation_degrees=10.0,
)
loader = build_dataloader(dataset, batch_size=2, num_workers=8)
```

The returned target order is always:

```text
[Engagement, Boredom, Confusion, Frustration]
```

Images stay as `torch.uint8` with batch shape `[B,T,C,H,W]`. Transfer each
active view with `non_blocking=True`, then apply `ImageNetNormalize` on the
accelerator before the DenseNet forward pass. Start with 8 workers and benchmark
4, 8, 12, and 16 on the DGX Spark. `pin_memory` is configurable because its
benefit should be measured on the Spark's unified-memory platform.

Run the included contract tests without installing any extra test package:

```bash
python -m unittest discover -s tests -v
```
