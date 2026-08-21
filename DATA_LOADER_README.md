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
    num_frames=10,
    rotation_degrees=10.0,
)
loader = build_dataloader(dataset, batch_size=2, num_workers=8)
```

Workers use the safe `spawn` start method, one PyTorch CPU thread per worker,
persistent processes, and a finite first-batch timeout by default. This avoids
forking the Linux training process after CUDA/thread-pool initialization. On a
DGX Spark, the training entry point also disables pinned-memory staging for the
GB10 unified-memory GPU.

The returned target order is always:

```text
[Engagement, Boredom, Confusion, Frustration]
```

Images stay as `torch.uint8` with batch shape `[B,T,C,H,W]`. Transfer each
active view with `non_blocking=True`, then apply `ImageNetNormalize` on the
accelerator before the DenseNet forward pass. Benchmark the actual cache before
a long run instead of assuming that more workers are faster:

```bash
python scripts/benchmark_data_loader.py --experiment a3 --workers 0 2 4 8
```

Pass the recommended count to training with `--num-workers N`. If worker
multiprocessing is unhealthy, `--num-workers 0` is the safe fallback.

Run the included contract tests without installing any extra test package:

```bash
python -m unittest discover -s tests -v
```
