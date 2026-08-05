# DAiSEE Crop-Based SECA-BiLSTM (A3)

End-to-end controlled experiment using synchronized **global**, **face**, and
**eyes** crops. The model uses three independent DenseNet-121 encoders, 128-D
position-aware view tokens, masked SECA cross-view attention, a two-layer
BiLSTM, temporal attention pooling, and four DAiSEE classification heads.

## Files

| File | Purpose |
| --- | --- |
| `paths.py` | Resolves the dataset, labels, and outputs from the repository root. |
| `add_positional_metadata_to_cache.py` | Optionally writes sidecars; the real v1 cache can also be read directly. |
| `preflight.py` | Validates label/cache matching and the real positional metadata before training. |
| `dataset.py` | Loads caches and samples 10 different segment-random frames each training epoch. |
| `densenet121_crop_encoder.py` | One DenseNet-121 crop encoder; `model.py` calls it three times with separate weights. |
| `seca_token_fusion.py` | Builds global/face/eyes tokens and applies masked SECA fusion. |
| `bilstm_temporal_attention.py` | Two vertically stacked BiLSTM layers and temporal attention pooling. |
| `model.py` | Connects the full architecture and the four task heads. |
| `train.py` | Training, joint early stopping, resume, histories, curves, checkpoints, and confusion matrices. |

## Expected cache contract

One compressed `.npz` file represents one clip. Frame arrays must be synchronized
and use either `[N,H,W,C]` or `[N,C,H,W]` layout.

Recognized frame keys:

- Global: `global_frames`, `global`, `frames_global`, or `frames`
- Face: `face_frames`, `face`, or `frames_face`
- Eyes: `eyes_frames`, `eye_frames`, `eyes`, `eye`, or `frames_eyes`

The supplied `daisee_crop_cache_v1` format is supported natively. It stores:

- `global [N,224,224,3]`
- `face [N,160,160,3]`
- `eyes [N,64,128,3]`
- `geometry [N,3,7]`
- `view_mask [N,3]`
- `bboxes [N,3,4]`
- `frame_ids [N]`
- `view_order = [global, face, eyes]`

The loader consumes the existing normalized `geometry` and `view_mask` fields
and computes the deterministic 128-D temporal Fourier code from `frame_ids` in
memory. It does not fabricate boxes and does not need to rewrite the large
pixel caches.

Important: if a cache contains only already-cropped pixels and does not retain
the original face/eyes bounding boxes, the original ROI position cannot be
reconstructed from the crop. Do not treat a full-frame fallback as genuine ROI
geometry. Restore the box metadata from the crop-building stage when the
position-aware ablation must be scientifically valid.

The optional augmentation script can write the same model inputs to compact
`*.positions.npz` sidecars:

- `roi_geometry [N,3,7]`: normalized `cx,cy,w,h,area,quality,valid`
- `temporal_position [N]`
- `temporal_positional_encoding [N,128]`
- `view_mask [N,3]`

The default is a small `clip.npz.positions.npz` sidecar, leaving the expensive
pixel cache untouched. Training reads sidecars automatically. Use
`--write-mode inplace` to atomically insert the same arrays into each original
cache.

## Labels (required, stored locally at the repository root)

`crop_cache_manifest.json` is only a cache-build summary. It contains cache
counts and configuration but **does not contain the four training targets**.

Copy these three original files from the DAiSEE download into `Labels/` beside
`train.py`:

```text
Labels/
  TrainLabels.csv
  ValidationLabels.csv
  TestLabels.csv
```

The standard columns `ClipID`, `Boredom`, `Engagement`, `Confusion`, and
`Frustration` are read directly. The loader matches `ClipID` to the `.npz`
filename inside the corresponding split. Label rows without a corresponding
processed cache are reported and skipped; cached clips with no label are never
used.

### Optional custom label manifest

Use CSV or JSON. CSV needs these columns (recognized capitalization aliases are
also accepted):

```csv
clip_id,split,cache_path,engagement,boredom,confusion,frustration
1100011002,Train,Train/110001/1100011002.npz,2,1,0,0
1100012001,Validation,Validation/110001/1100012001.npz,3,0,1,0
1100013001,Test,Test/110001/1100013001.npz,2,1,0,1
```

`cache_path` may be absolute or relative to `CACHE_ROOT`. If omitted, the loader
indexes `.npz` files recursively by clip ID and requires a unique match.

## Setup and run

This GitHub repository uses a **flattened layout**. The Python files, extracted
dataset, and label directory are all directly inside the repository root. Do
not create a `daisee_crop_seca_bilstm/` subdirectory.

The required Tesla layout is:

```text
Tesla_Engagement_Pipeline/
  train.py
  model.py
  preflight.py
  requirements.txt
  daisee_crop_cache_v1/
    Train/
    Validation/
    Test/
    crop_cache_manifest.json
  Labels/
    TrainLabels.csv
    ValidationLabels.csv
    TestLabels.csv
```

`daisee_crop_cache_v1/`, its ZIP, `Labels/`, and generated outputs are local
machine data and are intentionally ignored by Git. Pulling a code update does
not delete or relocate them.

1. Pull the latest code from the repository root:

```bash
cd ~/Tesla_Engagement_Pipeline
git pull origin main
```

2. If the dataset is still zipped, extract it into the same root. The archive
   must contain the top-level `daisee_crop_cache_v1/` directory:

```bash
unzip daisee_crop_cache_v1.zip -d .
```

3. Activate the Tesla virtual environment and install the pinned CUDA 12.8
   packages plus the test runner:

```bash
source venv/bin/activate
python -m pip install -r requirements.txt
```

4. Validate paths, labels, cache matching, and position metadata before using
   the GPU:

```bash
python preflight.py
```

5. Run the component tests, including the CUDA-AMP dtype regression test:

```bash
python -m pytest -q
```

6. Verify a complete forward pass:

```bash
python smoke_test.py
```

7. Start training only after all commands above pass:

```bash
python train.py
```

Optional: precompute compact position sidecars. This now understands the real
consolidated `geometry`, `bboxes`, and `view_mask` keys:

```bash
python add_positional_metadata_to_cache.py
```

Useful overrides:

```bash
python train.py \
  --cache-root /data/daisee_crop_cache_v1 \
  --labels-root /home/ubuntu/Tesla_Engagement_Pipeline/Labels \
  --output-root /data/daisee/outputs \
  --batch-size 2 --workers 4 --device cuda
```

Resume with the run's latest checkpoint:

```bash
python train.py --resume /path/to/latest_model.pt
```

The default experiment is from scratch, as specified by the controlled
architecture. `--pretrained-backbones` intentionally changes that experiment.

## CUDA mixed-precision safety

Training uses AMP on CUDA. DenseNet can therefore return `float16` features
from `float32` image tensors. The masked-view scatter buffer in `model.py` is
created from the encoder output, so its dtype and device always match before
`index_copy` runs. This prevents:

```text
RuntimeError: index_copy_(): self and source expected to have the same dtype,
but got (self) Float and (source) Half
```

The regression test `test_encode_views_preserves_amp_encoder_dtype` reproduces
that exact mixed-dtype condition and also checks that gradients still reach all
three encoders. If this error appears on the Tesla after an update, stop rather
than disabling AMP or editing tensors manually. Confirm that `git pull origin
main` completed, then rerun `python -m pytest -q` before restarting training.

## Ten-frame sampling

Each clip is divided into 10 equal temporal segments. During training, one frame
is sampled from every segment using an epoch- and clip-dependent seed. Therefore
the selection changes each epoch while remaining reproducible. Validation and
test always use the fixed center frame of each segment. DataLoader workers are
restarted every epoch so this behavior is correct on both Windows (`spawn`) and
Ubuntu (`fork`).

## Early stopping and best checkpoint

Early-stop counting is disabled through epoch 149 and starts at epoch 150. Model
selection and stopping use the joint score

`validation mean macro-F1 - 0.10 * validation mean cross-entropy`.

Thus neither the checkpoint nor the stop decision depends only on macro-F1.
The patience is 20 counted epochs. These values live in `config.py`.

## Output tree

```text
OUTPUT_ROOT/
  daisee_crop_seca_bilstm_a3/
    curves/
      all_tasks_loss.png
      all_tasks_macro_f1.png
      all_tasks_accuracy.png
      overall_mean_curves.png
    history/
      history.json
      history.csv
      final_evaluation.json
    models/
      best_model.pt
      latest_model.pt
    confusion_matrices/
      validation/  (all four tasks as PNG + NPY)
      test/        (all four tasks as PNG + NPY)
```

Training bars use `leave=False`, so the current epoch bar is replaced. A static
`Previous epoch output` line remains separately after each completed epoch.

## Windows versus Ubuntu

The Python architecture and saved checkpoint format are the same. Only the
environment differs:

- Windows paths should be raw strings such as `r"D:\\DAiSEE\\crop_cache"`;
  Ubuntu paths look like `"/data/DAiSEE/crop_cache"`.
- The `if __name__ == "__main__"` guard is already present for Windows workers.
- For debugging a Windows worker/pickling problem, try `--workers 0`; Ubuntu/DGX
  normally handles `--workers 4` or higher.
- This handoff pins the requested PyTorch CUDA 12.8 (`cu128`) build.
  Do not copy a Windows virtual environment to Ubuntu; recreate the environment.
- Checkpoints, `.npz` caches, JSON/CSV histories, and source files are portable.
