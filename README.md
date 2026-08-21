# DGX Spark DAiSEE Engagement Pipeline

End-to-end PyTorch training code for the crop-based DAiSEE ablation study used in the Emotion-Aware Smart Classroom Cognitive Analysis project. The pipeline predicts four clip-level targets - Engagement, Boredom, Confusion, and Frustration - at DAiSEE levels 0-3.

The current A1/A2/A3 training policy implements the supervisor-requested response to train/validation divergence: L2 regularization, synchronized rotation augmentation, dropout 0.50, 10 frames per clip, at least 150 completed epochs, and early stopping with patience 10 only after epoch 150.

![DAiSEE crop-based SECA-BiLSTM architecture](docs/DAiSEE_Crop_Based_SECA_BiLSTM_Architecture.png)

[Open the full architecture PDF](docs/DAiSEE_Crop_Based_SECA_BiLSTM_Architecture.pdf)

## What changed for the regularized runs

| Setting | A1 / A2 / A3 default | Behavior |
|---|---:|---|
| Frames per clip | 10 | Random segment sample for training; deterministic segment centers for validation/test |
| Rotation augmentation | ±10 degrees | One sampled angle is applied to all 10 frames and every active crop view in a training clip |
| Dropout | 0.50 | BiLSTM and temporal attention for A1; SECA, BiLSTM, and temporal attention for A2/A3 |
| L2 coefficient | `1e-4` | Coupled weight decay in `torch.optim.Adam` |
| Maximum epochs | 300 | Safety cap for unattended runs |
| Minimum epochs | 150 | Patience does not accumulate during epochs 1-150 |
| Early-stopping patience | 10 | Starts at epoch 151 and monitors validation mean macro-F1 |
| Resume policy | `none` | Every default invocation starts with new model/optimizer state |
| Output root | `outputs_regularized_10frame/` | Kept separate from the historical `outputs/` experiments |

The best checkpoint is selected only by validation mean macro-F1. Test metrics are produced after reloading that checkpoint; the test split is never used for checkpoint selection.

## Ablations and model flow

| Experiment | Active views | Cross-view fusion | Temporal path |
|---|---|---|---|
| B1 | Global | None | DenseNet-121 → temporal attention |
| A1 | Global | Exact SECA bypass | DenseNet-121 → 128-D token → two-layer BiLSTM → temporal attention |
| A2 | Global + face | Masked SECA | Independent DenseNet-121 branches → tokens → SECA → BiLSTM → temporal attention |
| A3 | Global + face + eyes | Masked SECA | Three independent DenseNet-121 branches → tokens → SECA → BiLSTM → temporal attention |

All experiments end in four independent four-class heads. The training objective is the arithmetic mean of four ordinary cross-entropy losses; no focal, ordinal, semantic-expert, or auxiliary loss is hidden in the engine.

The main modules are intentionally separated:

- `src/data/`: NPZ/label pairing, 10-segment frame sampling, synchronized rotation, and uint8 tensor layout conversion.
- `src/models/`: DenseNet-121 branches, crop tokens, masked SECA, BiLSTM, temporal attention, and task heads.
- `src/engine/`: batch preparation, training/evaluation, metrics, checkpointing, plots, and protected early stopping.
- `src/experiment_configs.py`: the single source of truth for A1/A2/A3 training policy.
- `src/train.py`: command-line assembly only.

## Requirements

- Python 3.10 or newer
- A CUDA-capable PyTorch installation for practical training
- The DAiSEE crop cache in the layout below (label CSVs are included)

On DGX Spark, start with an NVIDIA-supported CUDA PyTorch/torchvision environment for Linux ARM64. Do not copy an x86-only wheel URL into the DGX setup.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Data layout

The large DAiSEE crop cache is not committed. Place the prepared cache beside `src/`; the three label CSVs are included under `Labels/`:

```text
project-root/
├── daisee_crop_cache_v1/
│   ├── crop_cache_manifest.json
│   ├── Train/<person_id>/<clip_id>.npz
│   ├── Validation/<person_id>/<clip_id>.npz
│   └── Test/<person_id>/<clip_id>.npz
├── Labels/
│   ├── TrainLabels.csv
│   ├── ValidationLabels.csv
│   └── TestLabels.csv
├── src/
├── tests/
└── requirements.txt
```

Every NPZ archive must contain `global`, `face`, `eyes`, `frame_ids`, `geometry`, `view_mask`, and `view_order`. Only the views needed by the selected experiment are decompressed. See [DATA_LOADER_README.md](DATA_LOADER_README.md) for the cache contract and loader example.

A sanitized [manifest example](examples/crop_cache_manifest.example.json) shows the required cache-level fields.

## Run one ablation

From the repository root:

```bash
python -m src.train --experiment a1
python -m src.train --experiment a2
python -m src.train --experiment a3
```

Each command creates a unique directory such as:

```text
outputs_regularized_10frame/a3_regularized_10f_20260821_083900_123456/
```

If a fresh-run destination already contains files, training stops instead of overwriting or silently resuming it.

## Run A1, A2, and A3 sequentially

DGX/Linux:

```bash
chmod +x scripts/run_regularized_ablations.sh
./scripts/run_regularized_ablations.sh
```

Windows PowerShell:

```powershell
.\scripts\run_regularized_ablations.ps1 -PythonBin .\.venv\Scripts\python.exe
```

Extra CLI arguments are forwarded to every ablation. For example, a DGX memory-constrained run can reduce the per-step batch while preserving the effective batch through accumulation:

```bash
./scripts/run_regularized_ablations.sh \
  --batch-size 2 \
  --gradient-accumulation-steps 2
```

Do not pass one shared `--run-name` through the wrapper: the script deliberately generates a distinct A1/A2/A3 name under one timestamped run group.

To run only selected ablations, list them explicitly:

```bash
EXPERIMENTS="a1 a3" ./scripts/run_regularized_ablations.sh
```

```powershell
.\scripts\run_regularized_ablations.ps1 -Experiments a1,a3
```

## DGX Spark loader preflight

The production loader starts workers with `spawn`, limits each worker to one PyTorch CPU thread, keeps workers alive between epochs, and applies a 120-second batch timeout. This avoids inheriting CUDA and host thread-pool state through Linux `fork`, which can leave the parent and every worker asleep before epoch 1. Pinned-memory staging is automatically disabled on the GB10 unified-memory GPU.

Before leaving a long run unattended, measure the real cache path without constructing a model or CUDA context:

```bash
python scripts/benchmark_data_loader.py --experiment a3 --workers 0 2 4 8
```

Use the reported recommendation for the training launch, for example:

```bash
./scripts/run_regularized_ablations.sh --num-workers 4
```

The benchmark reports first-batch latency and steady clip throughput. A worker failure now exits with a timeout instead of appearing stuck indefinitely. `--num-workers 0` remains the safe fallback if multiprocessing is unhealthy.

The 150-epoch minimum is a substantially longer policy than the earlier runs that stopped after roughly 25-46 epochs. Reverting from 15 to 10 frames reduces per-clip work, but it does not make all three 150-epoch ablations an overnight guarantee. Use the subset option above if the available wall-clock window is shorter.

## Important CLI overrides

```bash
python -m src.train --experiment a3 --help
```

Useful options include:

- `--batch-size`, `--num-workers`, and `--prefetch-factor` for DGX memory/throughput tuning.
- `--worker-start-method spawn|forkserver` and `--loader-timeout-seconds` for loader-process diagnostics; keep the safe `spawn` default unless benchmarking proves otherwise.
- `--amp-dtype bfloat16|float16` or `--disable-amp`.
- `--deterministic` for stricter repeatability at a possible performance cost.
- `--no-imagenet-weights` to disable the default ImageNet initialization.
- `--scheduler none` to disable ReduceLROnPlateau.
- `--resume /path/to/latest_checkpoint.pt` only for an intentional recovery. Fresh runs default to `--resume none`.

Changing `--epochs` below `--minimum-epochs` is rejected. The committed defaults satisfy the required 150-epoch minimum and 10-epoch post-warm-up patience contract.

## Output artifacts

Every completed run writes its configuration snapshot and, after each epoch, updates the latest checkpoint, history, validation confusion artifacts, and learning curves. A successful final evaluation includes:

```text
configuration.json
latest_checkpoint.pt
best_model.pt
training_history.csv
training_history.json
best_validation_predictions.csv
test_predictions.csv
final_metrics.json
validation_latest_*.csv|png|pdf
test_*.csv|png|pdf
loss_cost_curve.*
task_loss_curves.*
mean_metric_curves.*
control/
```

`control/` contains safe between-epoch pause/stop signals documented in its generated `README.txt`.

## Validation

Run the complete test suite without DAiSEE data:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

The tests cover tensor/dtype contracts, independent visual branches, the A1 SECA bypass, masked A2/A3 fusion, 10-frame loading, synchronized rotation, coupled L2 optimizer assembly, dropout wiring, and the 150-epoch early-stopping gate.

On the DGX, validate one real batch through the production loader, model, loss, backward pass, and optimizer before launching long runs:

```bash
python tests/test.py --experiment a1 --device cuda
python tests/test.py --experiment a2 --device cuda
python tests/test.py --experiment a3 --device cuda
```

Use `--skip-backward` only for a lower-memory forward-only diagnostic; it is not a replacement for the DGX backward preflight.

## Reproducibility notes

- A seed is supplied to Python, NumPy, PyTorch, and DataLoader workers.
- Validation and test use deterministic segment-center frames and no rotation.
- Training chooses one random frame per temporal segment and one rotation angle per clip.
- Configuration, model/optimizer/scheduler state, RNG state, best metric, and history are checkpointed.
- Default runs intentionally do not resume. Explicit checkpoint recovery remains available for interrupted hardware jobs, but it must be requested.
- The repository ignores the local DAiSEE crop cache, virtual environments, checkpoints, old outputs, and generated reports.
