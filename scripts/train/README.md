# Training Pipeline

Self-supervised and synthetic-physics training scripts for all neural components of **Thermal-GeoLoc** using satellite reference maps and 30 m digital elevation models (zero paired UAV thermal imagery required).

```text
Satellite GeoTIFFs + Copernicus DEM
  └─► prepare_data.py (pyramids, mmap DEM mosaics, geo-buffered train/val anchors, patch shards)
        ├─► Coarse track: train_coarse.py (CAEVL CNN or MixVPR: Stage-1 AE -> Stage-2 VICRegL)
        │     └─► exports/caevl.pt + exports/caevl_query_mean.json
        └─► Fine track:   train_disk.py (3D DEM InfoNCE on DISK decoder)
                            └─► train_lightglue.py (9-layer cross-modal LightGlue + hard negatives)
                                  └─► exports/disk.pt + exports/lg_disk.pt
```

## Module Overview

| Script / Module | Purpose |
|---|---|
| `config.example.toml` | Annotated configuration template (paths, `[geo]` anti-leakage rules, physics, model hyperparameters) |
| `settings.py` | Typed configuration dataclasses, hardware presets (`auto`, `single_gpu`, `multi_gpu_4`, `large_1gpu`, `multi_gpu_8`, `smoke_cpu`), and local atomic checkpointing |
| `geo_config.py` | Geographic include/exclude bounding boxes, held-out frame exclusion discs, and buffered spatial train/val splitting |
| `prepare_data.py` | Parallel raster pyramids, shared memory-mapped DEM mosaics, spatial anchor filtering, and zero-GeoTIFF patch shards |
| `sim_physics.py` | Vectorized 3D DEM perspective raymarching and procedural LWIR thermal, cloud, and sensor synthesis |
| `train_coarse.py` | Unified Stage-1 denoising edge autoencoder + Stage-2 spatially equivariant VICRegL trainer for CAEVL and MixVPR |
| `train_caevl.py` | Standalone tile-based CAEVL / MixVPR / DINOv3-LoRA coarse encoder trainer |
| `train_disk.py` | Stage-1 fine local descriptor adaptation for DISK (`path_up` decoder-only default or `full` U-Net) |
| `train_lightglue.py` | Stage-2 9-layer cross-modal LightGlue fine-tuning on frozen DISK with hard-distractor & cloud-negative suppression |
| `run_finetune.py` | End-to-end orchestrator enforcing the `DISK -> LightGlue` DAG, multi-GPU `torchrun` launch, and SHA-256 export manifests |
| `modal_app.py` | Optional cloud execution wrapper for running preparation and GPU training on [Modal](https://modal.com) |

Table explanation: Summarizes each module in `scripts/train/` and its role in the end-to-end synthetic thermal training workflow.

## 1. Configuration & Anti-Leakage Setup

Copy `scripts/train/config.example.toml` to a local `config.toml` and update `[run]` paths and optional `[geo]` exclusion rules:

```bash
cp scripts/train/config.example.toml config.toml
```

- Use `[[geo.exclude_bboxes]]` or `geo.exclude_frames_csv` to guarantee that any held-out evaluation region (plus crop footprint and safety buffer) is strictly excluded before anchor generation and shard creation.
- Validation blocks are spatially separated from training blocks by a metric buffer (`geo.val_block_km`, `geo.val_fraction`).

## 2. End-to-End Local PyTorch Training

Dry-run the full DAG to inspect resolved presets, GPU assignments, and commands:

```bash
python3 scripts/train/run_finetune.py \
  --map-dir /path/to/satellite_map \
  --dem-dir /path/to/dem \
  --work-dir /path/to/work_dir \
  --run-dir /path/to/runs/exp1 \
  --config config.toml \
  --models all \
  --dry-run
```

Launch preparation and sequential training (`caevl`, `disk`, `lightglue`) on local GPU(s):

```bash
python3 scripts/train/run_finetune.py \
  --map-dir /path/to/satellite_map \
  --dem-dir /path/to/dem \
  --work-dir /path/to/work_dir \
  --run-dir /path/to/runs/exp1 \
  --config config.toml \
  --models all
```

On multi-GPU nodes, `run_finetune.py` automatically launches `torchrun` DDP per track, or can run coarse and fine tracks concurrently on disjoint GPUs (`--parallel --gpu-map "coarse=0,1;fine=2,3"`).

## 3. Running Individual Stages Locally

Once data is prepared in `--work-dir`, each trainer can be run directly (or with `torchrun --standalone --nproc_per_node=<N>`):

```bash
# Coarse retrieval encoder (CAEVL CNN; use --arch mixvpr for MixVPR)
python3 scripts/train/train_coarse.py \
  --arch cnn --work-dir /path/to/work_dir --run-dir /path/to/runs/caevl --config config.toml

# Stage 1: DISK local feature adaptation
python3 scripts/train/train_disk.py \
  --work-dir /path/to/work_dir --run-dir /path/to/runs/disk --config config.toml

# Stage 2: Cross-modal LightGlue fine-tuning on frozen DISK
python3 scripts/train/train_lightglue.py \
  --work-dir /path/to/work_dir --run-dir /path/to/runs/lightglue \
  --disk-weights /path/to/runs/disk/exports/disk.pt --config config.toml
```

For standalone tile-based CAEVL training (pre-rendered `tiles.npy` + `meta.npz`), use `scripts/train/train_caevl.py`:

```bash
python3 scripts/train/train_caevl.py selftest
python3 scripts/train/train_caevl.py ae      /path/to/tiles /path/to/out
python3 scripts/train/train_caevl.py vicregl /path/to/tiles /path/to/out --init /path/to/out/ae.pt
```

All unified trainers support `--resume` from rolling checkpoints saved in `<run-dir>/checkpoints/` and handle `SIGTERM`/`SIGINT` by saving an emergency checkpoint before exiting.

## 4. Optional Modal Cloud Execution

Install `modal` (`pip install modal`), authenticate (`modal setup`), and upload your reference maps, DEM tiles, and starting checkpoints to the Modal volume (`MODAL_VOLUME`, default `thermal-geoloc-train`):

```bash
# Verify GPU container and volume mounts
modal run scripts/train/modal_app.py --target smoke

# Run preparation (CPU container) + full training DAG (GPU container)
python3 scripts/train/run_finetune.py --modal \
  --map-dir /vol/maps \
  --dem-dir /vol/dem \
  --work-dir /vol/work/v1 \
  --run-dir /vol/runs/v1 \
  --config config.toml \
  --models all
```

Override GPU/CPU sizing via environment variables (`MODAL_GPU`, `MODAL_TRAIN_CPU`, `MODAL_PREP_CPU`, `MODAL_VOLUME`, `MODAL_DETACH=1`).
