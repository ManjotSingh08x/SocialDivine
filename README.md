# Thermal-GeoLoc

Edge visual geo-localization for unmanned aerial vehicles (UAVs) operating in GNSS-denied environments, matching single downward-facing long-wave infrared (LWIR) thermal frames against high-resolution optical satellite imagery. Designed for fully offline, low-power deployment on embedded GPUs (15 W NVIDIA Jetson Orin NX), the pipeline follows a retrieve-then-verify architecture with 3D terrain verification and explicit abstention when geometric certainty is not met.

## System Architecture

### Online Localization Pipeline

![Inference Architecture](docs/assets/architecture.png)

Each incoming thermal frame (accompanied by camera intrinsics, IMU attitude, barometric/relative altitude, and a coarse search center) passes through five stages:

1. **Query Rectification & Flat-Field Correction**: The raw 16-bit LWIR frame is undistorted, contrast-normalized (2nd–98th percentile stretch), and paired with a flat-fielded view whose smooth radial lens glow and vignetting are removed via a Huber-fitted polynomial surface. Using IMU attitude and a Copernicus GLO-30 DEM altitude correction (whenever takeoff and local terrain elevations diverge by more than 40 m), viewing rays are projected onto a north-up metric ground grid so the thermal image matches the satellite map in orientation and metric scale.
2. **Altitude-Adaptive Coarse Retrieval**: At altitudes ≥ 200 m AGL, a Canny edge map of the rectified thermal frame is encoded by a self-supervised CAEVL-MixVPR network and compared against memory-mapped map tile descriptors to retrieve the top-128 candidates. Full-disc gradient-orientation correlation (DSMAC) over rotated and scaled templates injects additional correlation peaks, and multimodal reranking (CFOG + RIFT) fuses structural and phase-congruency scores to select the top `K = 24` candidates. Below 200 m AGL—where the small ground footprint weakens global descriptors—the pipeline switches to finer 1.6 m/px full-disc DSMAC (32 peaks) reranked by CFOG + RIFT alone.
3. **Multi-Stage Fine Matching Cascade & Hard-Frame Rescue**: Candidates are evaluated in reranked order using epipolar DISK keypoints and a LightGlue matcher fine-tuned on synthetic thermal-to-satellite pairs, stopping at the first verified hit. If primary 1.0× matching does not verify, a progressive rescue cascade widens the search using contrast-enhanced/smoothed views (CLAHE and digital detail enhancement), lower-ranked candidates, four-corner shifted crops for large ground footprints, and gradient-orientation realignment—applying progressively stricter geometric thresholds at every fallback stage.
4. **3D Satellite-on-DEM Verification & Huber MAP-PnP Pose Estimation**: For every candidate passing 2D matching, the satellite orthomosaic is projected onto the local Copernicus GLO-30 elevation surface from the initial pose estimate and re-matched in camera perspective. A 6-DoF MAP-PnP solver with a robust Huber loss and an IMU attitude prior estimates the final camera pose and WGS84 coordinates. Predictions are accepted only if they pass all six geometric checks (inlier count, reprojection error, 4×4 spatial inlier coverage, altitude consistency, IMU tilt/yaw consistency, and search-radius bounds); otherwise the system abstains (`no_match`).
5. **Edge Memory & Latency Management**: Logical PyTorch batching (running DISK once on a shared crop, integer-index descriptor gathering, and batched LightGlue quad matching) eliminates transient GPU memory spikes. Five optional CUDA kernels accelerate retrieval search, map rendering, DSMAC gradients/peaks, and phase-congruency reranking (with automatic PyTorch fallbacks), while a 29 s internal soft deadline skips late fallback tiers to prevent frame overruns.

### Offline Map Preprocessing

![Offline Map Preprocessing](docs/assets/preprocessing.png)

Before flight, each target region is converted once on a workstation GPU into a compact, read-only searchable store:

- **Multi-GSD Map Pyramid**: High-resolution satellite scenes (e.g., 0.28 m/px GeoTIFFs) are contrast-stretched (2–98%), mosaicked newest-on-top, tiled losslessly (256 px DEFLATE), and built into ×4 to ×256 overviews for fast cropping.
- **Memory-Mapped Descriptor Store**: Overlapping 256×256 tiles (50% overlap) are rendered across 13 ground sampling distances (0.57–36 m/px), converted to Canny edge maps, encoded into 1024-d CAEVL-MixVPR embeddings, centered per GSD level, L2-normalized, and stored as fp16 memory-mapped arrays indexed by level and WGS84 coordinates.
- **Auxiliary Inputs**: Copernicus GLO-30 DEM tiles provide 3D terrain geometry for pose verification, and a thermal-domain mean descriptor centers incoming query embeddings at runtime.

## Key Features

- **Zero Real Paired Thermal Training Data**: Both the coarse retrieval encoder (CAEVL-MixVPR) and fine matcher (DISK + LightGlue) train purely from satellite imagery, 3D elevation maps, and physics-based synthetic thermal renderings.
- **3D Terrain-Aware Verification**: Projecting the reference satellite map onto a 3D DEM before MAP-PnP refinement cuts median localization error from 11.96 m (planar homography) to 8.58 m.
- **High-Precision Abstention**: Six-gate geometric verification and stricter fallback thresholds achieve a 96.2% answer rate with near-zero false positives.
- **Altitude-Adaptive Retrieval (100–3000 m AGL)**: Automatically transitions between descriptor-plus-correlation retrieval at medium/high altitudes and fine-grid DSMAC below 200 m AGL.
- **Embedded-First Performance**: Runs completely offline on a 15 W NVIDIA Jetson Orin NX (16 GB) in 9.61 s mean / 28.93 s worst-case latency with 9.49 GiB peak RAM and 0.5 MB fine-stage GPU spike.
- **Modular Backends**: Pluggable coarse encoders (`caevl`, `mixvpr`, `dinov3`) and fine matchers (`disk_lg`, `xoftr`, `minima_xoftr`, `sp_lg`, `loftr`, `roma`) configurable via JSON overrides without modifying code.

## Repository Structure

```text
thermal-geoloc/
├── src/thermal_geoloc/       # Core localization package (rectification, coarse retrieval, cascade, DEM PnP, CUDA kernels, server)
├── scripts/                  # CLI entrypoints (preprocess.py, infer.py, serve.py, check_gpu.py, download_models.py)
│   └── train/                # Self-supervised & synthetic fine-tuning scripts (CAEVL, DISK, LightGlue, optional Modal runner)
├── configs/                  # Preset JSON override files (default.json, mixvpr_coarse.json, xoftr_fallback.json)
├── models/                   # Weight manifest (manifest.json) and setup instructions (README.md)
├── docker/                   # Standalone Dockerfiles for x86_64 GPUs and NVIDIA Jetson (JetPack 6)
├── tests/                    # Unit and contract test suite
└── docs/                     # Technical report, presentation slides, and architecture diagrams (docs/assets/)
```

## Quickstart

### 1. Installation

Requires Python 3.10+, PyTorch with CUDA, GDAL/Rasterio, and OpenCV.

```bash
pip install -r requirements.txt
pip install -e .

# Optional: verify GPU visibility and compile custom CUDA kernels for your GPU architecture
python3 scripts/check_gpu.py
python3 -m thermal_geoloc.kernels.build
```

If custom CUDA kernels are not built, the pipeline automatically falls back to pure-PyTorch implementations.

### 2. Model Weights & DEM Setup

Required weights (`caevl.pt`, epipolar `DISK`, and fine-tuned `LightGlue`), optional alternative backend checkpoints, and Copernicus GLO-30 DEM tiles are catalogued in [models/README.md](models/README.md) and [models/manifest.json](models/manifest.json).

```bash
# Populate and verify weights from a local archive or mirror URL
python3 scripts/download_models.py --source /path/to/weights_or_url --models-dir models

# Verify existing weights against SHA-256 checksums
python3 scripts/download_models.py --models-dir models --verify-only
```

Point the runtime to your model directory via `GEOLOC_MODELS=/path/to/models` (defaults to `/data/models`).

### 3. Offline Map Preprocessing

Index raw satellite GeoTIFFs and DEM tiles into a memory-mapped reference store:

```bash
python3 scripts/preprocess.py \
  --map-dir /path/to/satellite_geotiffs \
  --dem-dir /path/to/copernicus_dem \
  --out-dir /path/to/ref_store
# Equivalent console script: thermal-geoloc-preprocess --map-dir ... --dem-dir ... --out-dir ...
```

### 4. Batch Inference

Run single-frame geo-localization over a directory of thermal frames and metadata:

```bash
python3 scripts/infer.py \
  --ref-dir /path/to/ref_store \
  --input-dir /path/to/thermal_frames \
  --output /path/to/predictions.json
# Equivalent console script: thermal-geoloc-infer --ref-dir ... --input-dir ... --output ...
```

Pass `--overrides configs/default.json` (or set `GEOLOC_OVERRIDES`) to customize pipeline parameters.

### 5. Streaming Server

For flight-computer integration, launch the supervised stdin/stdout JSONL localization server (automatically isolates GPU worker state and enforces per-frame timeouts):

```bash
GEOLOC_PREPROCESS=/path/to/ref_store GEOLOC_MODELS=/path/to/models python3 scripts/serve.py
# Equivalent console script: thermal-geoloc-serve
```

### 6. Optional Fine-Tuning

Domain-specific adaptation scripts for the CAEVL coarse encoder, DISK keypoint decoder, and LightGlue matcher (using synthetic thermal pairs rendered from satellite + DEM data) are provided under `scripts/train/`. See [scripts/train/README.md](scripts/train/README.md) for data preparation, local PyTorch training, and optional cloud execution.

### 7. Docker

Standalone containers are provided for workstation GPUs (CUDA 12.8 / PyTorch 2.8) and NVIDIA Jetson Orin (JetPack 6 / `r36`):

```bash
# x86_64 CUDA workstation
docker build -f docker/Dockerfile.x86 -t thermal-geoloc:x86 .

# NVIDIA Jetson (arm64 / JetPack 6)
docker build -f docker/Dockerfile.jetson -t thermal-geoloc:jetson .
```

### 8. Tests

```bash
pytest
```

## Optional Backends & Configuration

Every runtime parameter in `src/thermal_geoloc/settings.py` can be overridden without editing code by setting the `GEOLOC_OVERRIDES` environment variable to a JSON file path (or passing `--overrides` to `scripts/infer.py`). Nested dictionaries support dotted keys (for example, `CASCADE_CONFIG.s1_k` or `KERNELS.render`).

- **Coarse retrieval encoders** (`RETRIEVAL_ENCODER`): `caevl` (default, CAEVL-MixVPR on Canny edges), `mixvpr`, `dinov3`, or `dinov3_canny`.
- **Fine matchers** (`MATCHER` / `MATCHER2` with `FINE_SCHEDULE`: `cascade`, `two_pass`, or `interleave`): `disk_lg` (default epipolar DISK + LightGlue), `xoftr`, `minima_xoftr`, `sp_lg`, `loftr`, or `roma`.
- Ready-to-use presets live in [configs/](configs/) (`default.json`, `mixvpr_coarse.json`, `xoftr_fallback.json`).

```bash
GEOLOC_OVERRIDES=configs/xoftr_fallback.json python3 scripts/infer.py \
  --ref-dir /path/to/ref_store --input-dir /path/to/thermal_frames --output predictions.json
```

## Benchmarks

Evaluated on a 400-frame held-out thermal UAV benchmark spanning 100–3000 m AGL over arid terrain (78.5 km² search disc per frame, 5 km search radius) running fully offline on a **15 W NVIDIA Jetson Orin NX (16 GB)**.

| Metric / Stage | Baseline | Final Pipeline | Notes |
| :--- | :--- | :--- | :--- |
| **Coarse Retrieval Recall (R@1 / R@24)** | 9.4% / 62.6% (DINOv3 ViT-L, centred) | **83.6% / 96.6%** | CAEVL-MixVPR + Full-Disc DSMAC + CFOG/RIFT reranking |
| **Fine Matcher Oracle Availability** | 62.8% (XoFTR fp16, 709–1270 ms/cand) | **89.5%** (497 med. inliers, 225 ms/cand) | Epipolar DISK + fine-tuned LightGlue on ground-truth tile |
| **Median Localization Error** | 11.96 m (homography) / 9.88 m (flat PnP) | **8.58 m** | 3D Copernicus GLO-30 DEM projection + Huber MAP-PnP |
| **Low-Altitude Availability (< 200 m AGL)** | 77.6% (standard branch) | **100.0%** | 1.6 m/px DSMAC (32 peaks) + CFOG/RIFT, 0 false positives |
| **End-to-End Reliability** | — | **96.2% answer rate** | Near-zero false positives (1 wrong in 500 frames; 0 in edge run) |
| **Edge Inference Latency (Orin NX 15 W)** | 28.40 s mean / 74.20 s max | **9.61 s mean / 28.93 s max** | 4.67 s coarse + 4.86 s fine; 0 timeouts or restarts |
| **Edge Memory Footprint (Orin NX 15 W)** | 14.80 GiB peak RAM / 848 MB GPU spike | **9.49 GiB peak RAM / 0.5 MB spike** | Logical PyTorch batching + 5 custom CUDA kernels |
| **Offline Map Preprocessing (16 GB GPU)** | — | **~10 min / ~4.8 GB store** | 13 GSD levels (0.57–36 m/px), fp16 memory-mapped descriptors |

**Table explanation:** Each row isolates a core subsystem or deployment constraint measured on the same held-out evaluation split (`Baseline` vs `Final Pipeline`). Coarse recall (`R@1`, `R@24`) measures whether the ground-truth map tile ranks in the top 1 or top 24 candidates before fine matching; fine matcher oracle availability measures verified match rate given the true tile at a uniform 30-inlier gate; median localization error compares planar homography, flat-ground PnP, and 3D DEM-backed MAP-PnP; edge latency and memory are end-to-end wall-clock and peak unified-memory figures on a 15 W Jetson Orin NX. Takeaway: combining self-supervised edge retrieval, full-disc correlation, synthetic fine-tuned local matching, and 3D terrain verification delivers sub-9 m median accuracy and 96.2% coverage under a strict 30 s embedded budget.

## Documentation

- [Technical Report](docs/technical_report.pdf) — full methodology, synthetic training procedure, ablation studies, and embedded optimization analysis
- [Presentation Slides](docs/presentation_slides.pdf) — concise visual overview of the pipeline, design choices, and edge deployment results

## License & Acknowledgments

Released under the [Apache License 2.0](LICENSE).

This project builds on and gratefully acknowledges the following open-source methods and datasets:

- [DISK](https://github.com/cvlab-epfl/disk) (Tyszkiewicz et al., NeurIPS 2020) — local keypoint detection and description
- [LightGlue](https://github.com/cvlab-epfl/LightGlue) (Lindenberger et al., ICCV 2023) — fast transformer-based feature matching
- [CAEVL](https://arxiv.org/abs/2512.02737) (Amadei et al., WACV 2026) & [MixVPR](https://github.com/amaralibey/MixVPR) (Ali-bey et al., WACV 2023) — self-supervised visual geo-localization
- [MINIMA](https://github.com/LSXI7/MINIMA) — cross-modal image matching models (optional backends; see vendored license under `src/thermal_geoloc/minima/`)
- [Copernicus GLO-30 DEM](https://doi.org/10.5270/ESA-c5d3d65) (European Space Agency) — global 30 m digital elevation model
