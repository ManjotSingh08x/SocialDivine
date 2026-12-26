# Model Weights & Elevation Data

Model checkpoints and digital elevation model (DEM) tiles are not committed to Git. Place or sync them into `models/` (or point `GEOLOC_MODELS=/path/to/models` at an external directory) before running offline preprocessing or inference.

## Required Weights (Default Pipeline)

| Artifact | Expected Path | Role | SHA-256 (prefix) | License |
|---|---|---|---|---|
| CAEVL Encoder | `models/caevl/caevl.pt` | Edge-based coarse tile retrieval | `23181069705b` | Apache-2.0 |
| DISK (Epipolar) | `models/disklg/epipolar-save.pth` | Frozen local keypoint & descriptor extractor | `6e0cf5df4aba` | Apache-2.0 |
| LightGlue (DISK) | `models/disklg/lg_disk_epipolar_v1_p100.pt` | Cross-modal thermal-to-satellite matcher | `0cb435eac63a` | Apache-2.0 |
| Copernicus GLO-30 DEM | `models/dem/*.tif` | 30 m terrain elevation for 3D DEM PnP | Region-specific | Copernicus DEM License |

Table explanation: Lists the three required neural checkpoints and regional DEM tiles needed by the default coarse-to-fine localization pipeline (`RETRIEVAL_ENCODER=caevl`, `FINE_SCHEDULE=cascade`). Full 64-character SHA-256 checksums for all required weights are recorded in `models/manifest.json`. If `models/dem/` contains no tile covering the operating area, the pipeline gracefully falls back to a flat-ground assumption.

## Optional Alternative Backend Weights

| Artifact | Expected Path | Backend Switch | SHA-256 (prefix) | License |
|---|---|---|---|---|
| MixVPR Encoder | `models/mixvpr/mixvpr_all_scenes_vicregl.pt` | `RETRIEVAL_ENCODER=mixvpr` | `caebe40c9a81` | MIT / BSD-3-Clause |
| DINOv3 ViT-L/16 | `models/dinov3/model.safetensors` | `RETRIEVAL_ENCODER=dinov3` | `dcb2e45127cc` | DINOv3 License (Meta) |
| XoFTR 640 | `models/xoftr/weights_xoftr_640.ckpt` | `MATCHER=xoftr` | `6e7f24e553f7` | Apache-2.0 |
| MINIMA LightGlue | `models/minima/minima_lightglue.pth` | `MATCHER2=sp_lg` | `bd981be2f5e8` | Apache-2.0 |
| SuperPoint v1 | `models/minima/superpoint_v1.pth` | `MATCHER2=sp_lg` | `52b670862964` | Non-Commercial Research Only (Magic Leap) |

Table explanation: Lists optional checkpoints used only when overriding the default coarse encoder or fine matcher via configuration JSON or `GEOLOC_OVERRIDES`. Note that SuperPoint v1 carries a non-commercial research license and is never loaded by the default pipeline.

## Expected Directory Layout

```text
models/
├── manifest.json
├── README.md
├── caevl/
│   └── caevl.pt
├── disklg/
│   ├── epipolar-save.pth
│   └── lg_disk_epipolar_v1_p100.pt
├── dem/
│   └── Copernicus_DSM_COG_10_<N|S>XX_00_<E|W>XXX_00_DEM.tif
├── mixvpr/          # optional
├── dinov3/          # optional (Hugging Face model directory)
├── xoftr/           # optional
└── minima/          # optional
```

## Downloading & Verifying Weights

Use `scripts/download_models.py` to sync weights from a local mirror directory or an HTTP(S) base URL and verify SHA-256 digests against `models/manifest.json`:

```bash
# Copy required weights from a local directory and verify SHA-256 checksums
python3 scripts/download_models.py --source /path/to/model_mirror --models-dir models

# Download required + optional backend weights from an HTTP(S) base URL
python3 scripts/download_models.py --source https://example.com/thermal-geoloc-models --models-dir models --include-optional

# Verify already-installed weights offline without downloading anything
python3 scripts/download_models.py --models-dir models --verify-only
```

## Copernicus GLO-30 DEM Tiles

Copernicus GLO-30 30 m Cloud-Optimized GeoTIFFs are publicly distributed on AWS S3 (no account required). For any 1-degree latitude/longitude cell `(lat_floor, lon_floor)` covering your satellite reference map:

```bash
# Example for cell N20..N21, E075..E076:
STEM="Copernicus_DSM_COG_10_N20_00_E075_00_DEM"
mkdir -p models/dem
curl -fL "https://copernicus-dem-30m.s3.amazonaws.com/${STEM}/${STEM}.tif" -o "models/dem/${STEM}.tif"
```

During offline map preprocessing (`scripts/preprocess.py --dem-dir models/dem ...`), matching DEM tiles are automatically indexed alongside the map pyramid.
