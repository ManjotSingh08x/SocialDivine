# Declarations: Team 4389 (End-Term)

Every public dataset, pretrained model, and piece of third-party code used by the end-term solution, with its
licence. This file replaces `midterm/DECLARATIONS.md` and earlier drafts. The mid-term used only DINOv3 and XoFTR.

The end-term solution is this team folder under kit `interface/SPEC.md` v3 (`code/run serve`, `code/preprocess`) with the default hardened
`T11` pipeline (updated 2026-12-05):
- **Coarse retrieval:** CAEVL (`RETRIEVAL_ENCODER = "caevl"`), then DSMAC gradient-orientation correlation, then exact GPU CFOG/RIFT rerank, returning up to `TOP_K = 24` (up to `28` for tail search) candidates. Five verified bit-identical `sm_87` CUDA/C++ kernels (`code/sd/kernels/lib/_sdk_sm87.so`) accelerate retrieval, DSMAC, rendering, and rerank phase congruency on Jetson Orin NX with automatic Python/PyTorch fallback elsewhere.
- **Fine stage `FINE_SCHEDULE = "t11"` (zero dev-drone calibration; per-step wall-clock admission to `DEADLINE_S = 29.0 s`):**
  - DISK (`epipolar`) + team-retrained LightGlue (`lg_disk_epipolar_v1_p100.pt`, all 9 layers): Stage 1 (`K=24`), zero-cost `B_INSIDE` check (`ratio >= 1.5`), Stage 2a (`0.65×` flat-field/CLAHE + raw), Stage 2b (tail ranks `#25–28`), and camera-invariant footprint-gated (`W_fp >= 1250 m`) Stage 2c/2d 4-corner shifted quad fallbacks (single-pass big-patch DISK + batched `B=4` LightGlue);
  - Every accepted match is verified and refined via satellite-on-DEM perspective projection and 2-step spatially stratified Huber MAP-PnP (`scipy.optimize.least_squares`) with `1.5×` verification and `2.0×` polish, reading arbitrary released-region DEM tiles from `<preprocessed_reference_dir>/dem/` (`index.json["dem"]`) with automatic flat-ground fallback if absent or out of bounds.
  - XoFTR is **not** loaded or run by default (`FINE_SCHEDULE = "t11"` uses DISK + LightGlue only).
- **Optional modular fine tiers:** `"t12"` (`code/sd/t12_ops.py`: B1 border erosion, B2 orientation sweep, B3 shared flat-field, B4 flyable-DEM datum correction, B6 Stage 2e orientation-to-Double-Lock, optional B7 patch polish — all non-learned algorithmic blocks), plus frozen legacy tiers `"t8"`, `"t9"`, `"t10"`, `"legacy_final"` kept for comparison.

Every switch named below is in `code/sd/settings.py`.

## 1. Shipped models (in `models/`, loaded by `code/run` and `code/preprocess`)

| Model | File | sha256 | Source | Licence | Training data | Use |
|---|---|---|---|---|---|---|
| CAEVL encoder (team's own weights; all scenes, stage 2 VICRegL, patience 15) | `caevl/caevl.pt` | `23181069705b02123b8e86248829a52ef43d3636742e934dab5d1fec5fa013ef` | Trained by the team with `fine_tuning/caevl/train.py`. Re-implemented from Amadei et al., "Beyond Paired Data: Self-Supervised UAV Geo-Localization from Reference Imagery Alone", WACV 2026, arXiv 2512.02737 | Team's own weights. Paper CC BY 4.0. No code was copied from the authors' repository | Random 512 px renders of the organiser-supplied Cartosat-3 PAN map. No UAV frame and no public dataset. Stage 1 uses a frozen DINOv2-B/14 perceptual loss (section 3) | Coarse retrieval (`RETRIEVAL_ENCODER = "caevl"`): one descriptor per Canny edge map of each map tile and each query |
| DISK, "epipolar" weights (official, frozen) | `disklg/epipolar-save.pth` | `6e0cf5df4abab1fddbf0b62325647c9a6f387453b28c4b986542b7dabda972ee` | DISK authors' release, `github.com/cvlab-epfl/disk` (matching Kornia `DISK.from_pretrained("epipolar")`). Tyszkiewicz, Fua, Trulls, "DISK: Learning local features with policy gradient", NeurIPS 2020 | Apache-2.0 (`github.com/cvlab-epfl/disk` and Kornia `LICENSE`) | MegaDepth (Li & Snavely, CVPR 2018), per Tyszkiewicz et al. (NeurIPS 2020) | Keypoints and descriptors for the DISK+LightGlue matcher (`MATCHER2 = "disk_lg"`, default). Frozen at inference |
| LightGlue for DISK, retrained by the team (`lg_disk_epipolar_v1`, checkpoint p100) | `disklg/lg_disk_epipolar_v1_p100.pt` | `0cb435eac63a57427c7f31832bc067fe5573b8ace5058872bbad645a825f5d8d` | Trained by the team starting from cvg's official LightGlue-for-DISK weights (Lindenberger et al., ICCV 2023), retraining LightGlue on a frozen DISK extractor | Team's own weights (starting weights: `cvg/LightGlue`, Apache-2.0) | **Simulated** thermal frames rendered from the organiser-supplied Cartosat-3 map through the camera model with synthetic thermal appearance. **No drone frame was used for training.** Every training render stays at least 1 km outside all 500 dev frames; checkpoints were selected on held-out map cells | **Default fine matcher** (`FINE_SCHEDULE = "t11"`, plus `"t12"`, `"t8"`, `"t9"`, `"t10"`, `T_TIER_CKPT`). Frozen at inference |
| Copernicus DEM GLO-30 (30 m) | `dem/Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif` (dev fallback; any released-region DEM tiles placed in `models/dem/` or `<map_dir>`) | `749396b83f4315cadad1a9bd0e383883e9fb626ab1038a1475ee56f0ec78e388` (dev tile) | Copernicus DEM GLO-30 (30 m, EGM2008 heights), AWS Open Data Registry `copernicus-dem-30m` | Copernicus DEM Licence (ESA / DLR / Airbus): free worldwide use with attribution ("© DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA; all rights reserved") | Not a learned model: public elevation raster | Elevation source for 3D Sat-on-DEM projection and Huber MAP-PnP. `code/preprocess` indexes all supplied DEM tiles into `index.json["dem"]`; falls back to flat 0 m ground if a query lies outside loaded DEM bounds (section 7) |

Shipped constants derived from organiser data (not models, listed for completeness):

| File | What | Data |
|---|---|---|
| `code/sd/caevl_query_mean.json` | Mean CAEVL query descriptor, subtracted before cosine scoring (`CENTRE_DESCRIPTORS`) | The 100 tuning frames (`tune100.txt`) of the organiser-supplied dev set, computed with `tools/query_mean.py` |
| `code/sd/thermal_mean.json` | The same constant for DINOv3. Used only when `RETRIEVAL_ENCODER = "dinov3"` (not shipped) | 60 tuning frames of the dev set (mid-term) |
| `settings.T_TIERS["t10"]` boresight (+0.525° pitch, −0.212° roll) and focal scale 0.9758 | Camera-mount calibration used only by the optional legacy `FINE_SCHEDULE = "t10"` | Self-supervised from dev tune frames without ground truth. Specific to the dev-set drone; the shipped default `t11` (and `t12`, `t8`, `t9`) use zero calibration (`boresight=0`, `focal_scale=1.0`, `takeoff_dem_m=None`) |

## 2. Shipped code: team implementations (no learned weights)

| Code | Method | Citation | Licence |
|---|---|---|---|
| `code/sd/caevl.py` (+ `fine_tuning/`) | CAEVL edge encoder (inference and self-supervised training) | Amadei et al., WACV 2026, arXiv 2512.02737 (CC BY 4.0) | Team code, written from the paper |
| `code/sd/dsmac.py` | DSMAC gradient-orientation correlation over the search disc | Digital Scene Matching Area Correlator (Boland et al., IEEE TAES 1979); gradient-orientation FFT correlation implemented by team | Team code |
| `code/sd/handcrafted.py`, `code/sd/rerank.py`, `code/sd/rerank_procs.py` | CFOG rerank (masked FFT NCC, Padfield 2012) & RIFT rerank (phase-congruency keypoints, MIM descriptors) | Ye et al., IEEE TGRS 57(11), 2019 (CFOG); Li, Hu, Ai, IEEE TIP 29, 2020 (RIFT) | Team code, written from the papers |
| `code/sd/kernels/` (`csrc/*.{cu,cpp}`, `lib/_sdk_sm87.so`, `lib/BUILD.json`) | Custom CUDA/C++ extensions (`retrieval`, `dsmac_peaks`, `dsmac_grad`, `render`, `phasecong`) prebuilt for Jetson `sm_87` with bit-identical Python/PyTorch fallbacks | Team implementations of exact mathematical ops above | Team code |
| `code/sd/map_proc/` (`build_map.py`, `raster_ops.py`, `embed.py`, `verify.py`) | Parallel lossless map copy, 2-step hierarchical uint8 overview pyramids, multi-tile DEM indexing, and pre-centred CAEVL tile embedding | Team method | Team code |
| `code/sd/ttiers.py`, `code/sd/t12_ops.py`, `code/sd/render_compare_pnp.py`, `code/sd/thermal_preproc.py`, `code/sd/dem.py`, `code/sd/pnp_pose.py` | Default `T11` (and modular `T12` / `T8`–`T10`) fine cascade: flat-field/CLAHE/DDE restorations, 4-corner shifted quad matching, orientation-to-Double-Lock alignment, multi-tile DEM perspective projection, and 2-step Huber MAP-PnP (`scipy.optimize.least_squares`) | Team method; PnP/optimization uses OpenCV and SciPy | Team code |
| `code/sd/supervisor.py`, `code/sd/serve.py`, `code/sd/hostmem.py`, `code/sd/mapsrc.py`, `code/sd/localise.py`, `code/sd/query.py` | Process supervisor, hard-deadline serve loop, bounded GeoTIFF/pyramid LRUs, `madvise`/`posix_fadvise` unified-RAM policy, and query north-up preprocessing | Team method | Team code |

## 3. Third-party code (vendored in `code/`) and training-time models

| Code / model | Source | Licence | Notes |
|---|---|---|---|
| DISK network code (`code/sd/disklg/disk.py`, `detector.py`, `nms.py`, `structs.py`, `_unets/`) | Kornia 0.9.2 `kornia.feature.disk` | Apache-2.0 (`code/sd/disklg/LICENSE.kornia`) | Vendored unchanged except offline weight loading, so the Orin image needs no newer Kornia |
| LightGlue (`code/sd/disklg/lightglue.py`) | `github.com/cvg/LightGlue` | Apache-2.0 (`code/sd/disklg/LICENSE.lightglue`) | Vendored unchanged except offline weight loading. Used by the DISK+LightGlue matcher |
| MINIMA (`code/MINIMA/`, excluded from frozen package by `freeze.sh`) | `github.com/LSXI7/MINIMA` | Apache-2.0 (`code/MINIMA/LICENSE`) | Optional legacy wrapper (`MATCHER2 = "sp_lg"`, not shipped). `third_party/LightGlue/lightglue/superpoint.py` retains Magic Leap's non-commercial research licence; RoMa is MIT; LoFTR/XoFTR are Apache-2.0 |
| XoFTR inference sources (`code/XoFTR/`, excluded from frozen package by `freeze.sh`) | `github.com/OnderT/XoFTR` | Apache-2.0 (`code/XoFTR/LICENSE`) | Optional legacy matcher, not in git and not shipped |
| DINOv2-B/14 (`facebook/dinov2-base`, Hugging Face) | Meta | Apache-2.0 | **Training only**: frozen perceptual loss in CAEVL stage 1. Not shipped, not run at evaluation |

## 4. Not shipped: options and ablations present in the code

None of these is loaded by the shipped configuration (`freeze.sh` packages only `caevl.pt`, `epipolar-save.pth`, `lg_disk_epipolar_v1_p100.pt`, and `models/dem/`).

| Model | Where / switch | Source | Licence | Notes |
|---|---|---|---|---|
| LightGlue for DISK, earlier checkpoint p67 (`disklg/lg_disk_epipolar_v1_p67.pt`, sha256 `1a7a1191…f4b9`) | Legacy `FINE_SCHEDULE = "legacy_final"` | Team's own weights (starting from cvg/LightGlue, Apache-2.0) | Team's own weights / Apache-2.0 | Superseded by `p100` in default `FINE_SCHEDULE = "t11"`. Not shipped |
| XoFTR 640 px (`xoftr/weights_xoftr_640.ckpt`, sha256 `6e7f24e5…3a67`) | Legacy `FINE_SCHEDULE = "legacy_final"` / mid-term `MATCHER = "xoftr"` | OnderT/XoFTR | Apache-2.0 | Not loaded or shipped by default `FINE_SCHEDULE = "t11"` (DISK + LightGlue only) |
| MINIMA LightGlue for SuperPoint (`minima/minima_lightglue.pth`) + SuperPoint v1 (`minima/superpoint_v1.pth`) | Legacy `MATCHER2 = "sp_lg"` | MINIMA (Ren et al., CVPR 2025); SuperPoint (DeTone et al., CVPRW 2018) | MINIMA: Apache-2.0; SuperPoint: Magic Leap non-commercial research licence | Not loaded and not shipped (`models/minima/` excluded) |
| DINOv3 ViT-L/16, LVD-1689M (`model.safetensors`) & LoRA ablation | Legacy `RETRIEVAL_ENCODER = "dinov3"` | `facebook/dinov3-vitl16-pretrain-lvd1689m` | DINOv3 License (Meta) | Mid-term retrieval encoder. Not shipped |
| MixVPR head + ResNet-50 (`mixvpr_all_scenes_vicregl.pt`) | `code/sd/mixvpr.py` | OpenVPRLab head (Ali-bey et al., WACV 2023); `torchvision` ResNet-50 (`IMAGENET1K_V1`) | Head: MIT; `torchvision`: BSD-3-Clause (ImageNet-1K research terms) | Ablation only; CAEVL outperformed on held-out retrieval, so not shipped |
| MINIMA RoMa / XoFTR / LoFTR checkpoints & DINOv2/DINOv3 comparison encoders | Experimental matcher/encoder ablations | MINIMA / OnderT / Meta | Apache-2.0 / MIT / DINOv3 License | Ablation only; not shipped |

## 5. Datasets

| Dataset | Use | Licence |
|---|---|---|
| Organiser-supplied Cartosat-3 PAN reference map (dev region) | CAEVL training tiles; tile index; simulated DISK+LightGlue pairs. Development and evaluation | Competition use only. Not redistributed, not in the submission |
| Organiser-supplied UAV LWIR dev frames + metadata (500) | 100 tune / 400 test split (seed 0). Every setting was chosen on tune frames: these tune frames, except the `b13_*` (`T13`) settings, which were chosen on the Dahisar tune split (next row). `caevl_query_mean.json` uses the 100 tune frames only. No UAV frame was used to train any shipped model | Competition use only. Not redistributed |
| Organiser-supplied Dahisar development region: reference map (scenes `268234921`, `268234931`) + UAV frames and metadata (500) | Second development region. Split 100 tune / 400 test. The `T13` low-altitude block (B13: `b13_*` in `settings.T_PIPELINE_BLOCKS["t13"]`) was tuned on the 100-frame tune split (`tune100_v3`) only. No Dahisar frame or map tile is shipped, no shipped constant file is computed from Dahisar data, and no Dahisar data was used to train any shipped model (`caevl.pt`, `lg_disk_epipolar_v1_p100.pt`) | Competition use only. Not redistributed |
| Synthetic thermal frames (`synthetic_thermal/`) | Generated by the team from the supplied Cartosat-3 reference, excluding positions within 2 km of any dev frame. **Evaluation check only**: never used to train or tune | Derived from organiser data (permitted views generated from supplied satellite reference) |
| Copernicus DEM GLO-30 (30 m) | Ground heights for 3D Sat-on-DEM projection and PnP refinement (section 1). Not imagery | Copernicus DEM Licence (section 1) |
| Caltech Aerial RGB-Thermal Dataset in the Wild (ECCV 2024; `data.caltech.edu/records/cks6g-ps927`) | Mid-term DINOv3 LoRA ablation only. **Not used by the shipped solution** | CC BY-NC 4.0 |

No public imagery dataset was used to train any shipped model. CAEVL and LightGlue (`p100`) were trained by the team on renders of the supplied satellite reference map only; DISK (`epipolar`) is the authors' public Apache-2.0 release used frozen.

## 6. Software

Added on top of the organisers' base image (`Dockerfile`, `requirements.txt`; exact pins):

| Package | Version | Licence |
|---|---|---|
| torch (Jetson wheel `cu126`; x86 wheel `cu128`) | 2.8.0 | BSD-3-Clause |
| torchvision | 0.23.0 | BSD-3-Clause |
| numpy | 1.26.4 | BSD-3-Clause |
| opencv-contrib-python-headless | 4.10.0.84 | Apache-2.0 |
| cuSPARSELt (NVIDIA redist, arm64) | 0.7.1.0 | NVIDIA Software License |
| transformers | 4.57.1 | Apache-2.0 |
| safetensors | 0.8.0 | Apache-2.0 |
| rasterio (bundles GDAL) | 1.4.4 | BSD-3-Clause (GDAL: MIT) |
| pyproj (bundles PROJ) | 3.7.1 | MIT |
| einops | 0.8.1 | MIT |
| kornia | 0.4.1 | Apache-2.0 |
| yacs | 0.1.8 | Apache-2.0 |
| loguru | 0.7.3 | MIT |
| scipy (used by `FINE_SCHEDULE = "t11"` and `"t8"`–`"t12"` for `scipy.optimize.least_squares` Huber MAP-PnP) | 1.13.1 | BSD-3-Clause |

Base image stack (organiser team kit, `base/versions.env`): L4T R36.4 (`nvcr.io/nvidia/l4t-cuda:12.6.11-runtime`),
CUDA 12.6, cuDNN 9.3.0, TensorRT 10.3.0, Python 3.10 (NVIDIA licences supplied by the organisers).

## 7. Compliance notes

- **No network.** Evaluation runs with `--network none`. `code/run`, `code/preprocess`, and `Dockerfile` all enforce `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
- **No downloads at run time.** Every shipped weight lives in `models/` and is verified against `MANIFEST.sha256`. Prebuilt CUDA extensions live in `code/sd/kernels/lib/` with SHA-256 provenance in `BUILD.json` and require no runtime compilation.
- **No other imagery of the evaluation region.** Only the organiser-supplied imagery and declared elevation models above are used.
- **Region-specific artefacts come only from `code/preprocess`.** Pyramids, lossless map copies, DEM index entries, and pre-centred tile descriptors are generated automatically by `code/preprocess` with zero manual steps.
- **Shipped constants come from the organiser-supplied development regions only.** `caevl.pt`, `lg_disk_epipolar_v1_p100.pt`, and `caevl_query_mean.json` depend only on the supplied dev map / dev tuning frames. The `b13_*` settings of `T13` (`code/sd/settings.py`) were tuned on the organiser-supplied Dahisar development region's tune split (`tune100_v3`, section 5).
- **Elevation data.** Permitted under end-term guidelines section 5 when declared. `code/preprocess` discovers any DEM tiles placed in `<raw_reference_dir>` or `models/dem/`, copies them to `<artefacts_dir>/dem/`, and indexes them in `index.json["dem"]`. At inference, `MultiDemSampler` loads all indexed tiles (WGS84 or projected CRSs) with automatic flat-ground fallback if a query lies outside DEM bounds.
- **Licences.** All shipped software, code, and model weights are team-authored, Apache-2.0, MIT, BSD-3-Clause, Copernicus DEM Licence, or NVIDIA base-image components. Non-commercial research items (SuperPoint, Caltech dataset, ImageNet-1K MixVPR) are unused and excluded from the frozen package.
