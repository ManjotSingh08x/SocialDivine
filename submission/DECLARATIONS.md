# Declarations: team 4389 (end-term)

Every public dataset, pretrained model and piece of third-party code used by the end-term solution, with its
licence. This file replaces `midterm/DECLARATIONS.md` and the final-round draft on branch `final-improve`. The
mid-term used only DINOv3 and XoFTR.

The end-term solution is this team folder under kit `interface/SPEC.md` v3 (`code/run serve`, `code/preprocess`) with the default hardened
`T11` pipeline (updated 2026-12-04):
- **Coarse retrieval:** CAEVL (`RETRIEVAL_ENCODER = "caevl"`), then DSMAC, then a CFOG/RIFT rerank (GPU, exact), returning up to `TOP_K = 24` (up to `28` for tail search) candidates.
- **Fine stage `FINE_SCHEDULE = "t11"` (zero dev-drone calibration; fast fallback `T_FAST_TIER = "t11_fast"`):**
  - DISK (`epipolar`) + team-retrained LightGlue (`lg_disk_epipolar_v1_p100.pt`, all 9 layers): Stage 1 (`K=24`), zero-cost `B_INSIDE` check (`ratio >= 1.5`), Stage 2a (`0.65×` flat-field/CLAHE + raw), Stage 2b (tail ranks `#25–28`), and camera-invariant footprint-gated (`W_fp >= 1250 m`) Stage 2c/2d 4-corner shifted quad fallbacks (single-pass big-patch DISK + batched `B=4` LightGlue);
  - Every accepted match is verified and refined via satellite-on-DEM perspective projection and 2-step spatially stratified Huber MAP-PnP (`scipy.optimize.least_squares`) with `1.5×` verification and `2.0×` polish, reading arbitrary released-region DEM tiles from `<preprocessed_reference_dir>/dem/` (`index.json["dem"]`) with automatic flat-ground fallback if absent or out of bounds.
  - XoFTR is **not** loaded or run by default (`FINE_SCHEDULE = "t11"` uses DISK + LightGlue only).
- **Optional legacy fine stages:** `"t8"`, `"t9"`, `"t10"`, `"akul_final"` (kept in code for comparison only).

Every switch named below is in `code/sd/settings.py`. Where a licence or citation could not be checked from the
files in this repository, the entry says **to confirm**.

## 1. Shipped models (in `models/`, loaded by `code/run` and `code/preprocess`)

| Model | File | sha256 | Source | Licence | Training data | Use |
|---|---|---|---|---|---|---|
| CAEVL encoder (team's own weights; all scenes, stage 2 VICRegL, patience 15) | `caevl/caevl.pt` | `23181069705b02123b8e86248829a52ef43d3636742e934dab5d1fec5fa013ef` | Trained by the team with `fine_tuning/caevl/train.py`. The method is re-implemented from Amadei et al., "Beyond Paired Data: Self-Supervised UAV Geo-Localization from Reference Imagery Alone", WACV 2026, arXiv 2512.02737 | Team's own weights. Paper CC BY 4.0. The authors' repository has no licence, so no code was copied from it | Random 512 px renders of the organiser-supplied Cartosat-3 PAN map (`make_tiles.py`). No UAV frame and no public dataset. Stage 1 uses a frozen DINOv2-B/14 as a perceptual loss (see section 3) | Coarse retrieval (`RETRIEVAL_ENCODER = "caevl"`): one descriptor per Canny edge map of each map tile and each query |
| DISK, "epipolar" weights (official, frozen) | `disklg/epipolar-save.pth` | `6e0cf5df4abab1fddbf0b62325647c9a6f387453b28c4b986542b7dabda972ee` | DISK authors' release, `github.com/cvlab-epfl/disk` (the weights kornia's `DISK.from_pretrained("epipolar")` loads). Tyszkiewicz, Fua, Trulls, "DISK: Learning local features with policy gradient", NeurIPS 2020 | **to confirm** (the DISK repository's licence and the weights' terms) | Per the DISK paper (MegaDepth): **to confirm** | Keypoints and descriptors for the DISK+LightGlue matcher (`MATCHER2 = "disk_lg"`, default). Not fine-tuned |
| LightGlue for DISK, retrained by the team (`lg_disk_epipolar_v1`, checkpoint p100) | `disklg/lg_disk_epipolar_v1_p100.pt` | `0cb435eac63a57427c7f31832bc067fe5573b8ace5058872bbad645a825f5d8d` | Trained by the team (Akul) with `coarse-retrieval-explore/fine_retrieval_exp/` (`fre/lgtrain.py`, MINIMA's recipe: LightGlue retrained on a frozen extractor), starting from cvg's official LightGlue-for-DISK weights (Lindenberger et al., ICCV 2023) | Team's own weights. The starting weights are cvg/LightGlue's release (Apache-2.0) | **Simulated** thermal frames rendered from the organiser-supplied Cartosat-3 map through the camera model, with intrinsics from the dev tune metadata, plus a synthetic thermal appearance (`fre/camsim.py`, `fre/thermal.py`). **No drone frame was used for training.** Every training render stays at least 1 km outside the footprint of all 500 dev frames; checkpoints were chosen on held-out map cells | **Default fine matcher** (`FINE_SCHEDULE = "t11"`, plus `"t11_fast"`, `"t8"`, `"t9"`, `"t10"`, `T_TIER_CKPT`). Frozen at inference |
| Copernicus DEM GLO-30, tile N27 E071 | `dem/Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif` | `749396b83f4315cadad1a9bd0e383883e9fb626ab1038a1475ee56f0ec78e388` | Copernicus DEM GLO-30 (30 m, EGM2008 heights), AWS Open Data registry `copernicus-dem-30m` | Copernicus DEM licence: free use with attribution "© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved" (exact terms: **to confirm**) | Not a learned model: an elevation raster | Fallback elevation raster when `index.json["dem"]` contains no DEM tiles from `<raw_reference_dir>`; `T11` loads arbitrary multi-tile DEMs from `index.json["dem"]` (`T_DEM_BBOX = None`) and falls back to flat 0 m ground if a query lies outside loaded DEM bounds. See section 7 |

Shipped constants derived from organiser data (not models, listed for completeness):

| File | What | Data |
|---|---|---|
| `code/sd/caevl_query_mean.json` | Mean CAEVL query descriptor, subtracted before the cosine (`CENTRE_DESCRIPTORS`) | The 100 tuning frames (`tune100.txt`) of the organiser-supplied dev set, computed with `tools/query_mean.py` |
| `code/sd/thermal_mean.json` | The same constant for DINOv3. Used only when `RETRIEVAL_ENCODER = "dinov3"` (not shipped) | 60 tuning frames of the dev set (mid-term) |
| `settings.T_TIERS["t10"]` boresight (+0.525° pitch, −0.212° roll) and focal scale 0.9758 | Camera-mount calibration used only by the optional `FINE_SCHEDULE = "t10"` | Self-supervised from the dev tune frames without ground truth (Manjot, `fine_ret_cascade_integration/frozen/t8_t9_t10_test320_manifest.json`). Specific to the dev-set drone; the shipped default `t11` (and `t11_fast`, `t8`, `t9`) use zero calibration (`boresight=0`, `focal_scale=1.0`, `takeoff_dem_m=None`) |

## 2. Shipped code: team implementations of published methods (no learned weights)

| Code | Method | Citation | Licence |
|---|---|---|---|
| `code/sd/caevl.py` (+ `fine_tuning/caevl/`) | CAEVL edge encoder (inference and training) | Amadei et al., WACV 2026, arXiv 2512.02737 (CC BY 4.0) | Team code, written from the paper |
| `code/sd/dsmac.py` | DSMAC gradient-orientation correlation over the search disc | Port of the teammate's `coarse-retrieval-explore/cre/dsmac.py`. Citation of the original DSMAC method: **to confirm** | Team code |
| `code/sd/handcrafted.py`, `code/sd/rerank.py` | CFOG rerank (masked FFT NCC, Padfield 2012) | Ye et al., IEEE TGRS 57(11), 2019 | Team code, written from the paper |
| same | RIFT rerank (phase-congruency keypoints, MIM descriptors) | Li, Hu, Ai, IEEE TIP 29, 2020 | Team code, written from the paper |
| `code/sd/localise.py` (`fine_akul`, `match_geom`, `tier2_pick`) | Akul's fine cascade (`coarse-retrieval-explore/fine_retrieval_exp/FINAL_JETSON_PIPELINE.md`) | Team method | Team code (tests check equality with the research code) |
| `code/sd/pnp.py`, `code/sd/pnp_pose.py` | Nadir refit + 6-DoF PnP refinement with OpenCV `solvePnPRansac` / `solvePnPRefineLM` (Manjot, `fine_ret_cascade_integration`) | Team method; PnP itself: OpenCV | Team code |
| `code/sd/ttiers.py`, `code/sd/render_compare_pnp.py`, `code/sd/thermal_preproc.py`, `code/sd/dem.py` | Default `T11` (and `T11_FAST`, `T8`, `T9`, `T10`) fine stage: multi-tile DEM loading, satellite-on-DEM projection, 3D veto, flat-field/CLAHE + 4-corner quad fallbacks, MAP-PnP with `scipy.optimize.least_squares` | Team method | Team code |

## 3. Third-party code (vendored in `code/`) and training-time models

| Code / model | Source | Licence | Notes |
|---|---|---|---|
| DISK network code (`code/sd/disklg/disk.py`, `detector.py`, `nms.py`, `structs.py`, `_unets/`) | kornia 0.9.2 `kornia.feature.disk` | Apache-2.0 (`code/sd/disklg/LICENSE.kornia`) | Vendored unchanged except offline weight loading, so the Orin image needs no newer kornia |
| LightGlue (`code/sd/disklg/lightglue.py`) | `github.com/cvg/LightGlue` | Apache-2.0 (`code/sd/disklg/LICENSE.lightglue`) | Vendored unchanged except offline weight loading. Used by the DISK+LightGlue matcher |
| MINIMA (`code/MINIMA/`: `load_model.py`, `src/`) | `github.com/LSXI7/MINIMA` | Apache-2.0 (`code/MINIMA/LICENSE`) | Loader and matcher wrappers for the optional `MATCHER2 = "sp_lg"` (section 4). Checkpoints are passed from `models/minima/` by `sd/models.py` |
| LightGlue (`code/MINIMA/third_party/LightGlue/`) | cvg/LightGlue, as vendored by MINIMA | Apache-2.0 (`LICENSE` in that folder) | `lightglue/superpoint.py` keeps its upstream Magic Leap copyright banner. The SuperPoint model definition and weights are under Magic Leap's non-commercial terms (see section 1). Exact terms for the code: **to confirm** |
| LoFTR_minima, XoFTR (in `code/MINIMA/third_party/`) | As vendored by MINIMA | Apache-2.0 (their `LICENSE` files) | Present in the vendored tree. Not used by the shipped configuration |
| RoMa_minima (`code/MINIMA/third_party/RoMa_minima/`) | As vendored by MINIMA (RoMa, J. Edstedt) | MIT (`LICENSE`, © 2023 Johan Edstedt) | Not used by the shipped configuration |
| XoFTR inference sources (`code/XoFTR/src/config`, `src/xoftr`) | `github.com/OnderT/XoFTR` | Apache-2.0 (`code/XoFTR/LICENSE`) | Copied by `setup_assets.sh` (not in git), with the team's `compatibility.patch` |
| DINOv2-B/14 (`facebook/dinov2-base`, Hugging Face) | Meta | Apache-2.0 | **Training only**: frozen perceptual loss in CAEVL stage 1 (`fine_tuning/caevl/train.py`). Not shipped, not run at evaluation |

## 4. Not shipped: options and ablations present in the code

None of these is loaded by the shipped configuration.

| Model | Where / switch | Source | Licence | Notes |
|---|---|---|---|---|
| LightGlue for DISK, earlier checkpoint p67 (`disklg/lg_disk_epipolar_v1_p67.pt`, sha256 `1a7a1191…f4b9`) | Legacy `FINE_SCHEDULE = "akul_final"` | Team's own weights (starting from cvg/LightGlue, Apache-2.0) | Team's own weights / Apache-2.0 | Superseded by `p100` in default `FINE_SCHEDULE = "t11"`. Not shipped |
| XoFTR 640 px (`xoftr/weights_xoftr_640.ckpt`, sha256 `6e7f24e5…3a67`) | Legacy `FINE_SCHEDULE = "akul_final"` / mid-term `MATCHER = "xoftr"` | OnderT/XoFTR | Apache-2.0 | Not loaded or shipped by default `FINE_SCHEDULE = "t11"` (DISK + LightGlue only) |
| MINIMA LightGlue for SuperPoint (`minima/minima_lightglue.pth`, sha256 `bd981be2…5b126`, zero-shot) + SuperPoint v1 (`minima/superpoint_v1.pth`, sha256 `52b67086…2c40e`) | `MATCHER2 = "sp_lg"` (the previous default first matcher) | MINIMA release (Ren et al., CVPR 2025); SuperPoint by Magic Leap (DeTone et al., CVPRW 2018) via the cvg/LightGlue release | MINIMA: Apache-2.0 (weights: **to confirm**). **SuperPoint: Magic Leap, non-commercial research use only**; if these files are shipped, this entry is the declaration the rules ask for. If `sp_lg` is not shipped, leave `models/minima/` out of the package | Not loaded by the default configuration |
| DINOv3 ViT-L/16, LVD-1689M (`model.safetensors` sha256 `dcb2e451…18179`, commit `ea8dc286…`) | `RETRIEVAL_ENCODER = "dinov3"` / `"dinov3_canny"`, `models/dinov3/` | `facebook/dinov3-vitl16-pretrain-lvd1689m` | DINOv3 License (Meta), ai.meta.com/resources/models-and-libraries/dinov3-license | The mid-term's retrieval encoder. Frozen |
| Fine-tuned DINOv3 LoRA (rank 8, alpha 16; checkpoint sha256 `55eb46dc…47f8`) | Optional `models/dinov3/finetune.json` (absent) | Team fine-tuning on the Caltech dataset (section 5) | Derived from DINOv3 (DINOv3 License). Data CC BY-NC 4.0 | Mid-term ablation: 1203 vs 1200 points on 440 held-out frames, a tie, so it was not shipped |
| MixVPR head + ResNet-50 (team checkpoint `mixvpr_all_scenes_vicregl.pt`) | `code/sd/mixvpr.py` | Head vendored verbatim from OpenVPRLab (Ali-bey et al., WACV 2023). Backbone: torchvision `resnet50(weights="IMAGENET1K_V1")` | Head: MIT (© 2024 Amar Ali-bey, per the file header). torchvision code BSD-3-Clause; ImageNet weight terms: **to confirm** | Trained by the team with the CAEVL recipe on map tiles. Test400 R@1 0.772 vs CAEVL 0.780, so CAEVL stays |
| DINOv3 ViT-L/16 + edge LoRA | `code/sd/dinoedge.py` | Team LoRA on the DINOv3 base above, CAEVL stage 2 on map tiles | DINOv3 License | Experimental |
| MINIMA RoMa (`minima_roma.pth`) + DINOv2 ViT-L/14 (`dinov2_vitl14_pretrain.pth`) | `MATCHER = "roma"` | MINIMA release. DINOv2 by Meta | MINIMA: Apache-2.0. RoMa code: MIT. DINOv2: Apache-2.0 | Matcher option. Its DINOv2 loading was not checked for offline use (not shipped) |
| MINIMA XoFTR / LoFTR checkpoints | `MATCHER = "minima_xoftr"` / `"loftr"` | MINIMA release | Apache-2.0 | Matcher options |
| XoFTR 840 px (`weights_xoftr_840.ckpt`, sha256 `9b56ca3b…4f3f`) | - | OnderT/XoFTR | Apache-2.0 | Mid-term matcher ablation |
| Encoder comparison (mid-term): `facebook/dinov2-with-registers-{small,base,large}`, DINOv3 `{vits16,vits16plus,vitb16,vitl16}` LVD and `vitl16` SAT-493M, DINOv3 ConvNeXt `{tiny,small,base,large}` | - | Hugging Face | DINOv2: Apache-2.0. DINOv3: DINOv3 License | Used to choose the mid-term encoder |

## 5. Datasets

| Dataset | Use | Licence |
|---|---|---|
| Organiser-supplied Cartosat-3 PAN reference map (dev region) | CAEVL training tiles; tile index. Development and evaluation | Competition use only. Not redistributed, not in the submission |
| Organiser-supplied UAV LWIR dev frames + metadata (500) | 100 tune / 400 test split (`make_devset.py` seed 0). Every setting was chosen on the tune frames. `caevl_query_mean.json` uses the 100 tune frames only. No UAV frame was used to train any model | Competition use only. Not redistributed |
| Synthetic thermal frames (`synthetic_thermal/`) | Generated by the team from the supplied Cartosat-3 reference, with appearance fitted to the supplied dev frames. Positions within 2 km of a dev frame are excluded. **Test data only**: never used to train or tune (800 frames, end-to-end check) | Derived from organiser data. The rules allow "views generated from the supplied satellite reference" |
| Copernicus DEM GLO-30, one 1°×1° tile (N27 E071) | Ground heights for the PnP refinement (section 1). Not imagery | Copernicus DEM licence (section 1) |
| Simulated thermal ↔ Cartosat-3 training pairs (`fine_retrieval_exp/fre/camsim.py`) | Retraining LightGlue for DISK. Rendered from the supplied map; camera intrinsics from dev tune metadata; no drone frame; 1 km exclusion around every dev frame's footprint | Derived from organiser data |
| Caltech Aerial RGB-Thermal Dataset in the Wild, labelled pairs (ECCV 2024; data.caltech.edu/records/cks6g-ps927) | Fine-tuning the mid-term DINOv3 LoRA (1465 aerial pairs, 12 flights). **Not used by the shipped solution** | CC BY-NC 4.0 (as stated on the Caltech Data record) |

No public dataset was used to train a shipped model. CAEVL and the DISK LightGlue (`p100`) were trained by the team on
renders of the supplied map only. The only other shipped neural weight (DISK `epipolar`) is the authors' public release, used
frozen.

## 6. Software

Added on top of the organisers' base image (`Dockerfile`, `requirements.txt`; all exact pins):

| Package | Version | Licence |
|---|---|---|
| torch (NVIDIA Jetson wheel, cu126; x86: download.pytorch.org cu126) | 2.8.0 | BSD-3-Clause |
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
| scipy (used by default `FINE_SCHEDULE = "t11"` and `"t8"`/`"t9"`/`"t10"` for `scipy.optimize.least_squares` Huber MAP-PnP) | 1.13.1 | BSD-3-Clause |

Base image stack (organiser team kit, `base/versions.env`): L4T R36.4 (`nvcr.io/nvidia/l4t-cuda:12.6.11-runtime`),
CUDA 12.6, cuDNN 9.3.0, TensorRT 10.3.0, Python 3.10. These are NVIDIA licences (CUDA EULA, NVIDIA SLA), supplied
by the organisers. TensorRT is used only by the optional `XOFTR_BACKEND = "trt"`, not by the shipped configuration.

## 7. Compliance notes

- **No network.** The rules run the evaluation with `--network none`. On top of that, `code/run` and
  `code/preprocess` set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, and so does the Dockerfile. DINOv3 loads
  with `local_files_only=True`. The vendored LightGlue was patched: with `SD_SUPERPOINT` set (by `sd/models.py`),
  SuperPoint loads from `models/minima/superpoint_v1.pth` and LightGlue takes MINIMA's checkpoint, with no URL
  fetch. (`SD_DINOV2_VITL14` is set too, but nothing in the vendored RoMa reads it. RoMa is not shipped.)
- **No downloads at run time.** No data or weights are fetched during preprocessing or inference. Every weight file
  is in `models/`, checked against `MANIFEST.sha256`.
- **No other imagery of the evaluation region.** The only imagery used is what ideaForge supplies and the declared
  datasets above. The Caltech data is from the USA and was used only for a model that is not shipped.
- **Region-specific artefacts come only from `code/preprocess`.** The tile pyramid, tile descriptors, level means
  and map copy are made by `code/preprocess` from the supplied reference. It is fully automatic, with no manual
  steps and no interactive input.
- **Shipped constants come from the dev region only.** `caevl.pt` and `caevl_query_mean.json` were computed on the
  supplied dev map and dev tuning frames. Neither depends on the evaluation region.
- **Elevation data.** The end-term guidelines (section 5, "Allowed") permit public datasets "such as elevation
  models" when declared and their terms permit the use; this file is that declaration. At preprocessing time,
  `code/preprocess` automatically discovers any DEM tiles placed in `<raw_reference_dir>` (or `--dem-dir`), copies
  them to `<artefacts_dir>/dem/`, and records them in `index.json["dem"]`. At inference, `T11` loads all tiles from
  `index.json["dem"]` via `MultiDemSampler` (supporting WGS84 and projected CRSs), falling back to the shipped dev
  Copernicus tile if `index.json["dem"]` is absent, and automatically falling back to flat 0 m ground whenever a
  query's search centre lies outside all loaded DEM tiles. No elevation data is downloaded at run time.
- **Licences.** SuperPoint and the Caltech data are non-commercial research licences. Both are declared here, as
  the rules require. Everything else is permissive (Apache-2.0, MIT, BSD), the DINOv3 License (not shipped), or
  supplied by NVIDIA in the base image.
