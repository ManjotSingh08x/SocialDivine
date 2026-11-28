# Declarations — team 4389 (end-term)

Every public dataset, pretrained model and piece of third-party code used by the end-term solution, with its
licence. This file replaces `midterm/DECLARATIONS.md`. The mid-term used only DINOv3 and XoFTR. The pipeline now
runs CAEVL retrieval, DSMAC, a CFOG/RIFT rerank, then MINIMA SP+LightGlue with XoFTR as the fallback. Every switch
named below is in `code/sd/settings.py`. Where a licence or citation could not be checked from the files in this
repository, the entry says **to confirm**.

## 1. Shipped models (in `models/`, loaded by `code/run` and `code/preprocess`)

| Model | File | sha256 | Source | Licence | Training data | Use |
|---|---|---|---|---|---|---|
| CAEVL encoder (team's own weights; all scenes, stage 2 VICRegL, patience 15) | `caevl/caevl.pt` | `23181069705b02123b8e86248829a52ef43d3636742e934dab5d1fec5fa013ef` | Trained by the team with `fine_tuning/caevl/train.py`. The method is re-implemented from Amadei et al., "Beyond Paired Data: Self-Supervised UAV Geo-Localization from Reference Imagery Alone", WACV 2026, arXiv 2512.02737 | Team's own weights. Paper CC BY 4.0. The authors' repository has no licence, so no code was copied from it | Random 512 px renders of the organiser-supplied Cartosat-3 PAN map (`make_tiles.py`). No UAV frame and no public dataset. Stage 1 uses a frozen DINOv2-B/14 as a perceptual loss (see section 3) | Coarse retrieval (`RETRIEVAL_ENCODER = "caevl"`): one descriptor per Canny edge map of each map tile and each query |
| MINIMA LightGlue (zero-shot, not fine-tuned) | `minima/minima_lightglue.pth` | `bd981be2f5e8cdab120bb0380d132bf7d2ec20cd61499f92f283660bf2f5b126` | MINIMA release asset, `github.com/LSXI7/storage/releases/download/MINIMA/minima_lightglue.pth`. Ren et al., "MINIMA: Modality Invariant Image Matching", CVPR 2025 | Apache-2.0 per the MINIMA repository's `LICENSE` (no separate weights licence was found: **to confirm**) | MINIMA's data engine (synthetic multimodal pairs): **to confirm** | First fine matcher (`MATCHER2 = "sp_lg"`, accepts at `MIN_INLIERS2` = 30) |
| SuperPoint v1 | `minima/superpoint_v1.pth` | `52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e` | cvg/LightGlue release `v0.1_arxiv/superpoint_v1.pth`. Original weights by Magic Leap (DeTone et al., CVPRW 2018) | **Magic Leap, non-commercial research use only.** The rules allow pretrained models "whose licence permits non-commercial research use, declared in the final report". This entry is that declaration | Per the SuperPoint paper: **to confirm** | Keypoints and descriptors for LightGlue, frozen |
| XoFTR, 640 px checkpoint | `xoftr/weights_xoftr_640.ckpt` | `6e7f24e553f76746ef49061bf44c7d11252e56057470d1421bcd4e6506af3a67` | XoFTR authors' release, `github.com/OnderT/XoFTR` | Apache-2.0 | Per the XoFTR paper: **to confirm** | Fallback matcher (`MATCHER = "xoftr"`, fp16): runs on a candidate only if SP+LightGlue did not accept it. Frozen |

Shipped constants derived from organiser data (not models, listed for completeness):

| File | What | Data |
|---|---|---|
| `code/sd/caevl_query_mean.json` | Mean CAEVL query descriptor, subtracted before the cosine (`CENTRE_DESCRIPTORS`) | The 100 tuning frames (`tune100.txt`) of the organiser-supplied dev set, computed with `tools/query_mean.py` |
| `code/sd/thermal_mean.json` | The same constant for DINOv3. Used only when `RETRIEVAL_ENCODER = "dinov3"` (not shipped) | 60 tuning frames of the dev set (mid-term) |

## 2. Shipped code: team implementations of published methods (no learned weights)

| Code | Method | Citation | Licence |
|---|---|---|---|
| `code/sd/caevl.py` (+ `fine_tuning/caevl/`) | CAEVL edge encoder (inference and training) | Amadei et al., WACV 2026, arXiv 2512.02737 (CC BY 4.0) | Team code, written from the paper |
| `code/sd/dsmac.py` | DSMAC gradient-orientation correlation over the search disc | Port of the teammate's `coarse-retrieval-explore/cre/dsmac.py`. Citation of the original DSMAC method: **to confirm** | Team code |
| `code/sd/handcrafted.py`, `code/sd/rerank.py` | CFOG rerank (masked FFT NCC, Padfield 2012) | Ye et al., IEEE TGRS 57(11), 2019 | Team code, written from the paper |
| same | RIFT rerank (phase-congruency keypoints, MIM descriptors) | Li, Hu, Ai, IEEE TIP 29, 2020 | Team code, written from the paper |

## 3. Third-party code (vendored in `code/`) and training-time models

| Code / model | Source | Licence | Notes |
|---|---|---|---|
| MINIMA (`code/MINIMA/`: `load_model.py`, `src/`) | `github.com/LSXI7/MINIMA` | Apache-2.0 (`code/MINIMA/LICENSE`) | Loader and matcher wrappers. Checkpoints are passed from `models/minima/` by `sd/models.py` |
| LightGlue (`code/MINIMA/third_party/LightGlue/`) | cvg/LightGlue, as vendored by MINIMA | Apache-2.0 (`LICENSE` in that folder) | `lightglue/superpoint.py` keeps its upstream Magic Leap copyright banner. The SuperPoint model definition and weights are under Magic Leap's non-commercial terms (see section 1). Exact terms for the code: **to confirm** |
| LoFTR_minima, XoFTR (in `code/MINIMA/third_party/`) | As vendored by MINIMA | Apache-2.0 (their `LICENSE` files) | Present in the vendored tree. Not used by the shipped configuration |
| RoMa_minima (`code/MINIMA/third_party/RoMa_minima/`) | As vendored by MINIMA (RoMa, J. Edstedt) | MIT (`LICENSE`, © 2023 Johan Edstedt) | Not used by the shipped configuration |
| XoFTR inference sources (`code/XoFTR/src/config`, `src/xoftr`) | `github.com/OnderT/XoFTR` | Apache-2.0 (`code/XoFTR/LICENSE`) | Copied by `setup_assets.sh` (not in git), with the team's `compatibility.patch` |
| DINOv2-B/14 (`facebook/dinov2-base`, Hugging Face) | Meta | Apache-2.0 | **Training only**: frozen perceptual loss in CAEVL stage 1 (`fine_tuning/caevl/train.py`). Not shipped, not run at evaluation |

## 4. Not shipped: options and ablations present in the code

None of these is loaded by the shipped configuration.

| Model | Where / switch | Source | Licence | Notes |
|---|---|---|---|---|
| DINOv3 ViT-L/16, LVD-1689M (`model.safetensors` sha256 `dcb2e451…18179`, commit `ea8dc286…`) | `RETRIEVAL_ENCODER = "dinov3"` / `"dinov3_canny"`, `models/dinov3/` | `facebook/dinov3-vitl16-pretrain-lvd1689m` | DINOv3 License (Meta), ai.meta.com/resources/models-and-libraries/dinov3-license | The mid-term's retrieval encoder. Frozen |
| Fine-tuned DINOv3 LoRA (rank 8, alpha 16; checkpoint sha256 `55eb46dc…47f8`) | Optional `models/dinov3/finetune.json` (absent) | Team fine-tuning on the Caltech dataset (section 5) | Derived from DINOv3 (DINOv3 License). Data CC BY-NC 4.0 | Mid-term ablation: 1203 vs 1200 points on 440 held-out frames, a tie, so it was not shipped |
| MixVPR head + ResNet-50 (team checkpoint `mixvpr_all_scenes_vicregl.pt`) | `code/sd/mixvpr.py` | Head vendored verbatim from OpenVPRLab (Ali-bey et al., WACV 2023). Backbone: torchvision `resnet50(weights="IMAGENET1K_V1")` | Head: MIT (© 2024 Amar Ali-bey, per the file header). torchvision code BSD-3-Clause; ImageNet weight terms: **to confirm** | Trained by the team with the CAEVL recipe on map tiles. Test400 R@1 0.772 vs CAEVL 0.780, so CAEVL stays |
| DINOv3 ViT-L/16 + edge LoRA | `code/sd/dinoedge.py` | Team LoRA on the DINOv3 base above, CAEVL stage 2 on map tiles | DINOv3 License | Experimental |
| MINIMA RoMa (`minima_roma.pth`) + DINOv2 ViT-L/14 (`dinov2_vitl14_pretrain.pth`) | `MATCHER = "roma"` | MINIMA release. DINOv2 by Meta | MINIMA: Apache-2.0. RoMa code: MIT. DINOv2: Apache-2.0 | Matcher option. Its DINOv2 loading was not checked for offline use (not shipped) |
| MINIMA XoFTR / LoFTR checkpoints | `MATCHER = "minima_xoftr"` / `"loftr"` | MINIMA release | Apache-2.0 | Matcher options |
| XoFTR 840 px (`weights_xoftr_840.ckpt`, sha256 `9b56ca3b…4f3f`) | — | OnderT/XoFTR | Apache-2.0 | Mid-term matcher ablation |
| Encoder comparison (mid-term): `facebook/dinov2-with-registers-{small,base,large}`, DINOv3 `{vits16,vits16plus,vitb16,vitl16}` LVD and `vitl16` SAT-493M, DINOv3 ConvNeXt `{tiny,small,base,large}` | — | Hugging Face | DINOv2: Apache-2.0. DINOv3: DINOv3 License | Used to choose the mid-term encoder |

## 5. Datasets

| Dataset | Use | Licence |
|---|---|---|
| Organiser-supplied Cartosat-3 PAN reference map (dev region) | CAEVL training tiles; tile index. Development and evaluation | Competition use only. Not redistributed, not in the submission |
| Organiser-supplied UAV LWIR dev frames + metadata (500) | 100 tune / 400 test split (`make_devset.py` seed 0). Every setting was chosen on the tune frames. `caevl_query_mean.json` uses the 100 tune frames only. No UAV frame was used to train any model | Competition use only. Not redistributed |
| Synthetic thermal frames (`synthetic_thermal/`) | Generated by the team from the supplied Cartosat-3 reference, with appearance fitted to the supplied dev frames. Positions within 2 km of a dev frame are excluded. **Test data only**: never used to train or tune (800 frames, end-to-end check) | Derived from organiser data. The rules allow "views generated from the supplied satellite reference" |
| Caltech Aerial RGB-Thermal Dataset in the Wild, labelled pairs (ECCV 2024; data.caltech.edu/records/cks6g-ps927) | Fine-tuning the mid-term DINOv3 LoRA (1465 aerial pairs, 12 flights). **Not used by the shipped solution** | CC BY-NC 4.0 (as stated on the Caltech Data record) |

No public dataset was used to train a shipped model. CAEVL was trained by the team on supplied map tiles only. The
other shipped weights (MINIMA LightGlue, SuperPoint, XoFTR) are the authors' public releases, used frozen.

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
- **Licences.** SuperPoint and the Caltech data are non-commercial research licences. Both are declared here, as
  the rules require. Everything else is permissive (Apache-2.0, MIT, BSD), the DINOv3 License (not shipped), or
  supplied by NVIDIA in the base image.
