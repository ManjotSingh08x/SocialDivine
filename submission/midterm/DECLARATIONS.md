# Declarations — team 4389

All public datasets, pretrained models and third-party code used by the mid-term solution.

## Pretrained models (shipped in `models/`, used at inference)

| Model | Source | Version | Licence | Use |
|---|---|---|---|---|
| DINOv3 ViT-L/16, LVD-1689M pretraining | `facebook/dinov3-vitl16-pretrain-lvd1689m` (Hugging Face) | commit `ea8dc2863c51be0a264bab82070e3e8836b02d51`, `model.safetensors` sha256 `dcb2e451…18179` | DINOv3 License (Meta), https://ai.meta.com/resources/models-and-libraries/dinov3-license | Coarse retrieval: CLS token of thermal query previews and satellite tiles. Frozen, not fine-tuned. |
| XoFTR, 640 px checkpoint | OnderT/XoFTR authors' release (https://github.com/OnderT/XoFTR) | `weights_xoftr_640.ckpt`, sha256 `6e7f24e5…a3a67` | Apache-2.0 | Fine matching: thermal north-up query vs satellite crop. Frozen, not fine-tuned. |

## Models used only in the design note's experiments (not in `models/`, not used by `code/run`)

| Model | Source | Licence | Use |
|---|---|---|---|
| Fine-tuned DINOv3 ViT-L/16 (the team's LoRA, rank 8, alpha 16, on q/v of all 24 blocks; run 20261107-172737, epoch 35, checkpoint sha256 `55eb46dc…47f8`) | The team's own fine-tuning of the DINOv3 model above, on the Caltech dataset below | Derived from DINOv3 (DINOv3 License) | Retrieval ablation, and the end-to-end Orin test (merged into the weights with `scripts/ft_e2e/merge_lora.py`): 1203 vs 1200 points on 440 held-out frames, a tie, so the shipped model stays the pretrained one. |
| XoFTR, 840 px checkpoint (`weights_xoftr_840.ckpt`, sha256 `9b56ca3b…4f3f`) | OnderT/XoFTR authors' release | Apache-2.0 | Matcher ablation (matcher at the true position). |
| Encoder comparison: `facebook/dinov2-with-registers-{small,base,large}`, `facebook/dinov3-{vits16,vits16plus,vitb16,vitl16}-pretrain-lvd1689m`, `facebook/dinov3-vitl16-pretrain-sat493m`, `facebook/dinov3-convnext-{tiny,small,base,large}-pretrain-lvd1689m` | Hugging Face | DINOv2: Apache-2.0; DINOv3: DINOv3 License (Meta) | Choice of the retrieval encoder. Frozen, not fine-tuned. |

## Third-party code (shipped in `code/`)

| Code | Source | Licence | Notes |
|---|---|---|---|
| XoFTR model sources (`code/XoFTR/src/config`, `src/xoftr`) | https://github.com/OnderT/XoFTR | Apache-2.0 (`code/XoFTR/LICENSE`) | Inference modules only, with the team's `compatibility.patch` (no global config mutation, no fabricated match when no fine score passes). |

## Software added to the base image

See `container/Dockerfile` and `container/requirements.txt`. All exact pins. `evidence/reproduce.sh` prints the
installed versions from the frozen image.

| Package | Version | Licence |
|---|---|---|
| torch (NVIDIA Jetson wheel, cu126) | 2.8.0 | BSD-3-Clause |
| torchvision (NVIDIA Jetson wheel) | 0.23.0 | BSD-3-Clause |
| numpy | 1.26.4 | BSD-3-Clause |
| opencv-contrib-python-headless | 4.10.0.84 | Apache-2.0 |
| cuSPARSELt (NVIDIA redist) | 0.7.1.0 | NVIDIA Software License |
| transformers | 4.57.1 | Apache-2.0 |
| safetensors | 0.8.0 | Apache-2.0 |
| rasterio (bundles GDAL) | 1.4.4 | BSD-3-Clause (GDAL: MIT) |
| pyproj (bundles PROJ) | 3.7.1 | MIT |
| einops | 0.8.1 | MIT |
| kornia | 0.4.1 | Apache-2.0 |
| yacs | 0.1.8 | Apache-2.0 |
| loguru | 0.7.3 | MIT |

## Datasets

| Dataset | Use | Licence |
|---|---|---|
| Organisers' development set (UAV LWIR frames + metadata) and satellite map | Development and evaluation. The thermal mean (`code/sd/thermal_mean.json`) is fitted on 60 tuning frames; the other 440 frames are the held-out set for the ablations (the reject threshold `MIN_INLIERS` = 30 was chosen on them, see the design note); the evidence run uses all 500, as required. Not included in the submission. | Competition use only |
| Caltech Aerial RGB-Thermal Dataset in the Wild, labelled pairs (ECCV 2024; https://data.caltech.edu/records/cks6g-ps927) | Fine-tuning the DINOv3 LoRA above (1465 aerial pairs from 12 flights after filtering: 1228 train / 237 validation). Not used by the shipped solution. | CC BY-NC 4.0 (as stated on the Caltech Data record) |

The shipped solution (`code/run`) uses only the frozen pretrained DINOv3 ViT-L/16 and XoFTR 640 above; no public
dataset was used to train the shipped weights. No synthetic data (e.g. EO-to-thermal translation) is used.
