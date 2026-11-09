# Declarations — team 0000

All public datasets, pretrained models and third-party code used by the mid-term solution.

## Pretrained models (shipped in `models/`, used at inference)

| Model | Source | Version | Licence | Use |
|---|---|---|---|---|
| DINOv3 ViT-L/16, LVD-1689M pretraining | `facebook/dinov3-vitl16-pretrain-lvd1689m` (Hugging Face) | commit `ea8dc2863c51be0a264bab82070e3e8836b02d51`, `model.safetensors` sha256 `dcb2e451…18179` | DINOv3 License (Meta), https://ai.meta.com/resources/models-and-libraries/dinov3-license | Coarse retrieval: CLS token of thermal query previews and satellite tiles. Frozen, not fine-tuned. |
| XoFTR, 640 px checkpoint | OnderT/XoFTR authors' release (https://github.com/OnderT/XoFTR) | `weights_xoftr_640.ckpt`, sha256 `6e7f24e5…a3a67` | Apache-2.0 | Fine matching: thermal north-up query vs satellite crop. Frozen, not fine-tuned. |

## Models shipped in `models/` for the report's ablations only (not loaded at inference)

| Model | Source | Licence | Use |
|---|---|---|---|
| Fine-tuned DINOv3 adapter (LoRA rank 8 on q/v of all 24 blocks + projection head), `models/finetuned/dinov3_l16_lora_20261107-172737.safetensors` | The team's own fine-tuning (`fine_tuning/`), run 20261107-172737, best epoch 35; sha256 `36da7ede…6132` (source checkpoint `55eb46dc…47f8`) | Derived from DINOv3 (DINOv3 License) | Retrieval ablation (report Section 4.1): applied on top of the shipped DINOv3 ViT-L/16. Not used by `code/run`. |
| XoFTR, 840 px checkpoint, `models/xoftr/weights_xoftr_840.ckpt` | OnderT/XoFTR authors' release; sha256 `9b56ca3b…4f3f` | Apache-2.0 | Matching ablation (Table 7). Not used by `code/run`. |
| Encoder comparison, `models/encoders/<key>/` (12 models; revisions and sha256 in `models/encoders/MANIFEST.json`) | Hugging Face: `facebook/dinov2-with-registers-{small,base,large}`, `facebook/dinov3-{vits16,vits16plus,vitb16,vitl16}-pretrain-lvd1689m`, `facebook/dinov3-vitl16-pretrain-sat493m`, `facebook/dinov3-convnext-{tiny,small,base,large}-pretrain-lvd1689m` | DINOv2: Apache-2.0; DINOv3: DINOv3 License (Meta) | Encoder comparison (Tables 1-3). Frozen, not fine-tuned. Not used by `code/run`. |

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
| Organisers' development set (UAV LWIR frames + metadata) and satellite map | Development and evaluation only. No training. Not included in the submission. | Competition use only |
| Caltech aerial RGB-thermal dataset, labelled pairs (ECCV 2024; https://data.caltech.edu/records/cks6g-ps927) | Fine-tuning the DINOv3 adapter shipped in `models/finetuned/` (1465 aerial pairs from 12 flights after filtering; see `fine_tuning/finetune.md`). Not used by the inference pipeline. | As stated on the Caltech Data record (to confirm before freezing) |

The inference pipeline (`code/run`) uses only the frozen pretrained DINOv3 ViT-L/16 and XoFTR 640 above. The
fine-tuned adapter, trained on the public Caltech aerial RGB-thermal pairs, is shipped for the report's retrieval
ablation only. No synthetic data (e.g. EO-to-thermal translation) is used by the mid-term solution.

<!-- TODO(team): confirm the Caltech dataset licence from its data record. If the design note reports experiments
     with other data or models (e.g. NAIP, SSL4EO-S12, MINIMA / StyleBooth EO->IR), list them here too. -->
