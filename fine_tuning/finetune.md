# Fine-tuning DINOv3 on paired RGB / thermal aerial imagery

How the Caltech paired RGB–thermal data was downloaded and filtered, and how DINOv3 ViT-L/16 was fine-tuned so that an RGB image and the thermal image of the same scene map to nearby embeddings. The code lives in this folder:

| Stage | Code |
| --- | --- |
| Quality audit of the raw pairs | `third_party/filter_dataset.py` |
| Aerial-view selection and export | `third_party/finalize_dataset.py` |
| Pairing, split, preprocessing, augmentation | `fine_tuning_script/dinov3_thermal_rgb/dataset.py` |
| Model (shared encoder + LoRA + head), loss | `fine_tuning_script/dinov3_thermal_rgb/model.py` |
| Training loop and validation | `fine_tuning_script/dinov3_thermal_rgb/train.py` |
| Hyperparameters | `fine_tuning_script/dinov3_thermal_rgb/config.yaml` |

## 1. Source data

The labelled RGB–thermal pairs from the Caltech aerial RGB-thermal dataset ([paper, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/08026.pdf); [supplement](https://arxiv.org/html/2403.08997v2)):

```bash
wget -c "https://data.caltech.edu/records/cks6g-ps927/files/labeled_rgbt_pairs.zip?download=1" \
  -O labeled_rgbt_pairs.zip
unzip labeled_rgbt_pairs.zip        # -> labeled_rgbt_pairs/{color,thermal16,annotations}/
```

Each pair is `color/<flight>_eo-<frame>.jpg` (RGB), `thermal16/<flight>_thermal-<frame>.tiff` (single-channel uint16 raw sensor counts) and `annotations/<flight>_mask-<frame>.png` (segmentation mask). The RGB and thermal images of a pair are co-registered (pixel-aligned). Thermal values are raw, non-radiometric counts, not temperatures. The masks are carried through the export but are **not used** for training.

## 2. Preprocessing the downloaded data

Both scripts expect `labeled_rgbt_pairs/` next to them, write everything to `dataset_filter/`, and never modify the original files.

### 2.1 Quality audit: `python filter_dataset.py --policy audit`

Every pair is checked, with RGB and thermal handled separately at full resolution (RGB as luminance, thermal as native uint16):

- **Pair integrity:** the thermal file and the mask must exist, and the mask must have the same size as the RGB image. Otherwise the pair is rejected.
- **Near-constant frames (rejected):** standard deviation ≤ 2 and 1st–99th percentile spread ≤ 8 for RGB, or ≤ 4 and ≤ 16 for thermal. A frame is also rejected if ≥ 99.5 % of its pixels fall in one histogram bin (bin width 1 for RGB, 4 thermal counts). If either modality fails, the whole pair is rejected.
- **Low contrast or entropy (flagged for review only, not rejected):** low spatial range on a 240×150 downsample, or histogram entropy below 3 bits. Water and night scenes can look like this and still be useful.
- **Ground captures:** the supplement (Table S2) documents the `big_bear_*` and `arroyo_seco_*` sequences as captured from the ground, so they are marked for exclusion.

The output is `audit.csv`, with per-pair measurements and decisions, plus contact sheets for visual checks. In this audit no frame met the near-constant rejection rule.

### 2.2 Aerial selection and export: `python finalize_dataset.py`

The audit leaves the remaining frames' altitude unknown: the paper gives no per-frame height, only that aerial footage was mostly around 40 m. Frames were therefore selected by visually reviewing each sequence, not by an altitude threshold. A pair is **kept** only if it:

1. passed the quality audit;
2. is not from a documented or visually identified ground sequence (`big_bear_*`, `arroyo_seco_*`, `caltech-coregistered-nature-dataset_*`, `caltech_duck_ONR_2023-03-22-14-31-06`);
3. belongs to one of 12 reviewed aerial flights and falls inside that flight's frame-number keep range. The ranges cut out takeoff, landing and low-altitude frames; they are listed in `RANGES` in the script and saved to `visual_ranges.json`.

Kept pairs are exported to `dataset_filter/aerial_filtered/`:

```text
aerial_filtered/
  rgb/            <flight>_eo-<frame>.jpg        (copied unchanged)
  thermal_png16/  <flight>_thermal-<frame>.png   (TIFF -> 16-bit PNG, raw values preserved)
  annotations/    <flight>_mask-<frame>.png      (copied unchanged; unused in training)
```

Every thermal PNG is reloaded and compared pixel-for-pixel against its source TIFF. Per-pair decisions and reasons are in `final_manifest.csv`, `retained.csv` and `excluded.csv`; counts are in `final_summary.json`.

**Result: 1465 aerial RGB / thermal pairs from 12 flights** (ColoradoRiver flights 1–4, Castaic Lake flights 1–4, and four `caltech_duck_ONR` flights). The frame boundaries are judgment calls from visual review, not measured altitudes, and not every retained frame was inspected individually.

## 3. Training-time data pipeline (`dataset.py`)

- **Pairing:** `*_eo-N.jpg` is matched to `*_thermal-N.png` by flight and frame number. Any unpaired file is an error.
- **Train/validation split by whole flight** (`split_by: flight`, `val_fraction: 0.1`, seed 42). Adjacent frames of one flight are nearly identical, so splitting by individual frame would leak training content into validation. Flights are shuffled and the number of validation flights is chosen to get as close as possible to 10 %. The result is **1228 train / 237 validation pairs**, with **Castaic Lake flight 4** as the validation flight. Other flights at the same location can still appear in training.
- **RGB:** scaled to [0, 1], then normalised with ImageNet mean and standard deviation (the statistics used for DINOv3 LVD-1689M).
- **Thermal:**
  1. Raw uint16 counts are mapped to [0, 1] using each image's own 1st and 99th percentiles, clipping values outside that range.
  2. The result is repeated to 3 channels, because the frozen patch embedding expects 3 channels.
  3. It is standardised with mean 0.4780 and standard deviation 0.2604, measured on 500 training-split images after step 1 (`python dataset.py --stats`).
- **Training augmentation:**
  - **Same geometry for both images**, so the pair stays pixel-aligned: RandomResizedCrop (scale 0.6–1.0, aspect 3:4–4:3) to 224×224, plus a horizontal flip with p = 0.5.
  - **RGB only:** colour jitter (brightness 0.4, contrast 0.4, saturation 0.2, hue 0.05; p = 0.8) and greyscale (p = 0.1).
  - **Thermal only:**
    - gamma 0.7–1.4 (p = 0.5)
    - contrast 0.7–1.3 with brightness ±0.1 (p = 0.8)
    - Gaussian blur σ 0.1–1.5 (p = 0.3)
    - Gaussian noise σ 0.02 (p = 0.3)
- **Validation:** resize the short side to 224 and centre-crop to 224×224, with no augmentation.

## 4. Model and fine-tuning (`model.py`, `train.py`)

**Architecture:** **one shared encoder** for both modalities, `facebook/dinov3-vitl16-pretrain-lvd1689m` (ViT-L/16). All pretrained weights, norms included, are frozen.

- **LoRA adapters** (low-rank adaptation; [Hu et al., 2021](https://arxiv.org/abs/2106.09685)) are added to the query and value projections (`q_proj`, `v_proj`) of all 24 transformer blocks: rank 8, alpha 16 (scale = alpha/rank = 2), dropout 0.05.
  - Each adapted layer computes `W x + 2 · B(A x)`.
  - B is initialised to zero, so training starts exactly at the pretrained model.
  - The implementation is plain PyTorch, without the PEFT library.
- **Embedding:** the CLS token after the final layer norm (`pooler_output`) goes through a **shared projection head**, Linear(1024 → 1024) → GELU → Linear(1024 → 512), and is then L2-normalised.
- RGB and thermal therefore share the encoder, adapters and head. Only their input normalisation differs.

**Loss:** symmetric InfoNCE, a CLIP-style contrastive loss.
- The logits are the cosine similarity matrix of the batch's RGB and thermal embeddings, multiplied by a learnable inverse temperature. The temperature starts at 0.07 and is clamped to [0.01, 0.5].
- The matched pairs on the diagonal are the positives. The loss is the average of the RGB→thermal and thermal→RGB cross-entropies.
- With batch size 4, each query has 3 in-batch negatives. There is no memory queue or gradient accumulation.

**Optimisation:**
- AdamW with betas (0.9, 0.999) and weight decay 0.05 on weight matrices only. Biases, norms and the temperature get no weight decay.
- Learning rates: 1e-5 for the LoRA adapters, 3e-5 for the head and temperature.
- Schedule: linear warmup over the first 5 % of steps, then cosine decay to 1 % of the peak.
- Gradient-norm clipping at 1.0.
- Mixed precision (bf16 where supported, otherwise fp16), with non-reentrant gradient checkpointing.
- 40 epochs, 1 GPU, seed 42.

**Validation and checkpointing:**
- Before training, retrieval is measured with the raw DINOv3 CLS embedding (epoch 0 in `metrics.csv`). After each epoch it is measured with the fine-tuned embeddings.
- The metric is Recall@1/5/10 in both directions over the 237 validation pairs.
- `best.pt` is the epoch with the highest mean Recall@1 across the two directions. `last.pt` is the final epoch.
- A checkpoint holds only the trainable weights (LoRA A/B, head, temperature), the resolved config, the epoch and the validation metrics, about 9.5 MB in total. To use it, load the same base model and apply the adapters on top.

Commands, run from `fine_tuning_script/dinov3_thermal_rgb/` (setup details in `REMOTE_SETUP.md`):

```bash
python dataset.py --check --stats        # pairing, split, tensor shapes, thermal mean/std
python test_training.py                  # offline checks with a tiny stand-in encoder
python train.py --config config.yaml     # 40 epochs
```

## 5. Runs

| Run | Setup | Notes |
| --- | --- | --- |
| `runs/20261107-172737` | Shared encoder + LoRA, as described above | **The only checkpoint kept.** `best.pt` = epoch 35 (SHA-256 `55eb46dc700904101d55aef1c9598b78bbcfa251a17926f4e9c593191dab47f8`), also at `artifacts/20261107-172737/best.pt`. `last.pt` (epoch 40, near-identical metrics) was removed. |
| `runs/20261107-060955` | Earlier two-tower version: separate RGB and thermal encoders, last 4 blocks unfrozen, separate heads, batch size 2 | Validation mean R@1 fell below the untrained baseline, so it was replaced by the LoRA setup. Checkpoints removed locally; logs and splits kept. |
| `runs/20261107-060705` | Two-tower, 1-epoch test run | Not used; checkpoints removed. |

The `runs/` folders are ignored by Git; the checkpoint has to be copied separately.

## 6. Reproduce on our dev set (8 Nov 2026)

The checkpoint is not in git (`fine_tuning/weights/` is ignored): put `best.pt` of run `20261107-172737` at
`fine_tuning/weights/best.pt.zip` (SHA-256 `55eb46dc700904101d55aef1c9598b78bbcfa251a17926f4e9c593191dab47f8`).
Both commands use the local base model `submission/models/dinov3` (no download) and need `torchvision` in the repo
`.venv` (`uv pip install --python .venv/bin/python --no-deps torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126`).

### 6.1 The tile-retrieval table (`refdata/finetuneresults .csv`)

```bash
bash fine_tuning/repro_tile_retrieval.sh            # -> refdata/finetune_repro/{summary.csv, per_frame_*.csv}
```

Setup of that table: the first 400 frames of the *raw* dev set (prior = truth), colour tiles on a √2 ladder
(0.6-3.39 m/px, no overlap), query centring mean fitted 2-fold inside the same 400 frames. The rerun matches all 64
rows in frames and candidate counts; hit@K is within 2.75 points (11 frames) and the median rank within 4, for
the base and the fine-tuned model alike (bf16 numerics on another GPU, presumably). Per-frame ranks, which the
table did not have, give paired tests. Deployed level rule ("auto"), CLS, centred, fine-tuned vs base:
R@8 32.2 -> 43.0 % (68 frames gained / 25 lost, sign test p = 1e-5), R@16 49.2 -> 55.8 % (55 / 29, p = 0.006).

### 6.2 Our protocol (what decides the pipeline)

```bash
SD_MAP=refdata/small_sat_area SD_MODELS=submission/models SD_PREPROCESS=submission/preprocess \
  .venv/bin/python submission/scripts/gpu_ablations/4-1_text_finetune_retrieval.py
```

440 held-out frames of the offset dev set (prior moved up to 5 km), the deployed tile index (grey, 50 % overlap,
11 levels), the deployed search disc, centring with the thermal mean of the 60 tuning frames, all descriptors centred.

**How retrieval is scored matters.** The script above ranks only the single tile nearest the footprint centre
("single-tile R@K"). With 50 % tile overlap, a neighbour of that tile that ranks higher counts as a miss, although the
pipeline would use it. The pipeline's own rule ("funnel rule", `diagnose_stages.py` `coarse_rank_topk`): non-maximum
suppression at half a tile, top K, and a hit is any candidate within half a tile of the footprint centre. R@16,
paired against the deployed centred CLS:

| fine-tuned descriptor | single-tile R@16 (deployed 46.4 %) | **funnel-rule R@16 (deployed 65.2 %)** |
|---|---|---|
| CLS (1024-d), grey tiles (deployed) | 43.4 % (p = 0.21) | **71.6 %, +6.4 [2.3, 10.7], 59 / 31, p = 0.004** |
| CLS (1024-d), colour tiles | 47.0 % (p = 0.84) | 70.0 %, +4.8, p = 0.04 |
| head (512-d), grey tiles | 43.4 % (p = 0.22) | 66.4 %, +1.1, p = 0.70 |
| head (512-d), colour tiles | 44.1 % (p = 0.37) | 69.3 %, +4.1, p = 0.095 |

Under the funnel rule the fine-tuned CLS on grey tiles **retrieves significantly better**, almost all of it below
150 m (53.1 -> 61.7 %, p = 0.009; 256 frames). It lifts the right *area* as a group, which single-tile rank
misses. The 512-d head, which training optimised, is not better: the LoRA backbone's CLS carries the gain.

End to end it is not yet measured. Below 150 m the matcher accepts a right candidate for only 19 % of retrieved
frames (vs 67 % at 150-300 m), so the extra retrievals convert to few points. The frames it gains are 44 / 6 / 9
in the three altitude bands, and it loses 8 frames that the frozen pipeline answers (72 points). The frozen
pipeline keeps the web-trained DINOv3. A fine-tuned encoder needs an end-to-end run on the 440 frames (a new tile
index plus `DinoEncoder` with LoRA) before it can replace it. Analysis: `refdata/final_ironing/results/finetune_why/`
(`ft_nms.py` funnel rule, `ft_e2e.py` end-to-end estimate).
