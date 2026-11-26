# CAEVL retrieval encoder (satellite-only training)

Re-implementation of CAEVL from the paper, for coarse retrieval on the panchromatic map.
Paper: Amadei et al., "Beyond Paired Data: Self-Supervised UAV Geo-Localization from Reference Imagery Alone", WACV 2026, [arXiv 2512.02737](https://arxiv.org/abs/2512.02737) (CC BY 4.0).
The authors' repository (github.com/Tristan-Amadei/caevl) has no licence, so no code is copied from it.

## Why

Both sides become Canny edge maps before the encoder, so the descriptor ignores the sign of the contrast.
Panchromatic shows vegetation bright, daytime LWIR shows it dark; edges are the same in both.
Training uses map tiles only, so it can run on the released evaluation map before the evaluation.
The encoder is a 33 M parameter CNN (1.4 GFLOPs per tile), about 100 times cheaper than DINOv3 ViT-L.

## Files

| File | What |
|---|---|
| `submission/code/sd/caevl.py` | Encoder, edge extraction, `CaevlEncoder` (inference, same contract as `DinoEncoder`) |
| `make_tiles.py` | Random fully valid 512 px training renders from the map (no UAV image) |
| `train.py` | Stage 1 edge autoencoder + DINOv2 perceptual loss, stage 2 VICRegL; `selftest` checks the view geometry and losses |
| `embed_dev.py` | Dev: tile tokens for one encoder, reusing an existing pyramid |
| `report.py` | Recall table by split and altitude band, sign test against a base variant |
| `make_split.py`, `splits/` | The 180 tune / 320 test split of the Pokhran dev frames (with `perturb_sc.py --seed 0`); canonical lists and md5s |
| `sweep.py` | Dev: query / scoring variants (centring, CSLS, whitening, ...) on a fixed tile index |
| `rerank_handcrafted.py`, `handcrafted.py` | Dev: rerank the funnel's top N with CFOG / RIFT (functions copied from the team's ref2 replay script) |
| `ensemble_rerank.py` | Dev: rank / score fusion of cosine, CFOG and RIFT over that pool |
| `submission/code/sd/mixvpr.py`, `sd/dinoedge.py` | Experimental encoders for the same training: MixVPR (ResNet-50 + MixVPR head) and DINOv3 ViT-L + LoRA (stage 2 only) |

## Pipeline switch

`settings.RETRIEVAL_ENCODER = "caevl"` with `CAEVL_WEIGHTS` pointing at a stage-2 checkpoint.
`code/preprocess` then writes CAEVL tile tokens and serve encodes queries with it.
Serve refuses tokens built by another encoder.
Centring (`CENTRE_DESCRIPTORS`) works for CAEVL too: the query mean is `code/sd/caevl_query_mean.json`
(`settings.CAEVL_QUERY_MEAN`, written by `submission/tools/query_mean.py --encoder caevl` from the tuning frames);
`sd/centring.py` refuses a query mean computed with another encoder.

## Run (dev)

```bash
python make_tiles.py PRE_BASE MAP_DIR TILES --n 130000 --frames DEV/metadata.csv
python train.py ae      TILES OUT_all --subset all
python train.py vicregl TILES OUT_all --subset all --init OUT_all/ae.pt
python train.py ae      TILES OUT_holdout --subset holdout
python train.py vicregl TILES OUT_holdout --subset holdout --init OUT_holdout/ae.pt
SD_OVERRIDES=variant.json python embed_dev.py PRE_BASE MAP_DIR PRE_VARIANT
SD_OVERRIDES=variant.json python ../../submission/tools/retrieval_eval.py DEV_SC name=PRE_VARIANT --frames frames.txt --ranks ranks.csv
```

`holdout` trains only on tiles whose extent stays out of every dev frame's search disk.
`all` trains on the whole map, as the final evaluation would on the released map.

## Results (pokhran dev, rs-epyc, 2026-11-25)

Full tables: `results/report_v2*.md` (v1 models: `results/report_v1.md`).
The search centre is perturbed up to 5 km (dev_sc); R@16 is the share of frames whose right tile reaches fine matching.
Query Canny 30/90 with blur 1.0 was picked on the 180 tuning frames; the numbers below are the 320 test frames.

| model | stage-2 epochs (best) | R@1 | R@16 | R@32 | median rank |
|---|---|---|---|---|---|
| random encoder | - | 0.009 | 0.106 | 0.219 | 131 |
| holdout, patience 5 | 9 (3) | 0.078 | 0.397 | 0.544 | 24 |
| holdout, patience 15 | 29 (13) | 0.059 | 0.397 | 0.578 | 25 |
| all scenes, patience 5 | 9 (3) | 0.053 | 0.319 | 0.512 | 31 |
| all scenes, patience 15 | 52 (36) | 0.087 | 0.447 | 0.631 | 20 |

All scenes with patience 15 beats the held-out model on the same frames (184 wins / 113 losses, sign test p = 4.5e-5).
The weak band is still 0-300 m AGL (R@16 about 0.2-0.25).

### Against DINOv3 (same frames, tiles and search discs)

`results/report_v3_{single,funnel,funnel_vs_pok}.md`; base for the sign tests = DINOv3 as deployed.
Funnel R@16 is the pipeline's own rule (`retrieval_eval.py` funnel rank: NMS at half a tile, top 16, a hit is any
candidate within half a tile of the true footprint centre); single-tile R@16 counts only the tile nearest it.
Test split (320 frames):

| retrieval | single-tile R@16 | funnel R@16 | funnel R@16 at 0-300 / 300-1000 / 1000-2000 m | funnel median rank |
|---|---|---|---|---|
| DINOv3 L/16, centred as deployed (old-PS thermal mean) | 0.200 | 0.306 | 0.03 / 0.12 / 0.59 | >32 |
| DINOv3 L/16, raw | 0.188 | 0.284 | 0.05 / 0.12 / 0.52 | >32 |
| DINOv3 L/16, centred, thermal mean of the 180 tuning frames | 0.250 | 0.388 | 0.18 / 0.29 / 0.56 | 26 |
| DINOv3 L/16 on the Canny edge maps | 0.231 | 0.400 | 0.12 / 0.18 / 0.74 | 28 |
| CAEVL, random weights | 0.116 | 0.247 | 0.00 / 0.04 / 0.53 | >32 |
| CAEVL, held-out, patience 15 | 0.397 | 0.594 | 0.30 / 0.55 / 0.83 | 12 |
| CAEVL, all scenes, patience 15 | **0.447** | **0.625** | 0.28 / 0.61 / 0.84 | **11** |

CAEVL all scenes vs the best DINOv3 (re-centred): funnel 173 wins / 82 losses, p = 1.2e-8; held-out 164 / 87, p = 1.3e-6.
DINOv3 weights: `camenduru/dinov3-vitl16-pretrain-lvd1689m` (the official repo is gated), checked tensor by tensor
against `timm/vit_large_patch16_dinov3.lvd1689m`; config and preprocessor files are identical to the official ones.

### Improving the trained model without retraining (`sweep.py`, `results/sweep/`)

Model fixed (all scenes, patience 15). Every choice was made on the 180 tuning frames; the test split was scored once, for the chosen setting.
`sweep.py` reproduces `retrieval_eval.py` exactly (base row: test funnel R@16 0.625, R@32 0.750).

| round | tried (tuning split, funnel R@16 / R@32; base 0.667 / 0.733) | outcome |
|---|---|---|
| r1 | query high-pass (sigma 8-64), CLAHE, percentile stretch; TTA over scale and rotation | all worse or flat |
| r2 | **centring** (tile minus per-level mean, query minus tuning-frame mean); CSLS hubness; neighbour smoothing; DINOv3 fusion | **centring 0.728 / 0.794 (83/39, p < 0.001)**; CSLS small; smoothing worse; fusion flat |
| r3 | centring of one side only; centring + CSLS / fusion / TTA / query-Canny regrid / high-pass | both sides needed (tile-only 0.544); additions within 1-2 frames |
| r4 | PCA whitening per level; altitude-aware query mean; NMS radius 0.75-1.5 tiles | all worse |
| r5 | ensembles of 2 and 4 trained models; per-dimension standardisation | flat or worse |
| r6 | spatial re-ranking of the top 32-128 with the 8x8 local features (shift +-1-3 cells) | flat or worse |

Chosen: centring only (query mean = mean CAEVL descriptor of the tuning frames, as `thermal_mean.json` is for DINOv3).
Test split (320 frames), funnel rule:

| | R@16 | R@32 | 0-300 m R@16 | 300-1000 m | 1000-2000 m | 2000+ m | median rank |
|---|---|---|---|---|---|---|---|
| CAEVL all scenes p15 | 0.625 | 0.750 | 0.279 | 0.607 | 0.840 | 0.708 | 11 |
| + centring | **0.734** | **0.822** | **0.492** | 0.704 | 0.890 | 0.875 | 7 |

Paired: 142 wins / 97 losses, p = 0.004 (single-tile R@16 0.447 -> 0.572, p = 8e-8).

### Handcrafted rerank of the funnel pool (`rerank_handcrafted.py`, `ensemble_rerank.py`)

CAEVL all scenes p15 + centring; NMS keeps the top 128 per frame (cosine order); CFOG (masked NCC over all shifts)
and RIFT (phase-congruency keypoints, translation consensus) match the full north-up thermal image, resampled to the
tile GSD, against each PAN tile. Parameters are the ref2 defaults; nothing is tuned on these frames except the
`zw` weights (tuning split only). Hit = within half a tile of the true footprint centre. Test split (320 frames),
upper bound (a hit anywhere in the top 128) 0.916:

| order | R@1 | R@16 | R@32 | paired vs cosine @16 | paired vs RIFT @16 |
|---|---|---|---|---|---|
| cosine (funnel today) | 0.181 | 0.734 | 0.822 | | |
| CFOG peak | 0.550 | 0.850 | 0.888 | +51/-14, p = 4e-6 | |
| RIFT inliers | 0.675 | 0.862 | 0.897 | +50/-9, p = 5e-8 | |
| RRF(CFOG, RIFT) | 0.675 | 0.881 | 0.903 | +53/-6 | +7/-1, p = 0.07 |
| z(cosine, CFOG) | 0.591 | 0.859 | 0.897 | +48/-8 | |
| z(cosine, RIFT) | 0.688 | 0.869 | 0.900 | +50/-7 | |
| **z(cosine, CFOG, RIFT)**, equal weights | **0.731** | **0.888** | **0.909** | +53/-4, p = 6e-12 | +9/-1, p = 0.02 |

z = sum of per-frame z-scores (score fusion); RRF = 1 / (60 + rank) (rank fusion with cosine lowers R@1 to ~0.42).
With the top 64 instead: CFOG 0.822 / 0.856, RIFT 0.819 / 0.850 (upper bound 0.875). Below 150 m the right tile is
often not in the pool (upper bound 0.65), so the gain there is capped by retrieval. CPU on one rs-epyc core: about
67-84 ms (CFOG) + 42 ms (RIFT) per candidate; the tile side could be precomputed offline. Full tables (all orders,
tune / all splits, altitude bands) in `results/rerank_hc_top{64,128}/` (gitignored).

