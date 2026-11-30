# Coarse retrieval on the Pokhran dev set (24 Nov 2026)

Numbers from runs on kratos (RTX 5070 Ti) and the Orin NX `white` (15 W). Code: this folder.
Per-frame results were written to `results/{tune,test}/` on kratos (git-ignored, not in this commit).

## Data

| Data | Details |
|---|---|
| Drone frames | Pokhran `d1`: 500 thermal nadir frames, ~100 m to >1,600 m altitude, `metadata.csv` (position, altitude, yaw/pitch/roll, camera). `refdata/drone/d1/{metadata.csv,frames/}` |
| Map | Cartosat-3 PAN, 7 scenes (2684532111, 2684532121, 2684532131, 2684532171, 2684532221, 268453231, 268703331), 0.28 m/px, UTM 42N, Dec 2021 - Mar 2024; newest scene wins where they overlap (`scripts/kratos/make_scenes_index.sh`) |
| Tiles | 206,594 north-up tiles, 256 px, 50 % overlap, 11 levels 0.57-18 m/px, inside the frames' search discs |
| Backbone | DINOv3 ViT-L/16 (the frozen shipped weights) |
| Split | seeded, stratified by altitude: 100 tune / 400 test. Configs chosen on tune; numbers below are test |
| Priors | metadata `lat_sc` = truth, so each prior is moved by a seeded random offset up to 5 km |
| Hit | candidate within half a tile of the true footprint centre, after NMS at half a tile |

## Results (test, n = 400)

| Coarse method | hit@1 | hit@8 | hit@16 | hit@32 | median first-hit rank |
|---|---|---|---|---|---|
| `p0_cls` (centred CLS, shipped) | 0.045 | 0.255 | 0.375 | 0.560 | 19 |
| `p0_cls_cover` (same, `cover` level rule) | 0.088 | 0.318 | 0.480 | 0.675 | 13 |
| `p2_vlad_L20` | 0.125 | 0.368 | 0.540 | 0.692 | 11 |
| `f3v2_fused_grid` | 0.150 | 0.498 | 0.680 | **0.810** | 8 |
| DSMAC orientation (`scripts/dsmac_eval.py`, no training) | **0.333** | **0.672** | **0.740** | 0.775 | - |
| DSMAC raw intensity | 0.085 | 0.310 | 0.445 | 0.537 | - |
| Interleave `f3v2_fused_grid` / DSMAC orientation (16 each) | - | 0.642 | 0.805 | **0.890** | - |
| GeM over DINOv3 L24 patches | 0.045 | 0.235 | 0.360 | 0.485 | 22 |

hit@32 by altitude band (shipped / f3v2 / DSMAC / interleave):
<150 m 0.16 / 0.44 / 0.44 / 0.66; 150-300 m 0.23 / 0.61 / 0.64 / 0.73; 300-500 m 0.43 / 0.89 / 0.89 / 0.94;
500-800 m 0.52 / 0.86 / 0.94 / 0.98; 800-1200 m 0.71 / 0.82 / 0.84 / 0.94; >=1200 m 0.85 / 0.93 / 0.72 / 0.92.

DSMAC: north-up preview correlated over the whole search disc by FFT at max(level, 2.26) m/px; "orientation" =
gradient orientations with doubled angles (contrast-polarity invariant), magnitude-weighted, normalised.

## Orin NX timing (`scripts/jetson_timing.py`, 20 test frames, 15 W)

| | `p0_cls` | `f3v2_fused_grid`, re-ranker on CPU | `f3v2_fused_grid`, re-ranker on CUDA |
|---|---|---|---|
| coarse stage per frame | 6.5 ms | 3.7 s median / 7.5 s p90 | **0.17 s median / 0.26 s p90** |
| process peak RSS | - | 14.2 GB | **4.1 GB** (11.3 GB still available) |

Use `--device cuda` (the retriever's reranker device); the CPU path eats the fine-stage budget.
Stores for this map: cls_L24 0.4 GB + vlad_L20_c32 0.4 GB + patch_L24_pca64_g16 6.4 GB. DSMAC not timed on the Orin yet.

## The fine stage caps the pipeline on Pokhran (`scripts/fine_rerank_oracle.py`)

Shipped fine stage (`final/` build: MINIMA SP+LightGlue -> XoFTR, shipped crops and acceptance checks), given the
TRUE footprint (`--true-only`): SP+LightGlue accepts 25.8 %, XoFTR 19.0 %, cascade 37.0 % (13 % at >= 1200 m).
Accepted answers are ~10 m off; rejections are too few inliers (with >= 30 inliers the checks pass 103/104 and 76/85).
Upper bound end to end (coarse hit@32 x fine accepts the true tile): shipped 17.5 %, f3v2 29.7 %, interleave 33.5 %,
perfect coarse 37 %.

SP+LightGlue as a re-ranker of the f3v2 top 16: hit@1 0.150 -> 0.265, hit@16 unchanged (it finds no match on ~70 %
of frames even on the true tile).

## Not finished

- SCC-Loc retrieval (`cre/ext`, `configs/ext`, `scripts/build_external_store.py`): integrated, never evaluated.
- Fine-tuning (`scripts/prep_pairs.py`, `scripts/train_sccloc.py`): Thermal-UAV (7,910 train / 400 valid pairs,
  yaw sign -1 checked) and Pokhran tune pairs built, no training run.
