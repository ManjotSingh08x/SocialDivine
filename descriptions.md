# SocialDivine: what ships, and where it lives

Branch **`xeon-optimize`** is the head: every other branch merges into it. It starts from the mid-term freeze
`7f4c68e` (8 Nov, image `team4389:mid2`). Code: `submission/code/` (`run`, `preprocess`, `sd/`). Every switch is in
`sd/settings.py`; `code/overrides.json` or `SD_OVERRIDES=<json>` override them for ablations.

## Pipeline (as on this branch)

| Stage | What | Where | Switch |
|---|---|---|---|
| Map preprocess | Tile pyramid, 256 px tiles at 11 GSD levels, one descriptor per tile | `sd/build.py` | `RETRIEVAL_ENCODER` (preprocess and serve must match; checked) |
| Query preprocess | North-up warp, 256 px preview | `sd/query.py` | |
| Encoder | **CAEVL** (Canny edges → CNN, trained on map tiles only) | `sd/caevl.py` | `RETRIEVAL_ENCODER` = `caevl` (default) \| `dinov3` (mid-term) |
| Coarse ranking | Cosine in the 5 km disc, centred: tile − level mean, query − tuning-frame mean; NMS 0.5 tile | `sd/localise.py`, `sd/centring.py` | `CENTRE_DESCRIPTORS`; query mean `sd/caevl_query_mean.json` (CAEVL) or `sd/thermal_mean.json` (DINOv3) |
| Re-ranking | Top `RERANK_N`=128 reordered by z(cosine, CFOG peak, RIFT inliers); first `TOP_K`=16 go on | `sd/rerank.py`, `sd/handcrafted.py` | `RERANK` = `handcrafted` \| `none`; `RERANK_BUDGET_S` 6 |
| Fine matching | **MINIMA SP+LightGlue** first (zero-shot); **XoFTR 640** if SP+LG does not accept | `sd/models.py` (`MinimaMatcher`, `XoFTRMatcher`) | `SD_MATCHER2` = `sp_lg` \| `""` (XoFTR only); `SD_MATCHER` |
| Accept | MAGSAC homography; inliers ≥ 30 (each matcher), scale, rotation, inside, prior | `sd/localise.py` | `MIN_INLIERS`, `MIN_INLIERS2`, `DEADLINE_S` 24 |

## Models

The store is **Poseidon `/mnt/ironwolf4tb/socialdivine/models/`**, checked by `MANIFEST.sha256` there. Pull it with
`submission/fetch_models.sh`; it lands in `submission/models/`, which is mounted as `/data/models`.

| Model | Path in the store | sha256 (first 12) | Other copies | Licence |
|---|---|---|---|---|
| DINOv3 ViT-L/16 LVD-1689M | `dinov3/` | `dcb2e45127cc` (safetensors) | kratos `~/SocialDivine/submission/models/dinov3` | DINOv3 License |
| XoFTR 640 | `xoftr/weights_xoftr_640.ckpt` | `6e7f24e553f7` | kratos `~/ext/sd_final2/models/xoftr`, Jetson | Apache-2.0 |
| MINIMA LightGlue (zero-shot) | `minima/minima_lightglue.pth` | `bd981be2f5e8` | kratos `~/ext/sd_final2/models/minima` | Apache-2.0 |
| SuperPoint v1 | `minima/superpoint_v1.pth` | `52b670862964` | same | **non-commercial research only**: check against the rules |
| CAEVL (all scenes, stage 2, patience 15) | `caevl/caevl.pt` (= `caevl_all_scenes_vicregl.pt`) | `23181069705b` | `chayan@192.168.184.71:~/work/caevl/share/caevl_cnn_weights/` | team's own weights (CC BY 4.0 paper, re-implemented) |
| CAEVL, other checkpoints | `caevl/` (stage-1 AE, held-out model; Chayan's 180-frame query means, reference only, no `encoder` key) | see `caevl/MANIFEST.json` | same | |
| SP+LG fine-tuned | — | — | none yet; zero-shot SP+LG ships until one exists | |

## Latest result: xeon-optimize defaults on the 400 test frames (kratos, 26 Nov)

Commit `c190222`: CAEVL + centring (mean of the 100 tuning frames), CFOG+RIFT rerank of the top 128, SP+LG → XoFTR,
TOP_K 16, deadline 24 s. Map tiled inside the frames' search-disc box only (`TILE_BBOX`), 254,797 tiles. Run with
`scripts/diagnose_stages.py --skip-fine --skip-oracle`; outputs in kratos `~/xo_run/test400_default/`.

| Altitude (m) | Frames | Right tile in top 16 | Right tile #1 | Answered | Points | Accuracy |
|---|---|---|---|---|---|---|
| < 150 | 32 | 62% | 50% | 14 | 116 | 0.362 |
| 150–300 | 56 | 82% | 80% | 38 | 342 | 0.611 |
| 300–500 | 54 | 94% | 91% | 46 | 372 | 0.689 |
| 500–800 | 87 | 95% | 92% | 72 | 605 | 0.695 |
| 800–1200 | 51 | 90% | 69% | 28 | 189 | 0.371 |
| ≥ 1200 | 120 | 94% | 62% | 36 | 253 | 0.211 |
| **All** | **400** | **90%** | **75%** | **234** | **1877** | **0.469, 0 wrong** |

- Answers came from SP+LG for 150 frames and from XoFTR for 84.
- Rerank time: median 3.6 s, max 5.4 s. Serve time: mean 4.3 s, max 8.3 s (kratos; not yet on the Orin).
- Losses: in 131 frames the right tile reached fine matching but was not accepted; in 41 it never reached the top 16.

## Documented numbers from before (other splits)

| What | Number | Split | Source |
|---|---|---|---|
| Mid-term freeze, end to end | 1354 points, 0 wrong | 440 held-out Orin frames | `submission/README.md` |
| + SP+LG → XoFTR, TOP_K 32, deadline 27 s | 1902 points, 0 wrong, max 26.8 s | same 440 | `final-improve` 3f2e495 |
| CAEVL + centring, coarse funnel R@16 / R@32 | 0.734 / 0.822 | 180 tune / 320 test | `fine_tuning/caevl/README.md` |
| + CFOG/RIFT rerank of top 128 | 0.888 / 0.909 (R@1 0.731) | same | same |
| Fusion `f3v2_fused_grid` / DSMAC / interleave, hit@32 | 0.81 / 0.775 / 0.89 | 100 tune / 400 test | `expt-coarse-retrieval` RESULTS_pokhran.md |

Agreed protocol from now on: **100 tune / 400 test** (`make_devset.py` seed 0, prior moved ≤ 5 km). Measure on
kratos once the code is in, then end to end on the Orin.

## Merge log

| From | What came in | Commit |
|---|---|---|
| `midterm-final` 7f4c68e | Base (mid-term freeze) | — |
| `goku` 258f597 (Chayan) | CAEVL encoder and switch, `fine_tuning/caevl/`, fine-matching bench. `models.py` keeps the freeze's `finetune.json` path | dfffb1d |
| new | CAEVL centring with a per-encoder query mean (`tools/query_mean.py`) | 27f0754 |
| new (port of goku's dev rerank) | CFOG+RIFT rerank in serve, torch on the GPU; 128 candidates in 3.4 s on kratos | 7ec18b1 |
| `final-improve` 3f2e495 | SP+LG → XoFTR cascade and vendored `code/MINIMA`; TOP_K and deadline left at the freeze values | 50017c7 |
| `midterm_presubmit` 5673a47 (Spoctic47) | Rerank study tools only (`zero_shot_mean_ranking/`). Not taken: the parallel `submission/code/solution` pipeline | 6f7f948 |
| Waiting | `expt-coarse-retrieval` (fusion, DSMAC, interleave → `sd/fuse.py`), after Manjot. A fine-tuned SP+LG later replaces the zero-shot weights | |
| Skipped | `pipe`, `jetson-submission`, `tile-compression-bench`, `pipeline-monitor`, `drone-encoder-profiling`, `laabhanvi` (already in the base); `Blastoise`, `aandhiiz`, `thermalgen_branch` (old experiments, 5–8 Nov); `cre-sccloc` (folded into 3ef7cf0) | |

## Before serving with the defaults

1. `python3 submission/tools/query_mean.py DEV OUT/caevl_query_mean.json --encoder caevl --frames TUNE100.txt`, then copy it to `submission/code/sd/`.
2. Re-run `code/preprocess` with CAEVL.
3. To run the mid-term configuration: `RETRIEVAL_ENCODER=dinov3`, `RERANK=none`, `SD_MATCHER2=""`.
