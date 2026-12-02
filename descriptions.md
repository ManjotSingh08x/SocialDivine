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
| Coarse ranking | Cosine in the 5 km disc, centred: tile − level mean, query − tuning-frame mean; NMS 0.5 tile. Tile descriptors held as float16 | `sd/localise.py`, `sd/centring.py` | `CENTRE_DESCRIPTORS`, `TOKENS_DTYPE`; query mean `sd/caevl_query_mean.json` |
| DSMAC | Gradient-orientation FFT correlation of the frame over the whole search disc at ≥ 3.2 m/px (port of Manjot's `cre/dsmac.py`); its first 16 peaks are interleaved with the cosine list | `sd/dsmac.py` | `DSMAC_INTERLEAVE` 16 (0 = off), `DSMAC_MIN_GSD` 3.2 |
| Re-ranking | Pool of `RERANK_N`=128 reordered by equal-weight z(cosine, CFOG peak, RIFT inliers); first `TOP_K`=16 go on. Tiles rendered per batch; RIFT descriptors from integral images | `sd/rerank.py`, `sd/handcrafted.py` | `RERANK` = `handcrafted` \| `none`; `RERANK_SIGNALS`, `RERANK_WEIGHTS`, `RERANK_BUDGET_S` 6 |
| Fine matching | **MINIMA SP+LightGlue** first (zero-shot); **XoFTR 640** if SP+LG does not accept. Satellite crop capped at 1280 px (960 px below 500 m) | `sd/models.py` (`MinimaMatcher`, `XoFTRMatcher`) | `SD_MATCHER2` = `sp_lg` \| `""`; `MATCH_LONG_SIDE` 1280, `MATCH_LONG_SIDE_LOW` (500 m, 960) |
| Accept | MAGSAC homography; inliers ≥ 30 (each matcher), scale, rotation, inside, prior | `sd/localise.py` | `MIN_INLIERS`, `MIN_INLIERS2` |
| Time | A candidate starts only if it fits by `DEADLINE_S` 29 s; every row is answered by `HARD_DEADLINE_S` 29.5 s (cancel flag) | `sd/serve.py`, `sd/localise.py` | `DEADLINE_S`, `HARD_DEADLINE_S` |
| Crash recovery | `code/run serve` is a supervisor: a worker crash or hang costs one row (no_match), not a container restart | `sd/supervisor.py`, `sd/serve.py` | — |

Presets for the old configurations (old `xeon-optimize`, + DSMAC, 960 px crops, ...) are in `submission/configs/`; see
its README.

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
| DISK epipolar (official, frozen) | `disklg/epipolar-save.pth` | `6e0cf5df4aba` | kratos `~/disk_lg_weights`, Jetson `~/xo/models/disklg` | Apache-2.0 (cvlab-epfl/disk, via kornia) |
| DISK-LightGlue retrained (Akul, run `lg_disk_epipolar_v1`, 67 % milestone) | `disklg/lg_disk_epipolar_v1_p67.pt` | `1a7a11913226` | kratos (Akul) `fine_retrieval_exp/runs/lg_disk_epipolar_v1/ckpt_p67.pt`, Jetson `~/xo/models/disklg` | team's own weights (LightGlue code Apache-2.0) |

## Final numbers for this branch (`xeon-integrate`, 28 Nov)

| Where | Frames | Points | Accuracy | Answered | Wrong | Time per frame | Memory peak |
|---|---|---|---|---|---|---|---|
| **Orin NX 15 W, team harness** | 400 real test | **1965** | **0.491** | 248 | **0** | mean 18.0 s, max 28.7 s | 12.7 GB |
| Orin NX 15 W, team harness | 800 synthetic (test only) | 6548 | 0.819 | 660 | **1** | max 29.5 s | 12.9 GB |
| **kratos, `scripts/diagnose_stages.py`** | 400 test | **2066** | **0.516** | 260 | **0** | mean 6.6 s, max 14.8 s | – |
| kratos, same script, `xeon-optimize` today | 400 test | 1877 | 0.469 | 234 | 0 | mean 5.0 s, max 10.1 s | – |

Orin by altitude:

| Band | Answered | Points | Accuracy |
|---|---|---|---|
| 0–300 m | 65% | 476 | 0.541 |
| 300–1000 m | 80% | 1054 | 0.659 |
| 1000–2000 m | 44% | 397 | 0.315 |
| ≥ 2000 m | 27% | 38 | 0.146 |

Run-to-run noise on the Orin is about ±20 points: this configuration scored 1974, 1955 and 1965.

**Synthetic frames.**
- **Results:** 6548 points, 1 wrong. The older `fast16` configuration (DSMAC 1.6 m/px, 960 px crops) scored 6743, 0 wrong.
- **The wrong answer:** `syn_000308`, 1463 m, 61σ off. XoFTR accepted 35 inliers out of 1324 matches after SP+LG found nothing.
- **Tune100 does not support a stricter threshold.** Across all 1600 candidate fits (`diagnose_stages`, no early stop), no wrong
  fit passed. Wrong fits rejected for inliers had at most 20; correct accepts went down to 31–34.
- **The loss is mostly below 1000 m** (−150 of −195), so DSMAC at 3.2 m/px is the main suspect. On real frames it was chosen on
  tune and confirmed on test.
- The synthetic set is test-only, so nothing was tuned on it.

Coarse retrieval (kratos, test400, right tile within half a tile, current coarse stage):

| Stage | R@1 | R@4 | R@16 | R@32 | R@64 | R@128 |
|---|---|---|---|---|---|---|
| CAEVL cosine | 0.168 | 0.375 | 0.730 | 0.812 | 0.873 | 0.922 |
| + DSMAC il_16 (≥ 3.2 m/px) | 0.168 | 0.512 | 0.828 | 0.902 | 0.938 | 0.963 |
| **+ CFOG/RIFT rerank (all 128 scored)** | **0.780** | **0.870** | **0.935** | **0.950** | **0.963** | **0.963** |

R@1 by band: 0–300 m 0.818, 300–1000 m 0.900, 1000–2000 m 0.698, ≥ 2000 m 0.308.
- **0–300 m:** 12 of 88 frames never have the right tile in the pool.
- **Above 1000 m:** the tile is in the pool (98–100%) but often not first.

MixVPR (`mixvpr_all_scenes_vicregl.pt`, Akul) in the same coarse stage, query edges chosen on tune100: test400 R@1 0.772,
R@16 0.922, R@32 0.938, R@128 0.955. Against CAEVL, paired at R@1 it gained 17 frames and lost 20. That is level or
slightly below, so CAEVL stays (PR #8 comment).

## Latest results: Orin NX, 15 W, the harness, the 400 real test frames (27–28 Nov)

All runs: `team_kit/harness/evaluate.py`, full Cartosat-3 map (711,775 tiles), 0 wrong answers, 0 restarts. Each row
changes one thing from the row above. Runs are in the Orin's `~/xo/runs/<name>/`.

| Run | Change | Points | Accuracy | Mean / max s per frame | Memory peak |
|---|---|---|---|---|---|
| `new_real400` | DSMAC + Manjot's row-I weights, TOP_K 16, 27 s | 1804 | 0.451 | – / 29.5 | 14.2 GB |
| `eq_real400` | equal rerank weights (chosen on tune100), 29 s | 1852 | 0.463 | 17.2 / 29.5 | 14.5 GB |
| `fast16_real400` | faster rerank (integral-image RIFT, per-batch tiles), float16, supervisor | 1872 | 0.468 | 17.1 / 29.5 | 15.5 GB |
| `g32_real400` | DSMAC at ≥ 3.2 m/px | 1897 | 0.474 | 15.8 / 27.8 | 9.9 GB |
| `ls1280_real400` | matcher crops 1280 px | 1943 | 0.486 | 18.4 / 28.9 | 12.4 GB |
| `low500_real400` | 960 px crops below 500 m (current default) | **1974** | **0.493** | 18.0 / 29.5 | 12.3 GB |
| `rep_low500_real400` | the same configuration again (noise check) | **1955** | **0.489** | 18.0 / 28.9 | 12.6 GB |
| `low1000_real400` | 960 px crops below 1000 m instead (tune +8 on 25 frames) | 1936 | 0.484 | 17.3 / 29.5 | 12.3 GB |

Run-to-run noise: the default scored 1974 and then 1955 with nothing changed (3 frames answered differently, all below
1000 m; above 1000 m the two runs are identical). So a single run is good to about ±20 points, and the default sits at
about 1965. Against that:
- 1280 px crops (+46 over `g32`) and DSMAC at 3.2 m/px plus 1280 px crops together (+68 over `fast16`) are clearly real.
- Single steps of 20–30 points (fast rerank, DSMAC at 3.2 m/px alone, the 500 m cut-off) are at the edge of the noise.
  Each was chosen on tune data first.

`low500_real400` by altitude: 0–300 m 476 points (65% answered), 300–1000 m 1063 (81%), 1000–2000 m 397 (44%),
≥ 2000 m 38 (27%).

The same configuration as `fast16` on the 800 synthetic frames (PR #2; test only, never used for tuning) scored
6743 points, 0.843, 0 wrong. On the first 400 of those frames, the earlier code scored 2999 and this one 3303.

What was tried and dropped:
- **DSMAC off.** It loses 51 points on the Orin. The rerank only scored ~53 of its 128 tiles there, and DSMAC put the
  right tile among them. Offline, with all 128 scored, DSMAC looked like a tie.
- **TOP_K 32.** Same points as 16, but slower: the SP+LG pass over all candidates leaves XoFTR no time.
- **Row-I weights.** They lower R@1 on our split.
- **960 px crops up to 1000 m.** The tune gain was within noise, and it scored 1936 on test400.

Every setting was chosen on tune100 (or on the tune frames of an altitude band), then scored once on test400.

Stage latency and memory at RERANK_N 128 / TOP_K 64 (branch `latency-breakdown`, `scripts/latency/`, 40 frames):
- **Frame time:** 33.9 s median, 49.9 s p90. SP+LG on 64 candidates takes 19 s; the 64 crop renders take 3.7 s.
- **Memory:** peak 10.9 GB without XoFTR running.

Earlier, on kratos (not comparable with the Orin): old `xeon-optimize` defaults, 1877 points, 0.469, 0 wrong (commit
`c190222`, `scripts/diagnose_stages.py`).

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
| #2 `synthetic-thermal` | Synthetic thermal frame generator (test data only) | 6808abb |
| #3 `coarse-explore-sync` (Manjot) | Fusion sweep, DSMAC study, CAEVL study, synced to this branch | c44a15c |
| PR stack, in order: #4 `dsmac-port` → #6 `tokens-f16` → #7 `topk-32` | #4: DSMAC in serve, windowed render, deadlines, fast rerank, DSMAC ≥ 3.2 m/px, matcher crops 1280/960, and #5 `serve-supervisor` (merged into #4, a8e5886). #6: float16 tile descriptors. #7: `configs/` presets | open |
| Waiting | A fine-tuned SP+LG later replaces the zero-shot weights | |
| Skipped | `pipe`, `jetson-submission`, `tile-compression-bench`, `pipeline-monitor`, `drone-encoder-profiling`, `laabhanvi` (already in the base); `Blastoise`, `aandhiiz`, `thermalgen_branch` (old experiments, 5–8 Nov); `cre-sccloc` (folded into 3ef7cf0) | |

## Before serving with the defaults

1. `python3 submission/tools/query_mean.py DEV OUT/caevl_query_mean.json --encoder caevl --frames TUNE100.txt`, then copy it to `submission/code/sd/`.
2. Re-run `code/preprocess` with CAEVL.
3. To run the mid-term configuration: `RETRIEVAL_ENCODER=dinov3`, `RERANK=none`, `SD_MATCHER2=""`.
