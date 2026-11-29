# fine_sweep: fine-retrieval benchmark

Question: given the coarse candidates of H_heldout, I_heldout and Oracle at k in {16, 32, 48, 64}, what do the
fine matchers (XoFTR, SP+LG, MINIMA-LG, STHN) do with them: right tile, position error in units of sigma, latency.
Zero-shot, shipped settings, test split only (320 frames).

## Run order (from `coarse-retrieval-explore/`)

```
fine_sweep/setup_weights.sh                      # STHN weights + code (pinned), LightGlue weights, XoFTR sha check
../.venv/bin/python fine_sweep/run.py --split test --fine xoftr,splg2048,splg4096,minimalg2048,minimalg4096,sthn
../.venv/bin/python fine_sweep/score.py --split test
```

`run.py` options: `--limit N`, `--frames id,...`, `--coarse H_heldout,I_heldout,oracle`, `--kmax 64`,
`--out fine_sweep/results`, `--device cuda`, `--render-threads 4` (0 = render inline), `--timing-sample N` (see Timing). On the laptop prefix with
`gpu-run`. Resumable: finished (matcher, frame) files are skipped. `--kmax` must stay 64 for Oracle@64 (smaller
values break `oracle_list_k`). Changing `--coarse` or `--kmax` for an `--out` that already has lists is refused
(cache rows are aligned to the union list).

Per frame the lists of all coarse methods are merged (dedupe within 1 m) into U positions. Every position is
matched once per matcher. Outer loop: matcher (one model in memory); inner: frame. The query
(`cre.vendor.query.prepare`) is prepared once per (matcher, frame).

## Matchers (`fine_matchers.py`, `sthn.py`)

| id | what | accept |
|---|---|---|
| xoftr | XoFTR 640 ckpt, fp16 autocast, coarse 0.3 / fine 0.1 | inliers >= 40 |
| splg2048, splg4096 | SuperPoint + LightGlue (cvg weights), adaptive, max keypoints | inliers >= 30 |
| minimalg2048, minimalg4096 | same with MINIMA LightGlue weights | inliers >= 30 |
| sthn | STHN two-stage, homography regressed directly, no RANSAC | no inlier threshold |
| uasthn | UASTHN (Xiao & Loianno, ICRA 2025): same geometry and checks as sthn plus CropTTA uncertainty (5 crops, shift 32, "random" shifts; upstream seeds `default_rng(0)` on every call, so deterministic) | no inlier threshold |

Crop geometry, MAGSAC (3 px, 10000 it, 0.9999, seed 0) and position follow `submission/code/sd/localise.py` (via
`fine_match_candidates/{geometry,fmc_settings}.py`): level g = tile_m/256, margin 0.5 tile,
g_m = max(q_gsd/1.5, max(wc, hc)/960), crop centred on the candidate; skipped if < 20 % valid. UAV nadir pixel through H
-> crop px -> east/north -> lat/lon. All matchers also need scale in [0.7, 1.4], |rotation| <= 30 deg, the UAV pixel
inside the crop and the estimate within 5500 m of the prior. STHN: query = largest centred square >= 97 % valid at
256 px, map = 3x wider square at 1536 px; `n_matches = inliers = 0`, `conf = NaN`, `t_feat = t_ransac = 0`.
The STHN repo imports wandb/h5py/sklearn at module level (training only); `sthn.py` stubs them if absent.

Paths (env, laptop defaults): `SD_XOFTR_REPO`, `SD_XOFTR_CKPT`, `SPLG_DIR`, `STHN_WEIGHTS` (`refdata/models/sthn`),
`STHN_REPO` (`refdata/third_party/STHN`).

## Cache file `results/<split>/cache/<matcher>/<frame_id>.npz`

Arrays of length U: `n_matches inliers accepted fail scale rot_deg est_lat est_lon conf t_render_ms t_feat_ms
t_match_ms t_ransac_ms t_total_ms`; scalars `t_query_ms matcher machine`. `conf` = inliers (NaN for sthn);
`est_*` = estimated UAV nadir (NaN if no homography). Timings are per candidate, CUDA-synchronised;
`t_render_ms` is measured in the render worker (inflated by contention when `--render-threads` > 0),
`t_total_ms` = render + wall time of match + RANSAC. The first frame of each matcher starts with one untimed
warm-up match.

### Fail codes (`fail`)

- 0 accepted
- -1 crop skipped (render missed the map or < 20 % valid)
- -2 no homography (< 8 matches after mask filtering, or degenerate / MAGSAC failed)
- -3 matcher exception
- > 0 bitmask of failed checks: 1 inliers, 2 scale, 4 rotation, 8 UAV pixel outside the crop, 16 estimate > 5500 m from the prior

### uasthn extras

Extra cache arrays (NaN where skipped), only for `uasthn`: `unc_px_mean`, `unc_px_max` (mean / max over the 8
per-corner std values, in 1536-scale satellite px), `unc_m_mean`, `unc_m_max` (x g_s, metres). `conf = -unc_m_mean`
(higher = more certain), so `max_inliers` becomes "lowest uncertainty". The homography is that of the unshifted
prediction. `--split tune` works for run.py (lists from `candidates` for split tune), e.g. to pick an
uncertainty threshold. STHN and UASTHN both ship `local_pipeline/{utils,corr,...}`; `sthn.py` clears the other
repo's modules before importing, so both can run in one process. Pins: STHN `0b44a843...`, UASTHN `80ab6b5c...`.

## Timing

Two runs, one cache layout (`<out>/<split>/cache/<matcher>/<fid>.npz`):
- Main run (`results/`, `--render-threads 4`): accuracy. Its render times are inflated by worker contention; do not
  quote them.
- Timing run: `run.py --split test --timing-sample 20 --render-threads 0 --out fine_sweep/results_timing`
  (20 frames, seeded `default_rng(0)` choice from the sorted frame ids; `--timing-sample` refuses threads > 0).
  Latency tables are read from this directory.
- `matcher_ms = t_feat + t_match + t_ransac` (CUDA-synchronised, per candidate) is the Jetson-comparable latency.
  `render_ms` is reported separately (inline run only; the Jetson render cost differs). `t_total_ms` = render +
  wall time of match + RANSAC as measured.

CUDA out-of-memory is not recorded as a fail code: the frame is logged FAILED, left uncached, and a resume retries
it. Frames with `fail == -3` candidates log their count and the first error; XoFTR logs its non-finite match count.

## Live single-query run (`live.py`)

One frame through the sweep's own code path, every setting changeable; the notebook `fusion_sweep/outliers.ipynb`
section 6 is a thin wrapper over it. Laptop (prefix `gpu-run`; set `CRE_DRONE`, `CRE_SAT`):

```
gpu-run ../.venv/bin/python fine_sweep/live.py 0365c378 [--split test|tune] [--matcher minimalg2048] [--coarse I_heldout] [--k 32] \
        [--set max_kp=4096 --set adaptive=false --set filter_threshold=0.01] [--csv table.csv]
```
```python
from fine_sweep import live
res = live.run_query("0365c378", split="test", matcher="minimalg2048", coarse="I_heldout", k=32, max_kp=4096)  # LiveResult
res.table; res.answers; res.timings; res.query; res.crops[i]   # per-candidate table, answers per rule, drawing data
live.compare_with_cache(res)                                     # live vs the sweep cache, row by row
```
Recomputed: query, coarse list (the frozen fusion row re-evaluated on the pool scores, so `fusion_kind / fusion_N /
fusion_weights / fusion_members` can change; **the CAEVL / DINO / CFOG / RIFT scores are read from
`fusion_sweep/results/<split>/candidates.csv`**, not recomputed), crop rendering (`s4_512`), matching, MAGSAC,
acceptance, answer rules, error / points. Overrides (default = sweep): `max_kp, detection_threshold, adaptive,
depth_confidence, width_confidence, filter_threshold, min_inliers, ransac_px, ransac_iters, ransac_confidence,
valid_margin, scale_range, max_rot, prior_m, crop_margin, match_upsample, long_side, min_crop_valid, render_impl, crops,
device, warm, fusion_*`, paths (`processed_dir, drone_dir, sat_dir, fusion_root, results_root`). They are patched in for the
call and restored; models are cached per process (SuperPoint / LightGlue settings are runtime attributes, so no reload).
Per-candidate table: rank, union row, distance to truth in tiles, hit, query / crop keypoints, raw LightGlue matches,
matches after the mask filter, inliers, ratio, mean match score, LightGlue layers, accepted, fail code + reason, scale,
rotation, estimate, error (m, sigma), points, chosen by each rule. Supported matchers: `xoftr, splg*, minimalg*`.

Parity with the H100 cache (default settings): see the numbers in the report of the commit that added it; summary: the
laptop GPU gives the same verdicts but not always the same match counts (fp16 SuperPoint / LightGlue differ between GPUs;
`n_matches` differs in 10-17 % (MINIMA-LG) and ~30-60 % (SP+LG) of the candidates, inliers in 3-9 % / 7-22 %, accepted in
~1 % / 0 %). `live.py` is deterministic on one machine and equals `diag_keypoints.py` bit for bit.
The cache of runs made after this feature also stores `n_kp0, n_kp1, n_raw, lg_layers` per candidate (older caches lack
them; readers tolerate that). `diag_keypoints.py` (keypoint / LightGlue / mask / RANSAC stage statistics, with
no-pruning and low-threshold variants) writes `results/<split>/kpstats*`; its laptop run covers only part of the test frames.

## Reading the STHN rows

STHN has no confidence score and almost always returns a homography that passes the geometric checks, so its answer
is the first non-skipped candidate in coarse order: its correct-tile rate is about the coarse R@1, not a verdict on
STHN's matching. Error percentiles (err_sigma, err_m) are over answered frames only.

## Logs

`results/<split>/logs/run_<matcher>.log` (every 10 frames: s/frame, cand/s, accepted, GPU util, RSS) and
`run_<matcher>.done` after a full run.

## Scoring outputs (`score.py`; see its docstring for the exact columns)

- `results/<split>/pairs.csv` per frame x matcher x candidate row, `results/<split>/frames.csv` per frame and
  (coarse, k, matcher, rule) answer. Local only.
- `results/fine_results.csv`: one row per coarse method x k x matcher x answer rule (max_inliers, first_accepted);
  the only committed file.

## Definitions

- sigma = hypot(8, 3 * GSD), GSD = max(alt, 100) / cam_fx.
- Points: <= 1 sigma +10, <= 2 sigma +6, <= 4 sigma +3, <= 8 sigma 0, > 8 sigma -20, no answer 0 (inclusive bounds).
- Error: WGS84 geodesic distance from the estimated UAV nadir to (lat_gt, lon_gt).
- Correct tile: the chosen candidate lies within tile_m/2 of the true footprint centre.
- Answer rules: max_inliers (accepted candidate with most inliers, ties to earlier coarse rank) and first_accepted
  (coarse order). STHN has no confidence, so both coincide.

## Hardening runs (clustered crops, tune runs)

`run.py --crops cluster` groups union candidates (greedy, union order, cluster centre = mean position) while every
member stays within 12.5 % of the crop side of the centre (`CLUSTER_CAP = 1.25`: the footprint covering all members
<= 1.25x the single side), renders ONE single-size crop at the centre (same size and GSD as a single crop), matches it
once and copies the result to every member row. Grown crops (up to 2x the side at the same GSD) were tried first and
break LightGlue: the extra map content adds distractor keypoints and dilutes the keypoint budget, so truth inliers
fell from ~100 to 0-13 (laptop, 7 test frames, minimalg2048). Cache tag `<matcher>_cl` (`results/<split>/cache/minimalg2048_cl/`),
extra arrays `cluster` (id per row) and `t_cluster_ms`; `t_*` arrays are the cluster time divided by its member count.
`lists/` stay the plain union. Keypoint matchers only. Job `harden` (session `fine_harden`; steps `fine_tune_kp`,
`fine_cluster` in `kratos_run.sh`) runs minimalg2048 / splg2048 on tune (single crops) and with clustered crops on tune and test.
