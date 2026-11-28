# fusion_sweep: CFOG / RIFT rerank over the c2 / c0 pools

Names and splits: see [../EXPERIMENTS.md](../EXPERIMENTS.md). Run from `coarse-retrieval-explore/` (or via `kratos_run.sh`).

## Order of commands

1. `python scripts/make_devset.py --materialise` (separate tune180 / test320 folders)
2. `python fusion_sweep/match.py --split tune|test --backend gpu --workers 20` writes `results/<split>/candidates.csv`, `frames_meta.csv`, `match_resources.json`, `gpu_util.csv`, caches `match/`, logs.
3. `python fusion_sweep/ensemble.py --split tune --select` scores every variant on tune only and freezes one per row and W.
4. `python fusion_sweep/ensemble.py --split test --frozen` applies the frozen choices to test, once.
5. `python fusion_sweep/report.py` writes `RESULTS.md` in this folder (the tracked write-up; raw CSVs under `results/` are git-ignored).

Tests: `python -m pytest fusion_sweep/tests -q`.

## Files

- `frozen/<row>_<W>.json` (tracked): row, W, pool, members, cfog_form (peak or z), kind (none, single, rrf, z, zw), N, weights, variant, tune R@k, name. `frozen/variants_fit.json`: every variant with its tune-fitted weights (lets test score all variants without reading tune data).
- `results/tune/variants.csv`: row, W, variant, pool, members, cfog_form, kind, N, weights, R@1..R@128 (R@k = first hit within k, no hit = miss), median_rank, R16_<band>, selected (1 = frozen choice).
- `results/test/ablation.csv`: row, W, name, pool, members, kind, N, weights, n_frames, R@1..R@128, median_rank, upper_bound (any hit in pool), refined_R@1 (report only: top-1 refined by the single matcher's shift lands within half a tile), R16_<band>, R32_<band>.
- `results/test/frames.csv`: one row per test frame: frame_id, band, alt, prior_offset_m, true_in_pool_<pool> (from frames_meta), first_hit_<row>_<W> (empty = not in the pool).
- `results/test/rows/<row>_<W>/frames.csv` (a directory per row, usable by scripts/compare.py):  frame_id, band, alt, first_hit_rank, hit_at_1..hit_at_128.
- `results/test/variants_all.csv`: every variant on test, column selection_split = "tune-only; informational (not used for selection)".
- `results/test/timings.csv`: row, W, name, N, rerank_ms_p50, rerank_ms_p90 (kratos GPU path: CFOG and RIFT phase congruency on the GPU, amortised per candidate; RIFT matching and render on one CPU core; not the Orin; per frame: query features + sum over the top N of render + used matchers; true one-core CPU reference numbers are in parity.csv), rerank_ms_parallel6_p50 (only the CPU part, render + RIFT, divided by 6; CFOG GPU time not divided), query_ms_p50, render_ms_med, cfog_ms_med, rift_ms_med.
- `results/<split>/candidates.csv` (git-ignored, large): frame_id, split, band, alt, pool, pool_rank, e, n (offset from prior, m), hit, cfog_peak, cfog_z, cfog_dx/dy, cfog_err_m, rift_inliers, rift_matches, rift_dx/dy, rift_err_m, t_render_ms, t_cfog_ms, t_rift_ms.
- `results/parity.csv`: CPU reference vs GPU port parity and speed (from the matcher benchmark).
