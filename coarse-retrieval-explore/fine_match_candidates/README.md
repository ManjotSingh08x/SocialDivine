# fine_match_candidates: SP+LightGlue vs XoFTR latency → how many candidates

**Timing only, not accuracy.** Today's serve runs XoFTR fp16 on the top 16 `p0_cls` candidates (centred DINOv3
CLS). This measures what SuperPoint+LightGlue costs per candidate on the same candidates and crops. From that it
derives how many candidates SP+LG can try:

- **K_equal**: the largest K with `T_splg(K) ≤ T_xoftr(16)`, so the per-frame cost matches today's.
- **K_deadline**: the largest K with `coarse + T_splg(K) ≤ 24 s` (the serve's `DEADLINE_S`).

`T(K)` is the worst-case fine stage for K candidates: query prep, then for each candidate the satellite render,
features, match, and mask filter + MAGSAC. No early exit on a strong match. It is summarised at the median, p90
and max frame.

## Variants

| name | what |
|---|---|
| `xoftr_fp16` | baseline: shipped XoFTR, autocast fp16, one candidate at a time |
| `splg_{1024,2048,4096}_{adapt,noadapt}_cache` | SuperPoint keypoint cap × LightGlue adaptive depth/width on (0.95/0.99) or off (worst case); query features computed once per frame |
| `splg_2048_adapt_nocache` | query SuperPoint re-run for every candidate (plain pairwise matcher) |
| `splg_2048_adapt_cache_b{4,8}` | SuperPoint over 4/8 crops per call (LightGlue still per pair) |

SP+LG uses the stock cvg weights by default; `--splg-weights minima` uses MINIMA's LightGlue. The architecture is
the same, so the latency is too. Keypoints on invalid (no-data) pixels are dropped before LightGlue.

## Run

From this folder, with the repo `.venv` on the laptop:

```bash
PY=../../.venv/bin/python
./setup_weights.sh [--minima]                 # once, needs network -> ../processed_data/models/splg/
$PY -m pytest tests -q
XO="--xoftr-src ../../submission/code/XoFTR --xoftr-ckpt ../../submission/models/xoftr/weights_xoftr_640.ckpt"
$PY bench.py $XO --allow-non-jetson --n-frames 3 --k-max-splg 8 --k-max-xoftr 4     # laptop dry run
$PY report.py results/laptop
```

Jetson: the 15 W mode and unlocked clocks are checked, otherwise it refuses. Needs `processed_data/{devset,
sd_preprocess,pyramid,models/splg}`, `results/test/p0_cls/`, `refdata/{drone/d1,satellite/cartosat3_pan}` and
the XoFTR sources and checkpoint.

```bash
python bench.py $XO --n-frames 30            # all variants; resumable; about 1-1.5 h
python report.py results/jetson               # report.md, k_summary.json, latency_vs_k.png
```

Frames are spread over altitude, since crop size and keypoint load vary with it. All crops of a frame are
rendered once and every variant reuses them. The variant order rotates per frame, and each variant gets one
untimed warm-up. XoFTR is measured up to 24 candidates and SP+LG up to 64. Beyond that, the report
extrapolates at the frame's mean per-candidate cost and marks the value with `*`.

## Files

- `bench.py`: the experiment, writes `results/<jetson|laptop>/pairs.csv` (one row per variant × frame × candidate) and `run_<time>.json`
- `report.py`: K tables and the plot
- `matchers.py`: `XoFTRMatcher` (copied from `submission/code/sd/models.py`) and `SPLGMatcher`
- `geometry.py`, `fmc_settings.py`: the serve's crop geometry, MAGSAC and constants (copied, source commit noted)
- `vendor/lightglue/`: cvg LightGlue + SuperPoint at commit 5a650c4, Apache-2.0. The changes are listed in its `__init__.py`.
  The SuperPoint weights carry MagicLeap's non-commercial research licence.

Reuses `cre.vendor.{query,mapsrc}` and the Jetson guard of `../scripts/jetson_timing.py`. Nothing is imported
from `submission/`.
