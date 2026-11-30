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

## Reproduce

### 1. Inputs (not in git: competition data, derived data, weights)

| what | where | how |
|---|---|---|
| drone frames + metadata (ground truth `lat_gtruth`/`lon_gtruth`) | `refdata/drone/d1/` | competition data |
| Cartosat-3 PAN scenes (4 used, 42 GB) | `refdata/satellite/cartosat3_pan/` | competition data, see `../RESULTS_pokhran.md` |
| devset (100 tune / 400 test, offset priors, truth) | `../processed_data/devset/` | `../scripts/make_devset.py` (seeded) |
| tiles, pyramid, `sd_preprocess`, cls_L24 store, query cache | `../processed_data/` | `../scripts/build_tiles.py`, then `../scripts/run_gpu_chain.sh` (fit feats queries sdpre p0) |
| baseline candidates, 16 per frame | `../results/test/p0_cls/` | `../scripts/evaluate.py configs/p0_cls.json --split test` (part of `run_gpu_chain.sh`) |
| baseline candidates, 64 per frame | `results/coarse_k64/test/p0_cls/` | `make_coarse_k64.py` (checks ranks 1-16 equal the line above) |
| SP+LG weights | `../processed_data/models/splg/` | `./setup_weights.sh [--minima]` (sha256-checked) |
| XoFTR sources + `weights_xoftr_640.ckpt` | e.g. `../../submission/code/XoFTR`, `../../submission/models/xoftr/` | `../../submission/setup_assets.sh`; on the Jetson `~/sd_final2/{code/XoFTR,models/xoftr}` |

### 2. Laptop (repo `.venv`)

```bash
PY=../../.venv/bin/python
./setup_weights.sh --minima
$PY make_coarse_k64.py
$PY -m pytest tests -q
XO="--xoftr-src ../../submission/code/XoFTR --xoftr-ckpt ../../submission/models/xoftr/weights_xoftr_640.ckpt"
$PY bench.py $XO --allow-non-jetson --coarse-dir results/coarse_k64 --n-frames 3 --k-max-splg 8 --k-max-xoftr 4
$PY report.py results/laptop
```

### 3. Copy to the Jetson (once)

The mirror on `white` is `~/cre_timing/SocialDivine` (same layout as the repo; not a git checkout):

```bash
C=coarse-retrieval-explore; J=box@white.goose-salary.ts.net   # from the repo root
tar --exclude=__pycache__ --exclude="$C/fine_match_candidates/results/jetson*" -cf - \
    $C/cre $C/scripts $C/fine_match_candidates $C/processed_data/{devset,sd_preprocess,models/splg} \
    $C/results/test/p0_cls/{frames,candidates}.csv refdata/drone/d1 \
  | zstd -3 -T0 | ssh $J 'cd ~/cre_timing/SocialDivine && zstd -d | tar -xf -'
tar -cf - $C/processed_data/pyramid refdata/satellite/cartosat3_pan \
  | zstd -3 -T0 | ssh $J 'cd ~/cre_timing/SocialDivine && zstd -d | tar -xf -'   # ~44 GB, ~50 min
```

### 4. Orin NX (15 W, clocks not locked)

Environment used: JetPack R36.4.7, `~/uav_env` with Python 3.10.12, torch 2.8.0, OpenCV 4.11.0, numpy 1.26.4,
pandas 2.3.3, matplotlib 3.10.9, rasterio 1.4.4, yacs, einops. `bench.py` refuses to start unless `nvpmodel -q` says
15W and the GPU/CPU clock limits are unlocked, re-checks both before every frame, and logs `nvpmodel -q` and the GPU
clock per frame in `run_*.json`. Nothing else should use the GPU during the run.

```bash
cd ~/cre_timing/SocialDivine/coarse-retrieval-explore/fine_match_candidates
O=results/jetson_k64; mkdir -p $O
setsid nohup bash -c "~/uav_env/bin/python bench.py \
    --xoftr-src ~/sd_final2/code/XoFTR --xoftr-ckpt ~/sd_final2/models/xoftr/weights_xoftr_640.ckpt \
    --coarse-dir results/coarse_k64 --n-frames 30 --k-max-splg 64 --k-max-xoftr 40 --out-dir $O \
  && ~/uav_env/bin/python report.py $O" > $O.log 2>&1 < /dev/null &
```

About 75 min. Copy `results/jetson_k64/` back to the laptop; results are git-ignored, the summary goes in
`RESULTS.md`.

The 30 frames are the test split sorted by altitude, every n-th (deterministic). All crops of a frame are
rendered once and reused by every variant. The variant order rotates per frame, and each variant gets one
untimed warm-up. A frame with fewer candidates than K_max ran out of candidates in its search disc (high
altitude); like the serve, it stops there, and its T(K) stays flat. Only K above the measured K_max would be
extrapolated (`*` in the report).

## Files

- `make_coarse_k64.py`: baseline candidates with 64 per frame (evaluate.py, one constant changed)
- `bench.py`: the experiment, writes `results/<jetson|laptop>/pairs.csv` (one row per variant × frame × candidate) and `run_<time>.json`
- `report.py`: K tables and the plot
- `matchers.py`: `XoFTRMatcher` (copied from `submission/code/sd/models.py`) and `SPLGMatcher`
- `geometry.py`, `fmc_settings.py`: the serve's crop geometry, MAGSAC and constants (copied, source commit noted)
- `vendor/lightglue/`: cvg LightGlue + SuperPoint at commit 5a650c4, Apache-2.0. The changes are listed in its `__init__.py`.
  The SuperPoint weights carry MagicLeap's non-commercial research licence.

Reuses `cre.vendor.{query,mapsrc}` and the Jetson guard of `../scripts/jetson_timing.py`. Nothing is imported
from `submission/`.
