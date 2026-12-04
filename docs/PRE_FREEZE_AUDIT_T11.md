# Pre-Freeze Code Audit Report — SocialDivine End-Term (`T11` Default)

- **Audit date:** 2026-12-04
- **Base commit audited:** `bd33d04` (`T11-improvements`) vs `5c3b795` (`origin/main`)
- **Scope:** Full line-by-line review of every active preprocessing, inference, packaging, container, and compliance file in `submission/`, `endterm/`, and `map_processing/` ahead of end-term code freeze for blind unseen-map (up to 10,000 km²) and unseen-drone evaluation on Jetson Orin NX 16 GB (15 W, 30 s per-image hard limit) and GPU server.
- **Outcome:** All **3 real code defects** and **all stale `legacy_final` / `XoFTR` / `p67` default references** found during the audit have been fixed and verified with unit/regression tests. Remaining actions are operational only (merge to `main` and run the Docker end-to-end verification on both target hosts).

---

## 1. Active Frozen Default Pipeline (`FINE_SCHEDULE = "t11"`)

```
Raw Satellite Map + DEM(s)
   │
   ▼  code/preprocess (sd/build.py -> sd/map_proc/)
   ├── Stage 0: Auto-discover satellite rasters (newest-first) & DEM tiles -> dem/
   ├── Stage 1: Parallel lossless tiled 256×256 DEFLATE copy -> map/
   ├── Stage 2: Parallel 2-step uint8 overview pyramids (d4..d256) -> pyramid/
   ├── Stage 3: Spatial-blocked tile render + multi-GPU CAEVL embed (auto-picks
   │            <artefacts>/models/caevl.pt if present) -> pre-centred mmap tokens.npy
   │            + index.json (with builder.weights_sha256)
   └── Stage 4: Automated lossless copy, pyramid, DEM, and token verification

Per-Frame Inference (code/run <ref> <input> <output>, 29.5 s hard / 29.8 s supervisor backstop)
   │
   ├── 1. Query Prep (sd/query.py): undistort, 2–98% stretch, near-horizon ray clip, north-up warp
   ├── 2. Coarse Retrieval (sd/localise.py + sd/dsmac.py + sd/rerank.py):
   │        CAEVL centred cosine (mmap) -> NMS -> DSMAC il_16 (GPU OOM 1.5× retry) ->
   │        CFOG + RIFT GPU rerank -> top 28 candidates (TOP_K = 24, tail up to 28)
   ├── 3. Fine Stage T11 (sd/ttiers.py + sd/disklg/, DISK epipolar + LightGlue p100, ZERO XoFTR):
   │        ├── Stage 1 (ranks 1..24, 1.0× raw) ──► Pass-1 PnP ──► 3D Veto (Sat-on-DEM 1.5×,
   │        │       yaw-only init on compass storms, 4×4 grid occ >= 0.25) ──► 2.0× Polish ──► MATCH
   │        ├── Stage 1 B_INSIDE zero-cost check (ratio >= 1.5) ──► 3D Veto + Polish ──► MATCH
   │        ├── [if <10 s left -> switch to T11_FAST (keeps all A6 guards, skips quads)]
   │        ├── Stage 2a (0.65× blur reuse: ff_clahe top 10, raw top 4) ──► Double-Lock Verify ──► MATCH
   │        ├── Stage 2b (tail ranks 25..28, never repeats Stage-1 ranks) ──► Double-Lock Verify ──► MATCH
   │        └── Stage 2c/2d (only if footprint width >= 1250 m): 4-corner shifted quads via
   │                1× single-pass Big-Patch DISK + B=4 zero-padding LightGlue ──► Double-Lock ──► MATCH
   └── 4. Post-Frame Cleanup (sd/hostmem.py): drop GeoTIFF page cache, evict mmap cache if
            MemAvailable < 5 GiB, release torch CUDA cache if > 2 GiB
```

---

## 2. Issues Found in Code & Fixes Applied

| # | Severity | Component | Defect Found on `bd33d04` | Fix Applied |
|---|---|---|---|---|
| **1** | **High** | `sd/build.py`, `sd/map_proc/embed.py`, `map_processing/embed.py`, `sd/localise.py` | **Post-freeze fine-tuning mismatch:** Inference (`localise.py`) auto-loaded `<artefacts>/models/caevl.pt`, but `build.py` ignored it and embedded the map using the old baked `/opt/sd/models/caevl/caevl.pt`. Neither `index.json["builder"]` nor `_tmp_embed` resume signatures recorded `weights_sha256`, allowing silent map-vs-query embedding mismatch. | `_encoder_args_from_settings(out_dir)` now prefers `<out_dir>/models/<encoder>.pt`. `build.py` writes `builder.weights_sha256` to `index.json`, `embed.py` includes `weights_sha256` in `run_sig`, and `localise.py` enforces exact SHA-256 agreement at startup. |
| **2** | **Medium-High** | `sd/settings.py`, `sd/ttiers.py`, `tests/test_ttiers.py` | **`T_FAST_TIER = "t9"` stripped blind-hardening guards & repeated Stage-1 ranks:** Falling back to frozen `t9` under time pressure (`<14 s` after coarse or `<10 s` after Stage 1) disabled `s1_veto_min_grid_occ=0.25`, `s1_b_inside_min_ratio=1.5`, split `verify_max_yaw_deg=25°`, `pnp_max_shift_rel_alt=0.25`, and `ops_budget_enabled=False`. Worse, after `T11` finished 24 Stage-1 ranks, switching to `t9` (`s1_k=16, s2b_k_tail_max=20`) caused Stage 2b to re-run ranks `16..19`. | Added `T_TIERS["t11_fast"]` (identical to `t11` with every `A1–A6c` guard intact, but `s1_k=16, s2b_k_tail_max=20, s2c/s2d=False`), set `T_FAST_TIER = "t11_fast"`, and started Stage 2b at `max(cfg.s1_k, len(s1_outs))` so already-checked Stage-1 ranks are never repeated. |
| **3** | **Low-Medium** | `sd/map_proc/raster_ops.py`, `map_processing/raster_ops.py` | **Unbounded rasterio FDs during preprocessing:** Unlike inference (`sd/mapsrc.py` with `_DatasetLRU(max_open=32)`), `map_proc/raster_ops.py` opened every GeoTIFF eagerly in `MapSource.__init__`. A 10,000 km² tiled mosaic of >900 scenes could hit Docker's default `ulimit -n = 1024` (`EMFILE`). | Ported the bounded `_DatasetLRU(max_open=32)` lazy handle pattern into both `submission/code/sd/map_proc/raster_ops.py` and `map_processing/raster_ops.py` (kept byte-identical). |
| **4** | **Medium** | `endterm/make_package.sh`, `endterm/container_*/Dockerfile`, `endterm/e2e/remote.sh`, `endterm/e2e/hosts.example.env`, `submission/build_image.sh` | **Legacy `legacy_final` / `XoFTR` / `p67` still wired as default/required:** `make_package.sh` and both Dockerfiles required `submission/code/XoFTR/src`, `weights_xoftr_640.ckpt`, and `lg_disk_epipolar_v1_p67.pt` (~250 MB × 3 copies unused by `T11`) and did not smoke-test `scipy` or `sd.ttiers`. `submission/build_image.sh` crashed on `MATCHER2="disk_lg"` by calling `MinimaMatcher("disk_lg")`. | Switched all packaging, Dockerfile build checks, `remote.sh`, and `build_image.sh` cleanly to default `T11` (`caevl.pt`, `epipolar-save.pth`, `lg_disk_epipolar_v1_p100.pt`, fallback DEM; `XoFTR`/`MINIMA` excluded from end-term package). Both Dockerfiles now verify `scipy`, `sd.ttiers`, `sd.disklg`, `FINE_SCHEDULE == "t11"`, `T_FAST_TIER == "t11_fast"`, and all required weights at build time. |
| **5** | **Medium** | `submission/DECLARATIONS.md`, `endterm/container_jetson/README.md`, `endterm/preprocessing/README.md`, `submission/requirements.txt`, module docstrings | **Stale compliance & documentation:** `DECLARATIONS.md` still declared `legacy_final` (`p67` + `XoFTR` + Pokhran-only `PNP_DEM_BBOX`) as shipped default and listed `p100` & `scipy` as optional-only. | Updated `DECLARATIONS.md` so Section 1 ships only the 4 `T11` files (`p100`, `scipy==1.13.1`, multi-tile `index["dem"]`, zero calibration), moved `p67` and `XoFTR` to Section 4 (not shipped), and updated READMEs, `requirements.txt`, and docstrings. |

*Table explanation:* Lists every code, packaging, and documentation defect discovered during the line-by-line pre-freeze audit of commit `bd33d04`, ordered by severity. **Component** identifies the exact affected modules; **Defect Found** explains how each issue could fail or mislead during blind evaluation or packaging; **Fix Applied** documents the implemented remediation.

---

## 3. Verified Baseline Invariants & Hardware-Agnosticism Check

| Check | Verification Method | Result |
|---|---|---|
| **Zero Pokhran drone/site calibration in `T11` & `T11_FAST`** | Inspected `submission/code/sd/settings.py` + unit tests | `boresight_pitch_deg = 0.0`, `boresight_roll_deg = 0.0`, `focal_scale = 1.0`, `takeoff_dem_m = None`, `T_DEM_BBOX = None`. |
| **Camera-FOV-invariant gating & resolution scaling** | Inspected `sd/ttiers.py` & `sd/render_compare_pnp.py` | Rung 4/5 gated by physical ground footprint width `W_fp >= 1250 m`; Pass-2 render capped (`960 / 1152 px`) with pixel-scaled PnP tolerances (`s_cam = max(1, max(W,H)/320)`). |
| **Zero `overrides.json` / hardcoded host paths / debuggers** | `find` + `grep` across `submission/` and `endterm/` | 0 `overrides.json`, 0 personal paths (`/home/manjot`, `/home/box`, `vineet51005`), 0 `pdb`/`breakpoint()` calls. |
| **10,000 km² Jetson 16 GB RAM safety** | Inspected `sd/settings.py`, `sd/localise.py`, `sd/mapsrc.py`, `sd/hostmem.py` | `PYRAMID_IN_RAM = False`, `tokens_centred` zero-RAM mmap, `MAP_PAGECACHE_DROP = True`, `MMAP_PAGECACHE_DROP_AVAIL_MB = 5120`, `MAP_MAX_OPEN_FILES = 32`, `CUDA_EMPTY_CACHE_MB = 2048`, direct integer DISK descriptor gather (eliminates 848 MB `desc.float()` spike). |
| **Blank-frame / zero-keypoint LightGlue safety** | Direct Python test on `sd/disklg/lightglue.py` | Verified `B=1` and `B=4` return empty match tensors cleanly at `nq=0`, `nq=2`, and `ns=0`. |
| **Deadline, crash isolation & zero cross-frame leakage** | Inspected `sd/endterm.py`, `sd/serve.py`, `sd/supervisor.py` | `DEADLINE_S = 29.0 s`, `HARD_DEADLINE_S = 29.5 s`, `BACKSTOP_S = 29.8 s`, ground-truth columns stripped before worker, worker auto-restarts on fatal CUDA error/hang, no cross-frame state persisted. |
| **Frozen `T8` / `T9` / `T10` manifest parity** | `submission/tests/test_ttiers.py` | All 600 randomized scheduling parity checks and exact manifest SHA-256 / config assertions pass unchanged. |

*Table explanation:* Summarizes the core unseen-map, unseen-hardware, memory, and contract invariants verified directly from code. Every check maps to a concrete requirement of the blind end-term evaluation harness.

---

## 4. Benchmark Summary (Verified on Final `T11` Logic)

| Benchmark | Pipeline (`CAEVL` default) | Total Points | Availability | Wrong | Latency / Memory |
|---|---|---:|---:|---:|---|
| **4-seed `test400` (1,600 frames, `vitallab2`)** | **`T11` Fixed (`K=24, s2a=10, Config I`)** | **`3,326.2 / 4,000`** (`s42=3304, s101=3340, s202=3322, s303=3339`) | **`91.31%`** | **`0`** | Beats `T9 K=16` (`3,267.0 / 4,000`) by **`+59.2 pts / 4,000`** on 4/4 seeds & every altitude band |
| **`syn800` (800 frames, clean uncalibrated IMU)** | **`T11` Fixed (`CAEVL`)** | **`7,735 / 8,000`** | **`97.4%`** | **`0`** | `0.184σ` median error; beats both `T9` (`7,725`) and Pokhran-calibrated `T10` (`7,692`) |
| **Jetson Orin NX 15 W (`rand42_tune100`, solo)** | **`T11` (`K=24, s2a=10, Config I`, pre-yaw-only)** | **`873 / 1,000`** (`8.730 / 10`) | **`94.0%`** | **`0`** | **`7.66 s` mean / `20.28 s` max**, `7,868 MiB` peak RSS (`7,767 MiB` min free), `0` OOM/NvMap/swap |

*Table explanation:* Headline accuracy and hardware performance of the frozen default `T11` (`CAEVL`) configuration compared against `T9` (`K=16`). **Total Points** is out of `4,000` (per 400-frame seed average) for `test400`, `8,000` for `syn800`, and `1,000` for `rand42_tune100`; **Wrong** is the count of `-20`-point false answers (`0` across all runs).

---

## 5. Automated Verification Results (Post-Fix)

- **Python bytecode compilation (`compileall`):** `submission/code/sd` and `map_processing` — clean (exit 0).
- **Shell syntax checks (`bash -n`):** `endterm/make_package.sh`, `endterm/e2e/remote.sh`, `submission/build_image.sh` — clean (exit 0).
- **Module parity check (`diff -q`):** `submission/code/sd/map_proc/raster_ops.py` and `map_processing/raster_ops.py` — byte-identical.
- **Full repository `pytest` suite (`submission/tests/`, `experiments/tests/`, `map_processing/test_map_processing.py`, `endterm/e2e/test_score.py`):** **189 passed, 19 skipped, 0 failed** (including 3 new regression tests covering `build.py` artefacts-bundled weights + `weights_sha256` enforcement, `t11_fast` guard preservation + `s2b` duplicate-rank prevention, and `map_proc` `_DatasetLRU` handle cap).

---

## 6. Remaining Operational Steps Before Freeze Tag

1. **Commit fixes & merge `T11-improvements` → `main`:** Review `git diff`, commit these audit fixes, and merge into `main`.
2. **End-to-end Docker verification on both hosts:** Run `endterm/e2e/run.sh --preprocess kratos` and `endterm/e2e/run.sh jetson` from the merged `main` commit to verify:
   - `endterm/make_package.sh` produces a clean symlink-free package with `MANIFEST.sha256` (~750 MB leaner without `XoFTR`/`p67`).
   - Both `container_jetson` (Orin NX 15 W) and `container_gpu` images build cleanly and pass their build-time `T11` + `scipy` smoke checks and container `pytest` suite.
   - `preprocessing/run_preprocessing.sh` builds valid artefacts and `code/run /ref /input /output/results.csv` completes with `0` errors and `0` frames over `30 s` on post-fix `T11`.
3. **Assemble final deliverable:** Pass final report PDF and presentation PDF to `endterm/make_package.sh <out_dir> <models_dir> <report.pdf> <presentation.pdf>`.
