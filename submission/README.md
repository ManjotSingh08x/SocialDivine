# SocialDivine Submission (Team Kit Layout — End-Term)

End-term UAV thermal-to-satellite localization pipeline wired into the kit contract (`interface/SPEC.md` v3).

## Architecture Overview

```
code/preprocess (offline on GPU server, once per region)
  Raw satellite map + optional DEM tiles (/data/map, models/dem/)
    ├── Lossless tiled DEFLATE map copy + multi-tile DEM discovery (index.json["dem"])
    ├── 2-step hierarchical uint8 overview pyramids (d4..d256)
    └── 256×256 tile renders across multi-altitude GSD levels -> CAEVL embeddings
        (pre-centred & L2-normalised float16 tokens.npy + level_slices + tiles.npy)

code/run serve (online per frame, Jetson Orin NX 15W or x86 GPU, <= 30 s/frame)
  supervisor.py ──▶ serve.py (HARD_DEADLINE_S=29.5s, BACKSTOP_S=29.8s, CUDA restart safety)
                      │
                      ├── 1. Query Prep (sd/query.py): undistort + NED north-up projection
                      ├── 2. Coarse Retrieval (sd/localise.py, sd/dsmac.py, sd/rerank.py):
                      │      Centred CAEVL cosine + NMS ─▶ DSMAC orientation correlation ─▶
                      │      Exact GPU CFOG/RIFT rerank (5 prebuilt sm_87 CUDA kernels on Orin)
                      ├── 3. Fine Cascade & 3D Verification (default: FINE_SCHEDULE = "t11"):
                      │      DISK ("epipolar") + retrained 9-layer LightGlue (p100)
                      │      Stage 1 (K=24) ─▶ B_INSIDE ─▶ Stage 2a (0.65× FF/CLAHE + raw)
                      │      ─▶ Stage 2b (tail ranks) ─▶ Footprint-gated Stage 2c/2d 4-corner quads
                      │      ─▶ [Optional T12 Stage 2e: orientation alignment + Double-Lock]
                      │      Every accepted match ─▶ Sat-on-DEM projection + 2-step Huber MAP-PnP
                      └── 4. Post-Frame Memory Policy (sd/hostmem.py):
                             madvise(MADV_DONTNEED) + posix_fadvise + CUDA cache trim + RLIMIT_NOFILE
```

## Key Modules (`code/sd/`)

| File / Package | Role |
| :--- | :--- |
| `code/sd/settings.py` | Frozen defaults (`FINE_SCHEDULE = "t11"`), modular `T8`–`T12` presets, `T_BLOCK_OVERRIDES`, per-kernel `KERNELS` flags, and `SD_OVERRIDES` JSON loader. |
| `code/sd/map_proc/` | Standalone parallel map preprocessor: lossless DEFLATE copy, 2-step uint8 pyramid builder, DEM auto-discovery, pre-centred CAEVL tile embedding (`code/preprocess`). |
| `code/sd/mapsrc.py` | Metric north-up satellite renderer with bounded GeoTIFF (`_DatasetLRU`) and memmap pyramid (`_PyramidLRU`) caches plus bit-identical GPU `render_window` path. |
| `code/sd/query.py` | In-memory thermal frame reader, undistortion, NaN-safe normalization, and NED north-up projection. |
| `code/sd/caevl.py`, `code/sd/centring.py` | CAEVL edge-map retrieval encoder and query/satellite descriptor centring (`code/sd/caevl_query_mean.json`). |
| `code/sd/dsmac.py`, `code/sd/rerank.py`, `code/sd/handcrafted.py` | DSMAC gradient-orientation correlation and GPU-accelerated CFOG/RIFT coarse reranking. |
| `code/sd/disklg/` | Vendored Kornia DISK + LightGlue matcher with single-pass big-patch quad extraction and batched `B=4` matching. |
| `code/sd/ttiers.py`, `code/sd/t12_ops.py` | Hardened `T11+` fine cascade, modular `T12` blocks (B1 border erosion, B2 orientation sweep, B3 flat-field cache, B4 flyable-DEM datum correction, B6 Stage 2e orientation-to-Double-Lock, optional B7 patch polish), and wall-clock/ops budgets. |
| `code/sd/render_compare_pnp.py`, `code/sd/dem.py`, `code/sd/pnp_pose.py` | Multi-tile DEM sampler (`MultiDemSampler`, WGS84 + projected CRSs, automatic flat-ground fallback), satellite-on-DEM perspective renderer, and 2-step spatially stratified Huber MAP-PnP (`scipy.optimize.least_squares`). |
| `code/sd/kernels/` | Prebuilt `sm_87` Jetson CUDA/C++ extensions (`lib/_sdk_sm87.so`, `BUILD.json` SHA-256 provenance) with automatic bit-identical Python/PyTorch fallback on non-`sm_87` GPUs or CPU. |
| `code/sd/supervisor.py`, `code/sd/serve.py`, `code/sd/hostmem.py` | Crash/hang-isolated serve supervisor, strict `< 30 s` hard-deadline framing, CUDA fault restart, and Jetson 16 GB unified-RAM page-cache & memmap eviction policy. |

## Runtime Configuration & Toggles

Production defaults ship directly in `code/sd/settings.py` with **zero `overrides.json` required**:
- **Default fine tier:** `FINE_SCHEDULE = "t11"` (zero dev-drone camera calibration; per-step wall-clock admission via `Budget.late()` up to `DEADLINE_S = 29.0 s`).
- **Optional `T12` / modular overrides:** Pass a JSON path in `SD_OVERRIDES` (or `code/overrides.json`) to switch tiers (`"FINE_SCHEDULE": "t12"`), toggle individual `T_BLOCK_OVERRIDES.*` blocks on any `T8`–`T12` tier, or toggle individual CUDA kernels (`"KERNELS.retrieval"`, `"KERNELS.dsmac_peaks"`, `"KERNELS.dsmac_grad"`, `"KERNELS.render"`, `"KERNELS.phasecong"`, `"KERNELS.rerank_render"`).
- **Default verified kernels (`sm_87`):** `retrieval`, `dsmac_peaks`, `dsmac_grad`, `render`, and `phasecong` are `True` (all bit-identical); `rerank_render` is `False` by default (toggleable).

## Answering Rule

Returns `match` only when a candidate clears the stage's inlier threshold, passes 3D satellite-on-DEM verification (reprojection error, 4×4 spatial occupancy, altitude and tilt/yaw consistency), and lands within the 5.5 km search disc with finite coordinates. Otherwise emits `no_match,,,`.

## Build, Run, Test & Freeze (`interface/SPEC.md` v3)

Two environment images (no weights baked in; the harness mounts `code/` and `models/` at runtime). Load the organiser base image first (`docker load -i uav-geoloc-base_*.tar.gz`).

```bash
./fetch_models.sh                                 # populate models/ (place released region DEM tiles in models/dem/)
./build_image.sh jetson                           # on Jetson Orin NX: team4389:dev (FROM uav-geoloc-base:jp6-arm64)
./build_image.sh x86                              # on x86_64 GPU host: team4389:x86 (FROM uav-geoloc-base:x86-twin)

# End-to-end harness evaluation (preprocess on GPU server, serve on GPU or Orin)
python3 <kit>/harness/evaluate.py --image team4389:x86 --code code --models models \
    --preprocess pre --run-preprocess --map <map_dir> --dataset <dataset_dir>

# Freeze submission archive (<team_dir>/frozen/)
PUBLIC_DATASETS="Copernicus DEM GLO-30" ./freeze.sh <kit> <team_dir> team4389:dev team4389:x86
```

`freeze.sh` also copies `README.md` and `DECLARATIONS.md` (and `report/`, `presentation/` when present) next to
`frozen/`; `freeze.py` freezes only `code/` and `models/`, so these do not change the freeze value.

### Running the frozen submission (organisers)

Load the published bases first (`docker load -i uav-geoloc-base_*.tar.gz`), then, from the kit root:

```bash
# GPU server: preprocess the released map, then serve (team4389:x86)
python3 harness/evaluate.py --submission <team_dir> --run-preprocess --preprocess pre/ \
    --map <map_dir> --dataset <dataset_dir>
# Jetson Orin NX (15 W): serve with the same pre/ (team4389:dev)
python3 harness/evaluate.py --submission <team_dir> --preprocess pre/ --map <map_dir> --dataset <dataset_dir>
```

### Preprocessing: single command, runtime and resources

- **Kit form (SPEC v3 section 4):** `code/preprocess` with no arguments. It reads `/data/map` (read-only) and the DEM
  tiles shipped in `/data/models/dem`, and writes `/data/preprocess` plus `/data/preprocess/preprocess.log`. Offline.
- **Guideline form:** `code/preprocess <raw_reference_dir> <artefacts_dir> [--dem-dir <dir>]` writes the same
  artefacts plus a lossless tiled copy of the map. Without `--dem-dir` it uses `models/dem`, exactly as the kit form.
- **Measured** (`team4389:x86`, RTX 5070 Ti 16 GB, 32-core host, dev map of 7 Cartosat-3 PAN scenes, kit form,
  harness wall clock): 625 s with the GPU to itself; 955 s while the GPU was shared with other jobs. Output
  4,776,297,812 bytes (4.78 GB) in both runs. Stages: overview pyramids, then CAEVL tile embedding over 13 GSD levels.
- **Expected on the GPU evaluation server** (Blackwell 16 GB, 12 CPU cores; SPEC v3 section 4): about 10–15 min and
  about 5 GB of output for a map like the dev map. This is an estimate, not a measurement on the server: the 625 s
  above, scaled for 12 instead of 16 CPU workers. Time and size grow with map area (not measured beyond the dev map).
- **Resources:** one CUDA GPU; CPU embedding workers are capped at `os.cpu_count()` (16 used on the test host,
  12 on the GPU server). No network. The log is written to `<artefacts>/preprocess.log`.

Without Docker (local / GPU verification), set `SD_MAP`, `SD_MODELS`, `SD_PREPROCESS`, `SD_IMAGES` (and optionally `SD_OVERRIDES`), and run unit/regression tests:

```bash
python3 -m pytest -q tests/
```

## Scale & Operational Notes

- **Multi-region DEM handling:** `code/preprocess` discovers any DEM GeoTIFFs in the map directory or `models/dem/` and records them in `index.json["dem"]`. At serve time, `MultiDemSampler` handles arbitrary WGS84 or projected DEMs and falls back cleanly to flat 0 m ground if a query falls outside loaded DEM bounds.
- **10,000 km² Jetson 16 GB safety:** GPU models load before map pyramids/tokens; `_DatasetLRU` and `_PyramidLRU` bound open file descriptors alongside `RLIMIT_NOFILE` elevation; `hostmem.after_frame()` combines `madvise(MADV_DONTNEED)` with `posix_fadvise(FADV_DONTNEED)` when `MemAvailable` drops below `MMAP_PAGECACHE_DROP_AVAIL_MB`.
- **Offline execution:** `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are enforced in both the container and `code/run`; zero runtime downloads occur.
