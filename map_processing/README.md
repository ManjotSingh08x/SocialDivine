# `map_processing/` — Standalone Parallel Map Builder (End-Term `fine_ret_cascade_integration` T8/T9/T10)

Turns a raw reference region (satellite GeoTIFFs + optional Copernicus/SRTM DEMs, up to **10,000 km²**) into a self-contained, Jetson-ready artefacts directory in **~2–4 hours** on kratos or any modern GPU workstation (well under the 24-hour budget).

**Completely standalone (zero hardcoded dependency on mid-term `submission/code/`):**
- Built-in support for `caevl` (pretrained/finetuned CNN), `mixvpr`, `caevl_dino` (DINOv3-LoRA on edges), `dinov3`, and `dinov3_canny`.
- **Variable encoder/weights wiring:** point `--encoder-dir` (or env `MAP_ENCODER_DIR`) or `--encoder-spec <file.py:factory>` at any new end-term folder without modifying `map_processing/`.

---

## Output Layout

```text
<out_dir>/
├── map/            # Lossless tiled 256x256 DEFLATE copy of every satellite raster (2.90x smaller, 0 pixel diffs)
├── pyramid/        # Power-of-2 uint8 overview memmaps: d4, d8, d16, d32, d64, d128, d256 (2-step hierarchical)
├── dem/            # Auto-detected DEM tile(s) kept separate from satellite rasters (for T8/T9/T10 Sat-on-DEM & PnP)
├── tiles.npy       # (N, 4) float64 [gsd, lat, lon, valid_frac], ordered in 2.5 km x 2.5 km spatial blocks
├── tokens.npy      # (N, D) float16 L2-normalised, pre-centred coarse descriptors (13 GSD levels, up to 3,000 m AGL)
├── sat_means.npz   # Per-level mean vectors (float32)
├── index.json      # Self-contained manifest (maps, dem, levels, level_slices, tokens_centred=true)
└── preprocess.log  # Timed step log
```

All stages are **resumable**: re-running the same command skips completed map copies, scene pyramids (`m<i>.done`), and finished GSD levels (`_tmp_embed/L*.done`).

---

## Quick Usage (kratos / Any Modern GPU)

### 1. CAEVL (pretrained or finetuned CNN checkpoint)
```bash
python3 map_processing/build_map.py /path/to/raw_map /path/to/artefacts \
  --encoder caevl \
  --weights /path/to/caevl.pt \
  --dem-dir /path/to/dem \
  --workers 16 --copy-workers 8 --pyr-workers 8 --batch-size 256
```

### 2. MixVPR (or `--encoder auto` for any CAEVL / finetuned CAEVL / MixVPR / CAEVL-DINOv3-LoRA `.pt`)
```bash
python3 map_processing/build_map.py /path/to/raw_map /path/to/artefacts \
  --encoder auto \
  --weights weights/mixvpr-weights/mixvpr_all_scenes_vicregl.pt \
  --dem-dir fine_ret_cascade_integration/dem \
  --workers 16 --batch-size 256
```

### 3. Finetuned CAEVL with DINOv3-LoRA (`arch="dinov3"`) or DINOv3 / DINOv3-Canny
```bash
# DINOv3-LoRA on Canny edges:
python3 map_processing/build_map.py /path/to/raw_map /path/to/artefacts \
  --encoder caevl_dino --weights /path/to/caevl_dino_lora.pt \
  --dinov3-dir refdata/jetson_models/dinov3 --devices auto --batch-size 128

# DINOv3 ViT-L/16 (or --encoder dinov3_canny):
python3 map_processing/build_map.py /path/to/raw_map /path/to/artefacts \
  --encoder dinov3 --dinov3-dir refdata/jetson_models/dinov3 --devices auto --batch-size 128
```

### 4. Pointing at Any New End-Term Folder / Custom Encoder (`--encoder-dir` / `--encoder-spec`)
When a new end-term deployment folder is created, plug it in directly without editing `map_processing/`:
```bash
# Option A: point at a folder containing your encoder modules (or set MAP_ENCODER_DIR=/path/to/endterm_pkg)
python3 map_processing/build_map.py /path/to/raw_map /path/to/artefacts \
  --encoder-dir /path/to/new_endterm_code \
  --weights /path/to/new_weights.pt

# Option B: plug in ANY custom factory callable from any file (returns callable(batch_u8) -> (B, D))
python3 map_processing/build_map.py /path/to/raw_map /path/to/artefacts \
  --encoder-spec /path/to/new_endterm_code/my_encoder.py:load_encoder \
  --weights /path/to/new_weights.pt
```
Plugin contract for `--encoder-spec file.py:factory`:
- `factory(weights_path, torch_device)` returns a callable `enc(batch_u8) -> (B, D)` float32 numpy array or torch tensor.
- Optional attributes on `enc`: `needs_canny` (`bool`, default `False`), `canny_scale` (`1` for `{0,1}` or `255` for `{0,255}`), `dim` (`int`, auto-inferred if omitted), `arch` (`str`), `retrieval_encoder_tag` (`str`).

### 5. Standalone Verification
```bash
python3 map_processing/verify.py /path/to/artefacts --raw-dir /path/to/raw_map --windows 8
```

---

## Key Optimizations

1. **Uncompressed-raw reads during preprocessing:** Stage 2 (`build_pyramids`) and Stage 3 (`embed_all_levels`) read directly from `<raw_dir>` instead of re-decompressing the DEFLATE copy in `<out_dir>/map/`, while `index.json` points to `map/` for Jetson deployment.
2. **Parallel 2-step hierarchical overview pyramid (`d4..d256`):**
   - Step 1 pools each `1024 × 8192` native strip once to `d4` in `float32` with nodata weighting.
   - Step 2 cascades `2×2` sums recursively (`d4 → d8 → d16 → d32 → d64 → d128 → d256`).
   - `d128` (`35.8 m/px`) and `d256` (`71.7 m/px`) cover high-altitude oblique queries up to **3,000 m AGL** for < 10 MB total across 10,000 km².
   - Use `--pyramid-factors 2,4,8,16,32,64,128,256` if `d2` is ever needed (note: adds +30–49 GiB at 10,000 km²).
3. **3,000 m AGL GSD ladder (13 levels, √2 apart):**
   `(0.57, 0.8, 1.13, 1.6, 2.26, 3.2, 4.5, 6.4, 9.0, 12.8, 18.0, 25.6, 36.0)` m/px — covers 3,000 m AGL nadir (`~16.6 m/px`) through `~30°` oblique tilt (`~24–30+ m/px`) for only **+1,402 tiles (+2.87 MB)** at 10,000 km². Override via `--levels` if even wider FOV / higher altitudes are needed.
4. **Parallel CPU tile rendering + Canny → Multi-GPU consumer:**
   - CPU workers render `2.5 km × 2.5 km` spatially blocked chunks and compute OpenCV Canny + valid-mask erosion in parallel (compact 1-byte `uint8` IPC).
   - Bounded FIFO queue (`max_pending = 2 × workers`) preserves deterministic spatial ordering while strictly capping RAM.
   - Automatically fans out batches across all visible GPUs when `--devices auto` finds > 1 CUDA device.
5. **Streaming `open_memmap` + in-place chunked pre-centring:**
   - Streams each level to disk with an 8 KB `float64` running sum, then centres + L2-normalizes in-place in `65,536`-row chunks (~256 MB RAM).

---

## Worst-Case Storage, RAM & Timing Expectations (10,000 km², 3,000 m AGL)

Worst-case assumptions: 0.28 m/px Cartosat-3 PAN `uint16` with Pokhran-like rotated-strip overlap (~38 scenes, **390 GiB raw input**, ~10,000 km² unique valid area → **3,787,363 kept tiles** across 13 levels).

### Storage (Jetson Orin NX 227 GB SSD)

| Artifact | Pokhran Dev (7 scenes, 712k tiles) | 10,000 km² Clean Mosaic (238 GiB raw) | **10,000 km² Worst Case** (390 GiB raw) |
|---|---:|---:|---:|
| `map/*.tif` (lossless DEFLATE, `predictor=2`, 2.90×) | 25.1 GiB | 82.0 GiB | **134.5 GiB** |
| `pyramid/m<i>_d{4..256}.npy` (`uint8`, uncompressed) | 3.0 GiB | 9.9 GiB | **16.3 GiB** |
| `tokens.npy` (`float16`, 1024-d, pre-centred, 13 levels) | 1.36 GiB | 7.22 GiB | **7.22 GiB** (7.76 GB) |
| `tiles.npy` (`float64`, 4 cols) + `sat_means.npz` + `index.json` | 23 MB | 121 MB | **121 MB** |
| `dem/*.tif` (Copernicus GLO-30, 1–4 tiles) | 42 MiB | 42–170 MiB | **170 MiB** |
| **Total `<artefacts_dir>` on Jetson** | **~29.6 GiB** | **~99.4 GiB** | **~158.3 GiB** (~170 GB) ✅ |
| Transient `_tmp_embed/` scratch during build (deleted at end) | +1.4 GiB | +7.3 GiB | **+7.3 GiB** |

### Peak RAM & GPU VRAM (Workstation Preprocessing)

| Stage | Peak System RAM | Peak GPU VRAM | Notes |
|---|---:|---:|---|
| Stage 1: `copy_rasters` (8 workers, 1024-row strips, `GDAL_CACHEMAX=256`) | **3 – 4 GB** | 0 GB | ~450 MB/worker |
| Stage 2: `build_pyramids` (8 workers, `1024×8192` strips + `fadvise`) | **2 – 3 GB** | 0 GB | Writes directly to `.npy` memmaps |
| Stage 3: `embed_all_levels` (16 CPU workers, bounded queue) | **8 – 14 GB** | **1.5 GB** (CAEVL)<br>**2.5 GB** (MixVPR)<br>**4.5 GB** (DINOv3 `bf16`) | In-place chunked pre-centring uses ~256 MB |
| **Worst-Case Workstation Peak** | **≤ 16 GB** *(recommend ≥ 32 GB w/ OS cache)* | **≤ 5 GB** *(recommend ≥ 8 GB GPU)* | Safe on kratos or any 32 GB workstation |

### Wall-Clock Timing (10,000 km² Worst Case = 390 GiB Raw / 3.79M Tiles vs. 24 h Limit)

| Stage / Model | Fast Box (16 cores, 1× RTX 4090 / A100, NVMe) | Midrange / Worst Case (8 cores, 1× RTX 3060 / 3090, SATA SSD) | Multi-GPU (2× GPU, 16+ cores) |
|---|---:|---:|---:|
| Stage 1: `copy_rasters` (390 → 134 GiB DEFLATE) | ~25 – 35 min | ~45 – 60 min | ~25 – 35 min |
| Stage 2: `build_pyramids` (`d4..d256`, raw reads) | ~10 – 15 min | ~20 – 30 min | ~10 – 15 min |
| Stage 3: Render + Canny + Embed (3.79M tiles) | | | |
| • `caevl` / finetuned `caevl` (CNN) | ~1.5 – 2.0 h | ~2.5 – 3.5 h | ~1.5 – 2.0 h |
| • `mixvpr` (ResNet-50 on edges) | ~1.5 – 2.2 h | ~2.8 – 4.0 h | ~1.5 – 2.0 h |
| • `dinov3` / `dinov3_canny` / `caevl_dino` (ViT-L/16 `bf16`) | ~1.8 – 2.8 h | ~4.5 – 7.5 h | ~1.5 – 2.2 h |
| Stage 4: `verify.py` | ~1 – 2 min | ~2 – 3 min | ~1 – 2 min |
| **TOTAL (CAEVL / MixVPR)** | **~2.2 – 3.0 h** ✅ | **~3.6 – 5.5 h** ✅ | **~2.2 – 3.0 h** ✅ |
| **TOTAL (DINOv3 ViT-L/16)** | **~2.5 – 3.7 h** ✅ | **~5.6 – 9.0 h** ✅ | **~2.2 – 3.1 h** ✅ |

---

## IMPORTANT TODO: End-Term Jetson Inference Loader (`fine_ret_cascade_integration` / End-Term Runtime)

> **CRITICAL FOR 16 GB JETSON ORIN NX AT 10,000 km²:**
> `map_processing/build_map.py` writes **pre-centred**, 2D spatially block-ordered `tokens.npy` and records `"tokens_centred": true` + `"level_slices": {...}` + `"dem": [...]` in `index.json`.
>
> Whatever end-term inference runner serves `fine_ret_cascade_integration` (T8 / T9 / T10) on Jetson (whether a new end-term deployment package or an updated `localise.py` equivalent) **MUST** implement the following 4 items:

1. **Use `mmap_mode="r"` directly when `index.get("tokens_centred")` is `True` (DO NOT double-centre or copy all tokens into RAM):**
   Loading all 3.79M tokens into RAM and casting to `float32` to subtract `sat_means` takes **7.75 GB resident + ~7.5 GB transient peak** and **will OOM the 16 GB Orin NX**. Instead:
   ```python
   pre_centred = bool(index.get("tokens_centred", False))
   if pre_centred and not centre_descriptors:
       raise ValueError("tokens.npy is pre-centred but descriptor centring is disabled")

   tokens = np.load(os.path.join(pre_dir, "tokens.npy"), mmap_mode="r")
   if pre_centred:
       slices = index.get("level_slices")
       for g in levels:
           a, b = slices[str(g)]
           by_level[g] = (tiles[a:b, 1].copy(), tiles[a:b, 2].copy(), tokens[a:b])  # pure mmap view (~0 GB RAM)
   else:
       # Legacy uncentred fallback: subtract sat_means[g] and re-normalise
       ...
   ```
   - Keep **query-side** centring (`query_token - query_mean`, re-normalised) enabled as usual.
   - Skip scanning `np.isfinite(tokens).all()` at Jetson startup (`verify.py` already guarantees finiteness offline) so Jetson does not fault all 7.75 GB into page cache before CUDA allocations.
2. **Load GPU models before opening large map/token files** on Jetson to prevent Linux page cache from starving NvMap allocations.
3. **Keep XoFTR loading intact** where needed — T8/T9/T10 (or fallback configs) may still require XoFTR.
4. **Multi-tile DEM loading for T8/T9/T10 (`DemSampler`):** Read `index.get("dem", [])` (populated automatically by `map_processing/build_map.py`) to load or mosaic the 1–4 Copernicus GLO-30 tiles covering the released region instead of hardcoding Pokhran's `N27_00_E071_00` file.
