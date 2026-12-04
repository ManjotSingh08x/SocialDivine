# Automatic reference preprocessing

One command turns the released raw reference region into the artefacts folder that both containers load:
```
./run_preprocessing.sh <raw_reference_dir> <artefacts_dir>
```
The command:
1. builds the image from this folder, unless it exists. It is the same image as `container_gpu/`: x86_64, NVIDIA GPU.
2. runs `code/preprocess /raw /art` in it with `--network none`.

It is fully automatic: no prompts, annotation or manual steps. Every model, weight and dependency is in the image.

## What it does (`code/sd/build.py` + `code/sd/map_proc/`)
1. **Discovery & DEM separation:** recursively finds every georeferenced raster under `<raw_reference_dir>` (`.tif`, `.jp2`, `.vrt`), separates elevation DEM tiles from satellite imagery (ordering dated scenes newest-first), and copies DEM tiles into `<artefacts_dir>/dem/` (recorded in `index.json["dem"]` for multi-tile DEM loading at inference).
2. **Parallel lossless map copy:** writes a tiled 256×256 DEFLATE (`predictor=2`) lossless copy of every satellite raster into `<artefacts_dir>/map/` using bounded-RAM 1024-row strips.
3. **Parallel 2-step hierarchical pyramid:** reads directly from `<raw_reference_dir>` (avoiding re-decompressing the DEFLATE copy) and builds `uint8` overview memmaps (`pyramid/m<i>_d{4..256}.npy`) covering up to 3,000 m AGL oblique flights.
4. **Parallel tile rendering + Multi-GPU descriptors:**
   - renders a 13-level √2 GSD tile ladder (`0.57` to `36.0 m/px`) in 2.5 km × 2.5 km spatial blocks across CPU workers (`tiles.npy`);
   - embeds tiles on all visible GPUs and streams pre-centred, L2-normalised `float16` descriptors (`tokens.npy`) with `tokens_centred: true`, `level_slices`, and `sat_means.npz` so the 16 GB Jetson Orin NX opens `tokens.npy` via `mmap_mode="r"` with ~0 GB RAM even at 10,000 km²;
   - writes `index.json` and runs automated lossless/pyramid/token verification.
5. **Logs:** `preprocess.log`, timed steps written by the pipeline, and `run_preprocessing.log`, the start, end and
   total wall-clock time.

Nothing is fitted to the released region by default: the shipped `CAEVL` weights and query-centring constant were fixed on
the development region before release. If self-supervised region-adapted weights are later bundled into
`<artefacts_dir>/models/<encoder>.pt` (along with `<artefacts_dir>/query_mean.json` containing matching
`weights_sha256`), `code/preprocess` automatically detects and embeds the map with those weights, records
`index.json["builder"]["weights_sha256"]`, and `code/run` verifies SHA-256 agreement at startup.

## Expected runtime and resources
Development region: 7 Cartosat-3 PAN scenes, 72.9 GiB of raw rasters, 711,775 tiles.

| | |
|---|---|
| GPU | any CUDA GPU with ≥ 8 GB memory (CAEVL is a small CNN) |
| CPU / RAM | ≥ 8 cores, ≥ 32 GB RAM |
| Disk | about 30 GiB of artefacts for 72.9 GiB of raw rasters: lossless map copy 25.1 GiB (about 1/3 of raw), pyramid 3.1 GiB, tile descriptors 1.4 GiB |
| Wall-clock | 1 h 21 min (4838 s) on the dev region: map copy 6 min, pyramid 21 min, tiles and CAEVL descriptors 54 min |
| Peak RAM | 10.0 GiB (resident) |

Measured on 3 Dec 2026 with `code/preprocess` outside Docker, on a shared host (H100 NVL, 192 threads, run under `nice` alongside other users' jobs), so it is an upper bound for a dedicated machine.

The artefacts are plain files (GeoTIFF, `.npy`, `.npz`, JSON). Both containers load them as they are; neither needs a
platform-specific file such as a TensorRT engine.
