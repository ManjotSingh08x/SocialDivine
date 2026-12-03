# Automatic reference preprocessing

One command turns the released raw reference region into the artefacts folder that both containers load:
```
./run_preprocessing.sh <raw_reference_dir> <artefacts_dir>
```
The command:
1. builds the image from this folder, unless it exists. It is the same image as `container_gpu/`: x86_64, NVIDIA GPU.
2. runs `code/preprocess /raw /art` in it with `--network none`.

It is fully automatic: no prompts, annotation or manual steps. Every model, weight and dependency is in the image.

## What it does (code/sd/build.py)
1. **Map copy:** finds every georeferenced raster under `<raw_reference_dir>` (`.tif`, `.jp2`, `.vrt`, recursively)
   and writes a lossless copy into `<artefacts_dir>/map/`. The copy is DEFLATE with a horizontal predictor and 256 px
   tiles, with the same pixels, georeferencing and nodata.
2. **Pyramid:** a per-map grey stretch, then a uint8 pyramid (`pyramid/`).
3. **Tiles:** a fixed tile grid at 11 ground-resolution levels (0.57 to 18 m/px; `tiles.npy`).
4. **Descriptors:**
   - the CAEVL descriptor of every tile (`tokens.npy`, float16);
   - per-level descriptor means for centring (`sat_means.npz`);
   - `index.json`.
5. **Logs:** `preprocess.log`, timed steps written by the pipeline, and `run_preprocessing.log`, the start, end and
   total wall-clock time.

Nothing is fitted to the released region beyond this. The CAEVL weights and the query-centring constant were fixed on
the development region before release.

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
