# Lossless tile compression vs tile size

This folder measures how the tile (chunk) size of the satellite reference store affects lossless compression: the compressed size, the time to compress, and the time to read a tile from disk and decompress it on the Jetson Orin NX at 15 W. It uses the dev scene, a Pléiades Neo image covering 19.1 km² of valid data inside a 6.6 × 4.2 km bounding box at 0.3 m, and extrapolates to the final 100 × 100 km map.

The work is split between two machines:

- **Laptop** (`laptop_all.sh`, which runs `clean.sh` and `run_laptop.sh`): compresses the whole scene at every tile size. It then writes a random sample of the compressed tiles for the Jetson to `data/stores/`, about 2.5 GB with lz4.
- **Jetson** (`run.sh`): reads the shipped tiles from disk and decompresses them, and that's all it does. **Nothing is compressed on the Jetson.** The stores get there with `ship_stores.sh`, which uses scp.

> **To run it:** follow [RUN_ON_JETSON.md](RUN_ON_JETSON.md), from the laptop's extraction step to the report.

## What is measured

**Tile sizes:** 1000, 900, 800, 700, 600, 500, 450, 400, 350, 300, 250, 200, 150, 100, 50 and 10 m, denser above 200 m where few tiles fit in the scene. Each becomes `round(side / 0.3 m)` px, e.g. 3333 px at 1000 m and 33 px at 10 m. The 10 m level is really 9.9 m, and the actual side is recorded. The grid starts at the scene's top-left corner. Edge tiles are zero-padded to full size, so all tiles at a level have the same raw size.

**Skip rule:** a tile is left out entirely (not compressed, stored or counted in any result) if more than 10 % of its pixels are zero. Zero means edge padding past the scene border, or nodata (0 in every band). An exact 10 % is kept. So no result is driven by padding, and the ratio is computed on the valid pixels only (`ratio_valid`). `tile_counts.csv` and the report list, per size: the possible (grid) tiles, edge tiles, skipped tiles and how many of those for padding alone, kept tiles, fully valid tiles, and the share of the scene's valid area the kept tiles cover.

**Variants:**
- `b1`: band 1 only, a stand-in for the 1-band panchromatic Cartosat-3 product. The Pléiades values go up to ~25 000, so they are not 11-bit like Cartosat's; expect Cartosat to compress somewhat better.
- `all6`: all 6 bands, stored band-planar `(C, h, w)` per tile.

**Codecs:** all single-threaded. `b1` (the Cartosat-like band) gets every codec in `CODECS`. `all6` gets `CODECS_ALL6`, the lossless set only, to keep the laptop run to a few hours.

| Key | Kind | What |
|---|---|---|
| `lz4` | lossless | LZ4 frame. Lowest latency, but ~1.0× on this data |
| `blosc2` | lossless | bitshuffle (2-byte elements) + zstd level 5 |
| `deflate` | lossless | zlib level 6 (what PNG and GeoTIFF use) |
| `jpegls` | lossless | JPEG-LS (CharLS), per band |
| `jpegls-near1/2/3` | near-lossless | JPEG-LS NEAR: **every pixel guaranteed within ±1/2/3 DN** |
| `jxl` | lossless | JPEG-XL (libjxl), effort 3: about as small as effort 7 here, ~10× faster to encode |
| `jxl-d0.5`, `jxl-d1`, `jxl-d2` | lossy | JPEG-XL at butteraugli distance 0.5 / 1 / 2 (lower is better), effort 3. Told the data's real bit depth, so quality is relative to the actual range. No error guarantee |
| `zstd-3`, `zstd-19` | lossless | available, not in the defaults (zstd-19 on all6 takes ~6 h) |

JPEG-LS and JPEG-XL code each band as its own grayscale image.

**Quality (lossy codecs):** max absolute error (DN, and % of the peak), PSNR and SSIM, for the whole map and per tile (mean ± std). They are computed on the laptop over the **valid pixels only**: padding and nodata are excluded.
- **Peak:** PSNR and SSIM use the 99.9th percentile of the variant's valid values, not the max. Here the max (~25 000) is far above typical values (~600–5000) and would make lossy codecs look much better than they are.
- **SSIM:** a 7×7 uniform window, matching scikit-image's default (checked in the tests).
- **Judge lossy settings by max error and by whether matching still works,** not by PSNR alone. JPEG-XL at d0.5 already has worst-pixel errors of ~150 DN.

**Laptop: every kept tile of the scene.** Each tile is encoded once (timed), then decoded in memory (timed) and compared with the source. A tile that doesn't come back bit-identical shows up in `lossless_ok`. Only the codec call is timed, not reading the source.

**Jetson: a sample of the tiles, read from disk.** For each (variant, size, codec), the shipped pack holds a uniform random sample of the kept tiles. That's at most 300 tiles and 48 MB of raw data, but at least 3 tiles. Every codec gets the same tiles. `decode_bench.py` makes three passes over each pack, all single-threaded:

| Pass | How | Used for |
|---|---|---|
| `cold_random` | random order, readahead off, and the file evicted from the page cache before **every** tile (`posix_fadvise DONTNEED`, untimed, no root needed) | per-tile read and decode times: an in-flight lookup |
| `cold_seq` | file evicted once, then file order with readahead on | whole-map times: per-tile mean × the map's kept-tile count |
| `warm_random` | random order, nothing evicted | a check: if warm ≈ cold, the eviction didn't work |

Read (`pread`) and decode are timed separately per tile. Every decoded tile is checked against the length and blake2b hash recorded in `manifest.json` on the laptop: of the raw tile for lossless codecs, and of the laptop's own decode for lossy ones. So the Jetson proves it decodes exactly what the quality was measured on.

**Extrapolation to 100 km:** the compressed size and the times scale by `100 km² ÷ valid area of the kept tiles`. This assumes a fully valid 100 × 100 km map that compresses like this scene. `ext100_n_tiles` is the tile count at 100 km: about 10⁸ at 10 m, so the index alone (24 B per tile) is about 2.4 GB.

## Outputs

**Laptop** (`results/<host>_<stamp>/`):

| File | Contents |
|---|---|
| `tile_counts.csv` | one row per (variant, size): possible vs skipped vs kept tiles, fully valid tiles, coverage of the valid area |
| `compress_summary.csv` | one row per (variant, size, codec): grid and skip counts, whole-map raw and compressed size, ratio and valid-pixel ratio, bytes per valid pixel, per-tile compressed size and encode/decode ms (mean, std), whole-map encode s, lossless count, sample shipped, 100 km extrapolation |
| `tiles_<variant>.csv.gz` | one row per tile and codec: zero fraction, shipped flag, compressed bytes, encode and decode ns |
| `bench_meta.json` | CPU, library versions, input sha256, arguments |

**Jetson** (`results/<host>_<stamp>/`, copied to `analysis/data/` by `pull_results.sh`):

| File | Contents |
|---|---|
| `decode_summary.csv` | one row per store. For each pass: read, decode and read+decode ms per tile (mean, std) and wall time. Also decoded tile size (mean, std), lossless count, cold sequential read MB/s, and whole-map read/decode/total s (extrapolated) |
| `decode_tiles.csv.gz` | one row per tile and pass: read and decode ns |
| `bench_meta.json`, `run_meta.json` | power mode before and after, clocks, the disk the stores are on, versions, and which compress run made the stores |
| `run.log`, `tegrastats.log` | console log; power, temperature and clocks |

**Notebook** (`analysis/compression_visual.ipynb`, laptop): sample tiles before and after each codec. It has error maps and 4× zooms for the lossy ones, error histograms, size-vs-quality charts, gradient and ORB keypoint checks (a proxy for whether matching survives), and the run's statistics as tables and distributions. Open it in VS Code with the repo `.venv` kernel, or execute it headless with `cd tile-compression/analysis && ../../.venv/bin/jupyter-execute --inplace --timeout=-1 compression_visual.ipynb`. It is committed with its outputs, so it can be read on GitHub.

**Analysis** (`analysis/out/`, from `analyze.py`):
- `report.md`: one table per variant (tile size × codec) with every metric above. Laptop compression and Jetson decompression sit side by side.
- `combined.csv`
- Plots, each over tile size with one line per codec: ratio, bytes per valid pixel, tile size, encode ms, whole-map encode s, Jetson cold read ms, Jetson decode ms, Jetson whole-map read + decode s, and the 100 km store size.

## Rules enforced by `run.sh` (Jetson)

- **15 W only.** It switches to the 15 W mode if needed (`sudo nvpmodel`) and aborts if the mode isn't `15W`. The mode is checked again after the run and recorded in `run_meta.json`.
- **No clock locking or overclocking.** It aborts if GPU or CPU min frequency equals max, which is what `jetson_clocks` does.
- **Correct stores.** It refuses to run unless `manifest.json` is present. `decode_bench.py` also checks every pack's size against the manifest, and it notes in the log when its library versions differ from the laptop's.

## Layout

| Path | What |
|---|---|
| `bench/extract_bands.py` | laptop: GeoTIFF → `data/pneo_6band.npy` + `meta.json` (needs rasterio) |
| `bench/compress_bench.py` | laptop: whole-map compression, and the sampled stores |
| `bench/decode_bench.py` | Jetson (in Docker): cold and warm read + decode of the stores |
| `bench/tilecodecs.py` | the codecs, shared by both |
| `bench/requirements.txt` | pinned codec versions, the same on both machines |
| `config.env` | every setting; environment variables override |
| `laptop_all.sh`, `clean.sh` | the whole laptop side in one go. By default (`--add`) it adds only the missing (variant, size, codec) jobs to the latest run, in the same files; `--clear` deletes old results, stores and smoke runs and starts over |
| `run_laptop.sh`, `ship_stores.sh`, `run.sh` | laptop compress run (`--add` to append), scp to the Jetson (only new or changed packs; `--full` resends all), Jetson run |
| `analysis/` | `pull_results.sh`, `analyze.py` |
| `tests/` | `pytest tile-compression/tests` |

`data/`, `results/` and `scratch/` are git-ignored. Tests: `pytest tile-compression/tests` from the repo root, in the repo venv.
