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

**Codecs:** all lossless and single-threaded. **The default is `lz4` only**, which had the lowest encode and decode latency of the five at every tile size in the first run. On this data it barely compresses (about 2.0 B per valid pixel, against 2 B raw; blosc2 gets about 1.15 B). Pick others with `CODECS="lz4 blosc2"`. zstd-19 on all6 alone takes about 6 h on the laptop.

| Key | What |
|---|---|
| `zstd-3`, `zstd-19` | Zstandard, levels 3 and 19 |
| `blosc2` | Blosc2: bitshuffle (2-byte elements), then zstd level 5 |
| `lz4` | LZ4 frame, default level (fastest decode) |
| `deflate` | zlib level 6 (what PNG and GeoTIFF use) |

**Laptop: every kept tile of the scene.** Each tile is encoded once (timed), then decoded in memory (timed) and compared with the source. A tile that doesn't come back bit-identical shows up in `lossless_ok`. Only the codec call is timed, not reading the source.

**Jetson: a sample of the tiles, read from disk.** For each (variant, size, codec), the shipped pack holds a uniform random sample of the kept tiles. That's at most 300 tiles and 48 MB of raw data, but at least 3 tiles. Every codec gets the same tiles. `decode_bench.py` makes three passes over each pack, all single-threaded:

| Pass | How | Used for |
|---|---|---|
| `cold_random` | random order, readahead off, and the file evicted from the page cache before **every** tile (`posix_fadvise DONTNEED`, untimed, no root needed) | per-tile read and decode times: an in-flight lookup |
| `cold_seq` | file evicted once, then file order with readahead on | whole-map times: per-tile mean × the map's kept-tile count |
| `warm_random` | random order, nothing evicted | a check: if warm ≈ cold, the eviction didn't work |

Read (`pread`) and decode are timed separately per tile. Every decoded tile is checked against the length and blake2b hash of its raw bytes, which are recorded in `manifest.json` on the laptop.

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
| `laptop_all.sh`, `clean.sh` | the whole laptop side in one go; delete old results, stores and smoke runs |
| `run_laptop.sh`, `ship_stores.sh`, `run.sh` | laptop compress run, scp to the Jetson, Jetson run |
| `analysis/` | `pull_results.sh`, `analyze.py` |
| `tests/` | `pytest tile-compression/tests` |

`data/`, `results/` and `scratch/` are git-ignored. Tests: `pytest tile-compression/tests` from the repo root, in the repo venv.
