# Lossless compressed reference map (streamed from SSD)

The pipeline never loads the map into RAM: `sd/mapsrc.py` reads only the raster window each crop needs
(`rasterio` windowed reads), and the decimated pyramid / tile descriptors are memory-mapped. What this adds is a
**lossless, tiled, compressed** copy of the rasters, so the map takes a third of the SSD and each window read
decompresses only the 256 x 256 blocks it touches.

- `sd/build.py copy_rasters()` (from branch `endterm`, commit 53948eb): every raster -> GeoTIFF tiled 256 x 256,
  DEFLATE, horizontal predictor, zlevel 6, BigTIFF; same pixels, transform, CRS, nodata. Parallel (spawn pool),
  atomic (`.part` then rename). `preprocess <raw_reference_dir> <artefacts_dir>` writes it to `<artefacts>/map` and
  builds the index from it; `preprocess` with no arguments is unchanged (mid-term layout, no copy).
- `tools/map_compression/compress_scene.py`: the one-file version that produced the map the Orin has used for every
  run since 26 Nov (`~/xo/carto_map`).
- `tools/map_compression/verify_mapcopy.py`: copies the whole map with `copy_rasters` and compares every pixel.
- `tests/test_map_copy.py`: lossless round trip, georef, layout (CPU, seconds).

## Evidence

Full Cartosat-3 PAN map (7 scenes, 0.28 m, 3,059 km^2 of footprint), kratos, 2 Dec 2026, `verify_mapcopy.py`:

| scene | size raw -> compressed | ratio | differing pixels | 1024 px window read raw / compressed |
|---|---|---|---|---|
| 2684532111-006 | 10.26 -> 3.55 GiB | 2.89x | **0** | 1.1 / 5.9 ms |
| 2684532121-005 | 10.26 -> 3.53 GiB | 2.91x | **0** | 3.0 / 9.1 ms |
| 2684532131-002 | 10.95 -> 3.38 GiB | 3.24x | **0** | 6.2 / 7.8 ms |
| 2684532171-003 | 10.26 -> 3.78 GiB | 2.72x | **0** | 3.6 / 8.7 ms |
| 2684532221-004 | 10.26 -> 3.53 GiB | 2.90x | **0** | 27.2 / 4.5 ms |
| 268453231-001 | 10.80 -> 3.86 GiB | 2.80x | **0** | 2.1 / 6.2 ms |
| 268703331-007 | 10.12 -> 3.51 GiB | 2.88x | **0** | 1.6 / 8.4 ms |
| **total** | **72.9 -> 25.1 GiB** | **2.90x** | **0 of 38.6 G pixels** | |

Copy time: 544 s for the 7 scenes in parallel (kratos).

End to end on the Orin NX (15 W, team harness, full map, 711,775 tiles), every run since 26 Nov used this
compressed map: real400 1974 / 1955 / 1965 points, 0 wrong; syn800 6548 / 6743; syn400 2999 (descriptions.md).

## Scale (10,000 km^2)

Raw rasters would be ~240-390 GB (more than the Orin's 227 GB SSD); compressed ~82-134 GB. Compression is
therefore required, not optional. Not covered here: the tile descriptors (`tokens.npy`) are loaded fully into RAM by
`localise.py` (1.4 GB now, ~7.7 GB at 10,000 km^2, on top of ~11 GB for models); that needs a memory-mapped,
spatially sorted, pre-centred store read per search disc - a separate change.
