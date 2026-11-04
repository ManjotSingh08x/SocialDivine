# Option B: query preprocessing, satellite grids and visualisation

Three scripts in `tools/option_b/`:

| File | Role |
|---|---|
| `query_image_preprocessor.py` | Preprocesses one thermal (LWIR) query frame using the logic of `preprocessing-2.ipynb`: undistort → normalise → viewing rays → height above ground → north-up image. |
| `satellite_grid.py` | Option B: finds each query's largest valid north-up square, builds the scale ladder (GSD levels) and lays out the satellite tile grid at every level. No encoding. |
| `infer.py` | End to end for one LWIR frame: metadata row → preprocessing (saved) → north-up square → DINOv3 CLS → Qdrant top-K tiles (level, scale, top-left lat/lon). See Section 8. |
| `vector_db.py` | Qdrant collection of the tile CLS tokens + their position/scale payload: create, upsert, ingest an existing build folder, filtered search. See Section 8. |
| `visualise_query_patch.py` | For a few frames, shows the original query, the preprocessed query, and the coarse satellite tile of the Option B grid that contains it. |

The scripts import each other, so keep them in the same folder. Only `infer.py` needs DINOv3 / torch; `infer.py` and `vector_db.py` need `qdrant-client`.

**Testing so far:** only on synthetic inputs (a random 16-bit image, a synthetic sloping DEM and a random-pixel GeoTIFF). Known-answer checks passed. Nothing has been run on the dev data.

---

## 1. How to run (remote PC)

### Setup

Python 3.10+ with:

```bash
python -m pip install numpy pandas opencv-python rasterio pyproj
```

Copy the repository (or at least `tools/option_b/`) plus these data files, keeping the same relative paths:

```
data-reference/d1/images/*.png + metadata.csv           thermal frames + metadata
data-reference/small_sat_area/PNEO3_...dela3b31007.tif  satellite map (Pléiades Neo, 0.3 m, UTM 43N)
data-reference/small_sat_area/dem_copernicus_glo30.tif  DEM (Copernicus GLO-30) for the height-above-ground estimate
```

### Commands, from the repository root, in this order

**Step 1: scale levels from all frames.** This preprocesses every frame in memory; nothing is written per frame.

```bash
python tools/option_b/satellite_grid.py levels
```

**Step 2: tile grid of every level over the satellite map.** It writes tile positions only and runs in seconds.

```bash
python tools/option_b/satellite_grid.py grid
```

**Step 3: figures for 5 random frames.** Use `--seed` to pick other frames, or `--frames a.png b.png` for specific ones.

```bash
python tools/option_b/visualise_query_patch.py --n 5 --seed 0
```

**Optional: save the full preprocessing outputs** (arrays, masks, previews) for some frames:

```bash
python tools/option_b/query_image_preprocessor.py --limit 5
```

Every script takes `--help`. Outputs go under `artifacts/option-b/` (ignored by Git):

```
artifacts/option-b/
  levels.json, frames.csv              step 1
  grid.json, grid_L0.csv … grid_L{n}.csv   step 2
  query-patch-views/*_query_patch.png, query_patches.csv   step 3
  preprocessed/<frame>/…               optional preprocessing outputs
```

**Common options:**

| Option | Meaning |
|---|---|
| `--dem none` | Skip the DEM and use `alt` as the height above ground |
| `--agl-m 120` | Use one fixed height above ground for every frame (`levels` and the preprocessor) |
| `--step 2` | Coarser level spacing (fewer levels, query fills 50–100% of a tile) |
| `--gsd 0.5 1 2` | Explicit level GSDs instead of the computed ladder |
| `--overlap 0.75` | More tile overlap (see Section 5.3) |
| `--position sc` | Place the query at the supplied approximate position instead of ground truth (visualisation only) |

---

## 2. `query_image_preprocessor.py`

### Input
- A 16-bit PNG thermal frame. If it has 3 channels, the first is used. An 8-bit PNG is multiplied by 257 and flagged in the output.
- Its row of `metadata.csv`: `alt`, `alt_takeoff_pt_dem`, `yaw`, `pitch`, `roll`, `cam_fx`, `cam_fy`, `cam_cx`, `cam_cy`, `cam_k1`, `cam_k2`, `cam_k3`, `cam_p1`, `cam_p2`, and the approximate position `lat_sc`, `lon_sc`. **`lat_gtruth`/`lon_gtruth` are never read.**
- Optional DEM GeoTIFF, in any CRS (coordinate reference system); it is reprojected on the fly.

### Processing (same order as the notebook)

| Step | Function | What happens |
|---|---|---|
| 1 | `read_frame` | `cv2.IMREAD_UNCHANGED` keeps the 16-bit values; returns float32. |
| 2 | `camera_from_row` | `K = [[fx,0,cx],[0,fy,cy],[0,0,1]]`, distortion in OpenCV order `(k1, k2, p1, p2, k3)`. |
| 3 | `undistort` | `cv2.initUndistortRectifyMap(K, dist, I, K, (w,h))` + `remap`. **The output keeps the input K and size** (as in the notebook). A pixel is valid when its whole interpolation footprint lies inside the input image (coverage ≥ 1); invalid pixels are NaN. |
| 4 | `normalise` | 2nd–98th percentile of the valid pixels → linear stretch to 0…1, clipped. |
| 5 | `viewing_rays` | Each undistorted pixel (u, v, 1) → camera ray `K⁻¹(u, v, 1)`, unit length, → NED via `R = Rz(yaw)·Ry(pitch)·Rx(roll)·R_body_from_cam`. Mount: image right = UAV left, image down = UAV front, optical axis = UAV down. |
| 6 | `estimate_agl` | **Height above ground (AGL).** Height above sea level `H = alt + alt_takeoff_pt_dem`. For every 4th valid pixel in each direction, the ray is intersected with the DEM by 8 fixed-point iterations: distance `t = (H − terrain)/ray_down`, move to that point, sample the terrain again. This starts from the approximate position (`lat_sc`, `lon_sc`) and converts metres to degrees with 111,320 m/°. **AGL = H − mean terrain.** With no DEM (or no data / terrain above the UAV), AGL = `alt`. |
| 7 | `north_up` | Footprint on flat ground at that AGL → bounding box in north/east metres. The output grid is north-up (row 0 = north, column 0 = west) at `gsd = AGL / fx` m/px (the camera's nadir resolution), capped at 1500 px. Each output cell's ground point is projected into the undistorted pinhole camera and resampled bilinearly. Validity comes from the coverage of the undistorted valid mask. The pixel directly below the UAV is recorded as `uav_pixel_xy`. |

`preprocess(row, image_path, dem_path, agl_m)` runs all steps and returns a dict:

| Key | Shape | Content |
|---|---|---|
| `raw` | (256, 320) | original values, float32 |
| `undistorted` | (256, 320) | undistorted values, NaN outside |
| `valid` | (256, 320) bool | undistortion validity |
| `normalised` | (256, 320) | model input, 0…1 (0 where invalid) |
| `rays_ned` | (256, 320, 3) | unit NED rays, NaN where invalid |
| `source_pixel_map` | (256, 320, 2) | original (u, v) for each undistorted pixel |
| `north_up`, `north_up_valid` | (Ho, Wo) | north-up image 0…1 and its mask |
| `meta` | dict | camera, attitude, normalisation limits, R, AGL and its source, north-up GSD/extent/UAV pixel |

### Output files (`--out/<frame stem>/`, as in the notebook)

`undistorted.npy`, `model_input.npy` (1, H, W), `rays_ned.npy`, `source_pixel_map.npy`, `north_up.npy` (1, Ho, Wo), `valid_mask.png`, `preview.png`, `north_up_valid.png`, `north_up_preview.png`, `metadata.json`.

### Differences from the notebook
- **DEM.** The notebook read the DEM over the internet from Copernicus on AWS S3. This script reads the local GeoTIFF (offline, as the evaluation rules require) and reprojects the coordinates for any DEM CRS. It samples bilinearly with OpenCV instead of SciPy, and samples every 4th pixel (instead of every pixel) for speed.
- **No plotting** (matplotlib); visualisation lives in `visualise_query_patch.py`.
- **The output folder may already exist**; files are overwritten.

---

## 3. `satellite_grid.py` (Option B)

### The idea
1. **Query square.** In the north-up query, find the largest **north-up square that contains only valid pixels** (`inscribed_square`: binary search on the square size, using erosion with a k×k kernel; among all positions where the largest square fits, the most central one). This removes the black areas of a tilted footprint. Its centre is stored in metres from the UAV nadir (`centre_N_m`, `centre_E_m`) together with its side `side_m`.
2. **Needed scale.** The square must fit into `tile_px` pixels (256), so it needs `gsd_needed = side_m / 256` m/px.
3. **Levels.** `level_ladder` starts at the coarsest need and divides by `step` (√2) until the finest need is covered. A query uses `choose_level`, the finest level whose GSD ≥ its need, so the square fits in the tile. With √2 spacing it fills 71–100% of the tile width; with step 2, 50–100%.
4. **Grid.** At every level, tiles are 256 × 256 px, north-up, **50% overlap** (stride = half a tile). Tiles start at the map's west and north edges, plus one extra tile flush with the east and south edges so the whole map is covered (`tile_centres`).

### `levels` sub-command
- **Input:** `--images`, `--metadata`, `--dem` (or `--agl-m`), `--tile-px`, `--step`, or explicit `--gsd`.
- **Processing:** `preprocess` + `query_square` for every frame, then the ladder.
- **Output:**
  - `levels.json`: `gsd_m` list, `tile_px`, `step`, metadata path, DEM, AGL setting.
  - `frames.csv`: per frame: `alt`, `agl_m`, north-up GSD, square centre and side, `gsd_needed`, `level`, `level_gsd_m`, `fill` (square width / tile width).
- Prints a per-level summary (GSD, tile size in metres, frame count, altitude range, fill range).

### `grid` sub-command
- **Input:** `levels.json`, `--tif`, `--overlap`, optional `--rgb-bands` (default: the bands labelled red, green and blue in the file) and `--valid-fraction`.
- **Output:**
  - `grid_L{k}.csv`: `tile_id`, `row` (0 = north), `col` (0 = west), `centre_E`, `centre_N`, `left`, `right`, `bottom`, `top` (map metres, UTM 43N for the dev map), plus `valid_fraction` if requested (share of the tile with map data).
  - `grid.json`: map CRS, bounds, bands, overlap, and per level its GSD, tile side, stride, rows, columns and tile count.

### `SatelliteGrid` class (also used by the visualisation)

| Method | What it does |
|---|---|
| `tiles(k)` | Tile table of level k (as in `grid_L{k}.csv`). |
| `best_tile(k, left, bottom, right, top)` | The tile of level k that covers the largest part of a box, and the covered fraction. |
| `read(E, N, side_m, px)` | North-up RGB uint8 image of `px × px` covering `side_m` metres, read with **area averaging** (correct downsampling from 0.3 m). Uses one scene-wide 2–98% stretch per band, sampled at 1/32 resolution, so all tiles share the same brightness mapping. |
| `read_tile(k, tile)` | `read` for one grid tile at 256 px. |

---

## 4. `visualise_query_patch.py`

- **Input:** frames + metadata, satellite map, DEM, `levels.json` from step 1, `--n`/`--seed` or `--frames`, `--position`.
- **Processing per frame:**
  1. preprocess the frame (Section 2);
  2. find the query square and choose its level;
  3. place the UAV on the map at `lat_gtruth/lon_gtruth`, or `lat_sc/lon_sc` with `--position sc`;
  4. put the square at UAV + square offset;
  5. pick the grid tile covering most of the square (`best_tile`) and read it.
- **Output:** `query-patch-views/<frame>_query_patch.png` and `query_patches.csv` (AGL and its source, north-up GSD, square size and offset, level, tile id/row/col, share of the square inside the tile, share of map data in the tile).

| Panel | Shows |
|---|---|
| 1 | Original frame (2–98% display stretch), with altitude, yaw, pitch and roll |
| 2 | Preprocessed: undistorted + normalised, camera orientation, with valid fraction and AGL |
| 3 | Preprocessed north-up image (invalid area grey), query square (cyan), UAV nadir (red), north arrow |
| 4 | **Coarse satellite patch:** the 256-px grid tile at the query's level, with the query square (cyan) and UAV nadir (red) |
| 5 | Context at the same GSD: the whole tile (magenta) and the whole query square (cyan) |

**Ground truth is used only to place the query on the map for this visual check.** In real use the position is unknown; finding the tile is the retrieval step.

---

## 5. Assumptions and known limitations

1. **The notebook's undistortion crops the field of view.** Undistorting to the same K and 320×256 size keeps the central about 77° × 65° (pinhole) of a lens whose nominal horizontal FOV is 92°. The outer barrel-distorted region is discarded, so footprints and squares are smaller than the full-lens figures computed earlier. Those were about 0.54 km² at the largest; this pipeline's north-up area is closer to the pinhole case. To keep more of the view, undistort to a larger output size or a smaller focal length (the notebook's `run()` has an `output_size` option for this).
2. **One AGL per frame, flat ground at that AGL.** Relief inside the footprint is ignored in the north-up warp. The DEM estimate starts from the *approximate* position (`lat_sc`, `lon_sc`). In the dev data this equals the truth; at test time it can be up to 5 km off, so in hilly terrain the DEM-based AGL can be wrong. Copernicus GLO-30 is a surface model (it includes buildings and trees), not bare earth.
3. **Attitude and mount** as in the problem statement: no boresight or lever-arm correction (they are not supplied).
4. **A grid tile does not always contain the whole query square.** With overlap `o`, the tile stride is `(1 − o)·T`. A square of width `Q` is guaranteed to lie inside some tile only if `(1 − o)·T ≤ T − Q`, i.e. **`o ≥ Q/T` = fill**. The fill is 0.71–1.0 with √2 spacing, so 50% overlap gives full containment only by luck. Panel 4 states the share inside, and panel 5 shows both outlines. Options:
   - accept it, since retrieval only needs the right *neighbourhood* and fine matching comes after;
   - raise `--overlap` (0.75 contains squares with fill ≤ 0.75, at about 4× the tiles of 50%);
   - use a smaller `--step` so fills are lower.
5. **The level ladder depends on the frames it was built from** (dev: ≤ 351 m). For other altitudes, rebuild it or pass `--gsd`.
6. **Satellite map:** 6 uint16 bands; RGB taken from the colour labels; no-data = all-zero pixels; not orthorectified, so tall objects lean.

## 6. What was checked (synthetic only)

| Check | Result |
|---|---|
| All three files compile; every `--help` works | ✅ |
| Preprocessor on a synthetic 16-bit frame, without and with a synthetic sloping DEM (terrain about 15 m, UAV at 154 m above sea level) | AGL 139.1 m = 154 − 14.9 ✅; all output files written ✅ |
| Query square lies entirely in valid pixels | ✅ |
| `inscribed_square` on a 30×20 rectangle | side 20, centre (14.5, 24.5) ✅ |
| `level_ladder([0.43, 2.07], √2)` | 0.517, 0.732, 1.035, 1.464, 2.07 ✅ |
| `choose_level` and `tile_centres` known answers | ✅ |
| Grid + figure on a synthetic random-pixel GeoTIFF in UTM 43N | 5-panel figure produced ✅; the best tile held 75% of the square, which is how limitation 4 was found |

**Not checked:** anything on the real frames, the real satellite map or the real DEM; runtime on the remote PC; and whether the thermal and satellite views visually agree. Step 3's figures are the first such check.

## 7. Relation to earlier files

`tools/dinov3/option_b.py` and `visualise_footprints.py` model the **full distorted lens** (projecting the raw image border), use AGL = `alt`, and also include DINOv3 encoding and retrieval. The files here instead follow the notebook's preprocessing (undistort to the same K, DEM-based AGL) and stop at the grid, with no encoding. The two give **different squares and levels** for the same frame, so don't mix their `levels.json` files.

---

## 8. End-to-end inference: `infer.py`

Query → preprocessing → DINOv3 CLS token → coarse retrieval in a **Qdrant** vector database → `candidates.csv` with the
top-left corner of each top-K tile.

### Setup

```bash
python -m pip install "qdrant-client>=1.12"
docker run -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant   # server mode
```

Every script that talks to Qdrant takes `--qdrant-url http://host:6333` (server; API key from `$QDRANT_API_KEY`)
**or** `--qdrant-path DIR` (embedded, no server: fine for tests and small maps, slow for a big map), plus
`--collection` (default `sat_tiles`).

### What is stored (`vector_db.py`)

One collection holds all levels. One **point per tile**:

| Part | Content |
|---|---|
| vector | L2-normalised DINOv3 CLS token of the 256-px tile (`last_hidden_state[:, 0]`), cosine distance |
| `level`, `gsd_m`, `tile_px`, `tile_side_m` | scale: index level, m/px, tile size in px and metres |
| `tile_row`, `tile_col` | grid position at that level (row 0 = north, col 0 = west) |
| `top_left_lat`, `top_left_lon` | north-west corner, WGS84 |
| `top_left_E`, `top_left_N`, `centre_E`, `centre_N`, `crs` | the same in the map CRS (metres) |
| `centre_lat`, `centre_lon`, `centre_geo` | tile centre, WGS84 (`centre_geo` has a geo index for `--radius-m`) |
| `valid_fraction`, `map_id`, `model` | share of map data, map name (GeoTIFF stem), encoder used |

Point ids are `uuid5(map_id / gsd / row / col)`, so rebuilding or re-ingesting **overwrites** a tile instead of
duplicating it. Payload indexes: `level` (integer), `map_id` (keyword), `centre_geo` (geo).

Before this change the CLS tokens lived only in `L{k}_desc.npy` with positions in `L{k}_tiles.csv`, joined by row
order. Those files are still written by `build`, as a backup and for `ingest`.

### One-time: build the tiles into Qdrant

```bash
python tools/option_b/satellite_grid.py levels --out artifacts/option-b-index
python tools/dinov3/option_b.py build --work artifacts/option-b-index \
    --tif data-reference/small_sat_area/PNEO3_acq20260114_dela3b31007.tif --model artifacts/dinov3/model-sat \
    --qdrant-url http://localhost:6333
```

`build` writes `build.json`, `L{k}_desc.npy`, `L{k}_tiles.csv` and, with `--qdrant-url`/`--qdrant-path`, upserts
each level into the collection (`--recreate` empties it first, `--map-id` names the map).
If the tiles were already encoded, load them without re-encoding:

```bash
python tools/option_b/vector_db.py ingest --index artifacts/option-b-index --qdrant-url http://localhost:6333
python tools/option_b/vector_db.py info --qdrant-url http://localhost:6333
```

### Per frame

```bash
python tools/option_b/infer.py data-reference/d1/images/<frame>.png \
    --levels artifacts/option-b-index/levels.json --qdrant-url http://localhost:6333 \
    --model artifacts/dinov3/model-sat
```

1. Finds the frame's row in `metadata.csv` (default: next to the image; `--metadata` to override).
2. Runs `query_image_preprocessor.preprocess` (DEM-based AGL; `--dem none` or `--agl-m` as in Section 2) and saves
   everything to `<out>/preprocessed/`.
3. Reloads `north_up.npy` + `north_up_valid.png`, takes the largest fully valid north-up square and picks the
   finest level of `levels.json` whose GSD fits it into one tile.
4. Resamples the square to that GSD (multiple of 16 px, ≤ tile size), applies a 2–98 % stretch to 8-bit grey × 3,
   and encodes it with DINOv3 (the same `Encoder` as `option_b.py`) → CLS token; the image is saved as
   `<out>/query_square.png`.
5. Qdrant search filtered to `level == k` → top K (`--top-k`, default 3). `--radius-m R` adds a geo filter: tile
   centre within R m of (`lat_sc`, `lon_sc`). `--map-id` restricts to one map. `--exact` uses brute-force search
   instead of the approximate HNSW index (use it for evaluation, so recall is not mixed with index errors).

`infer.py` needs only `levels.json` and Qdrant: no `.npy`, tile CSV or GeoTIFF. It stops if the collection's GSD
for the chosen level differs from `levels.json` (the collection was built from another ladder) and warns if the
tiles were encoded with a different model.

Output in `<out>/` (default `artifacts/inference/<frame stem>/`): `candidates.csv` and `result.json`, one row per
candidate:

| Column | Meaning |
|---|---|
| `rank` | 1 = best |
| `level`, `gsd_m`, `tile_px`, `tile_side_m` | scale of the tile |
| **`top_left_lat`, `top_left_lon`** | **north-west corner of the tile, WGS84** |
| `cos` | cosine similarity |
| `tile_row`, `tile_col` | grid position at that level |
| `centre_lat`, `centre_lon` | tile centre, WGS84 |
| `uav_lat`, `uav_lon` | implied UAV nadir: tile centre minus the query square's offset from the nadir |
| `valid_fraction`, `map_id`, `point_id` | map data share, map name, Qdrant point id |
| `err_m`, `gt_inside_tile` | only with `--report-error` (reads `lat_gtruth`/`lon_gtruth` after the prediction) |

**Cutting the tile out of the map from the top-left corner.** The tile is a square of `tile_side_m` metres that is
axis-aligned in the **map CRS** (`crs` in `result.json`, EPSG:32643 for the dev map), not in lat/lon. To get its exact
extent, convert `top_left_lat/lon` to the map CRS and take `[E, E + tile_side_m] × [N − tile_side_m, N]`. A lat/lon
box built from the corner and a size would be slightly rotated and skewed (UTM grid convergence), so its far
corners would be off.

**Checked (embedded Qdrant, stub encoder, no real DINOv3 weights):**
- `ingest` of the real dev map grid (5 levels, 19,083 tiles, random 1024-d descriptors): per-level counts equal the
  tile tables; re-ingesting leaves the count at 19,083 (no duplicates).
- One real dev frame, real DEM: with a descriptor planted at the tile holding the ground-truth square, that tile
  came back at rank 1 (cos 1.000), with ground truth inside it and 8.9 m error, the same result as the earlier `.npy` path.
- `top_left_lat/lon` converted back to UTM equals `satellite_grid.py`'s independent `left`/`top` for every
  candidate to < 1 mm.
- `--radius-m 300` returned only tiles within 300 m. The pool held 51 tiles against 52 by UTM distance, because Qdrant
  measures great-circle distance and UTM scale differs slightly from 1.
- `option_b.py build --qdrant-path` on the real GeoTIFF (coarsest level, 437 tiles): every tile is in Qdrant, and a
  tile's own descriptor retrieves it.

**Not checked:** a Qdrant server (only embedded mode), HNSW (approximate) search on a big collection (embedded
mode is always exact), and real DINOv3 retrieval quality.
