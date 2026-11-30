# `option_b.py`: multi-scale tile retrieval with a valid-only query square

This file explains [`option_b.py`](option_b.py) block by block, with line numbers, so you can read the two side by side.

## 1. The idea in one paragraph

**Offline:** cut the satellite map into square tiles at several scales (levels), encode every tile with DINOv3, and save one vector per tile.

**At query time:**
1. Work out which part of the ground the thermal frame sees.
2. Keep only the largest north-up square that the frame fully covers (no black areas).
3. Pick the level whose metres-per-pixel fits that square into at most 256 px.
4. Render the square from the raw frame at exactly that scale and encode it.
5. Compare it only with tiles of the same level.

The best tile's centre, shifted back by the square's offset from the drone, is the position estimate.

```
           OFFLINE (PC)                                     QUERY (Jetson)
metadata.csv ──► levels ──► levels.json, frames.csv     frame.png + its metadata row
                               │                               │
satellite.tif ─► build ◄──────┘                       footprint → inscribed square
                  │                                    → choose level → render square
                  ▼                                    → DINOv3 CLS
      L{k}_desc.npy + L{k}_tiles.csv ────────────────► cosine vs level-k tiles → top-K
                                                       → best tile centre − square offset
                                                       → lat/lon  (results.csv)
```

## 2. Inputs, outputs and how to run it

| Sub-command | Reads | Writes (in `--work`, default `artifacts/option-b/`) |
|---|---|---|
| `levels` | `metadata.csv` (pose, altitude, camera) | `levels.json` (level GSDs + geometry settings), `frames.csv` (per-frame square and chosen level) |
| `build` | `levels.json`, satellite GeoTIFF, DINOv3 weights | `L{k}_desc.npy` (float16 `[n_tiles, 1024]`), `L{k}_tiles.csv` (tile centres), `build.json` |
| `query` | `levels.json`, `build.json`, `L{k}_*`, frames + metadata, DINOv3 weights | `results.csv` (estimate per frame), `topk.csv` (top-K tiles per frame: rank, grid row/col, bounds, cosine, error if ground truth), `query_views/` (the rendered query squares) |

```bash
python tools/dinov3/option_b.py levels --metadata data-reference/d1/images/metadata.csv
```
```bash
python tools/dinov3/option_b.py build --model artifacts/dinov3/model-sat --local-files-only
```
```bash
python tools/dinov3/option_b.py query --model artifacts/dinov3/model-sat --local-files-only --limit 20
```

**Dependencies:**
- `levels` needs only `numpy`, `pandas`, `opencv-python`, `pyproj` and `rasterio`.
- `build` and `query` also need `torch` and `transformers`, plus the gated DINOv3 weights. Use the environment from `tools/dinov3/README.md`.

**Units and conventions used everywhere:**
- Lengths are metres.
- GSD (ground sample distance) is metres per pixel.
- **N, E** are north and east offsets in metres from the point directly below the UAV (the nadir).
- Map coordinates are the GeoTIFF's CRS (coordinate reference system), UTM 43N (`EPSG:32643`) for the dev map.

## 3. Assumptions built into the code

1. **Flat ground at take-off height.** Height above ground = `alt`. Terrain is ignored, and with real relief the scale will be off.
2. **Attitude convention from the problem statement.** `R = Rz(yaw)·Ry(pitch)·Rx(roll)`, body FRD (forward-right-down) to world NED (north-east-down), angles in degrees. The camera is nadir at zero pitch/roll and rotated −90° about its axis: image right = UAV left, image down = UAV front.
3. **The supplied intrinsics and distortion coefficients are exact.** The lens is modelled with OpenCV's standard model (k1, k2, p1, p2, k3).
4. **The query and the tiles use the same encoder** (DINOv3, satellite-pretrained ViT-L by default). The single-channel thermal image is copied into 3 channels. Nothing is fine-tuned, so the thermal-to-EO appearance gap is untouched.
5. **Retrieval is coarse.** The answer is a tile centre, so the error can be up to about 0.7 × stride before any fine matching.

---

## 4. Line-by-line walkthrough

### Header and imports (lines 1–28)

| Lines | What it does |
|---|---|
| 1–17 | Module docstring: the three sub-commands, the assumptions, and that ground truth is used only for scoring. `--help` prints this text. |
| 19–21 | Standard library: `argparse` for the command line, `json` for the small config files, `Path` for paths. |
| 23–28 | `cv2` (OpenCV) for lens projection, polygon rasterising, morphology and resampling. `numpy` and `pandas` for arrays and tables. `pyproj.Transformer` for lat/lon ↔ UTM. `rasterio` reads the GeoTIFF; `Resampling.average` is area averaging, and `from_bounds` turns a box in metres into a pixel window. `torch` and `transformers` are **not** imported here, only inside `Encoder`, so `levels` runs without them. |

### Geometry (lines 31–113)

**`wrap` (33–35).** The CSV stores pitch and roll as 0–360°, so −8° is stored as 352°. `(a + 180) % 360 − 180` maps any angle into −180…180.

**`rot_x`, `rot_y`, `rot_z` (38–51).** These are the standard right-handed rotation matrices about x, y and z, taking degrees. Each converts to radians and precomputes cos and sin.

**`R_BODY_CAM` (53–54).** This 3×3 matrix converts camera axes into body axes. Camera axes follow OpenCV: x = image right, y = image down, z = viewing direction. Each **column** says where one camera axis points in body FRD:
- column 1, image right = (0, −1, 0) = body left
- column 2, image down = (1, 0, 0) = body forward
- column 3, optical axis = (0, 0, 1) = body down, so the camera looks straight down at zero pitch and roll.

**`camera(row)` (57–62).** Builds three things for one CSV row:
- `K` (59), the intrinsic matrix: focal lengths `fx, fy` and principal point `cx, cy`, all in pixels.
- `dist` (60), the distortion coefficients in OpenCV's order. The CSV columns are k1, k2, k3, p1, p2, so the order is changed here.
- `R` (61), which converts camera axes to NED: first camera→body (`R_BODY_CAM`), then body→NED (`Rz(yaw)·Ry(pitch)·Rx(roll)`). Pitch and roll are wrapped first. Yaw needs no wrap, since cos and sin don't care.

**`footprint(row, frame_wh, margin_px)` (65–79).** Finds where the edge of the image lands on the ground.
- 68: `x0, x1, y0, y1` are the edges of the usable image. `−0.5` and `w − 0.5` are the outer edges of the first and last pixel. `margin_px` pulls the border inward so that bad edge pixels count as invalid.
- 69–73: 100 points along each of the four edges, walked clockwise, giving 400 points (u, v) in raw image pixels.
- 74: get `K`, `dist`, `R`.
- 75: `cv2.undistortPoints` undoes the lens distortion. It turns each raw pixel into **normalised coordinates** (x, y): the direction the pixel sees, written as "x sideways and y down per 1 unit forward". This is the step that makes the footprint correct for this strongly barrel-distorted lens.
- 76: each normalised point becomes a 3-D ray `(x, y, 1)` in camera axes, then `R @` rotates it into NED. The result `rays` has 3 rows: N, E, D components.
- 77–78: if a ray's Down component is ≤ 0, it points at or above the horizon and never hits the ground, so stop with an error.
- 79: scale each ray until its Down component equals `alt`: `t = alt / D`, so the ground point is `(N·t, E·t)`. The result is an array of shape `(400, 2)` holding the (N, E) metres of the footprint outline relative to the nadir.

**`inscribed_square(ne, res_m)` (82–103).** Finds the largest north-up square that fits completely inside the footprint, by drawing the footprint as a raster.
- 84–88: make a grid of square cells of size `res_m`. Its origin is the footprint's west edge (`e0`) and north edge (`n0`), so grid row increases southward and column increases eastward. The grid is just large enough to hold the polygon.
- 89–90: convert the polygon to cell indices (column = (E − e0)/res, row = (n0 − N)/res), round to integers, and `cv2.fillPoly` paints the inside cells with 1.
- 91: erode once with a 3×3 kernel. That removes the outline cells themselves, which rounding can push slightly outside the true polygon. The result errs on the small side. `BORDER_CONSTANT, 0` means "outside the grid counts as outside the footprint". OpenCV's default would count the outside as inside, which would be wrong.
- 93–94: `fits(k)` erodes with a k×k kernel. A cell stays 1 only if the whole k×k block around it is inside, so any 1 left means "a k×k square fits here".
- 96–99: **binary search** for the largest k that fits. This works because if size k fits, every smaller size fits too.
- 100–101: among all positions where the largest square fits, take the one closest to their average position, so the square sits in the middle of the admissible area rather than at one end.
- 102: convert that cell back to the square's centre in grid units. OpenCV places a k×k kernel's anchor at `k // 2`, so the block starts at `r − k//2` and its centre is `+ (k − 1)/2`.
- 103: back to metres: centre N = `n0 − row·res`, centre E = `e0 + col·res`, side = `k·res`.

**`square_geometry(row, cfg)` (106–108).** Footprint plus inscribed square, using the settings stored in `levels.json`. The grid cell is `square_res_px` frame pixels at the image centre: `alt/fx` is one frame pixel's ground size at nadir, so the grid scales with altitude.

**`choose_level(levels, gsd_needed)` (111–113).** `levels` is sorted from fine to coarse. `np.searchsorted` returns the first index whose GSD is ≥ the needed GSD, which is the finest level at which the square still fits in `size` pixels. The tiny `1 − 1e-9` stops round-off from skipping a level that matches exactly. `np.minimum` clamps to the coarsest level if no level is coarse enough.

### Satellite map and encoder (lines 116–184)

**`stretch_to_uint8` (118–119).** Linear contrast stretch: `low` maps to 0 and `high` to 255, with values outside clipped.

**`SatMap.__init__` (123–131).**
- 124: open the GeoTIFF; rasterio reads lazily, so nothing is loaded yet.
- 125–126: choose the R, G, B bands from the file's colour labels (Pléiades Neo labels bands 1–3 as red, green, blue). `--rgb-bands` overrides this.
- 127–129: read the whole scene once at 1/32 resolution with area averaging, as a cheap sample.
- 130–131: per band, take the 2nd and 98th percentile over pixels that are not empty (all-zero means no data). These **scene-wide** limits are reused for every tile, so neighbouring tiles share one brightness mapping. A separate stretch per tile would invent contrast differences between tiles.

**`SatMap.read(E, N, side_m, px)` (134–141).**
- 136: the box `[E ± side/2] × [N ± side/2]` in map metres becomes a pixel window. It may be fractional; GDAL handles that.
- 137: read the window resampled to `px × px` with **area averaging**. Each output pixel is the mean of all source pixels under it, which is the correct way to downsample from 0.3 m/px and avoids aliasing.
- 138–141: mark pixels with no data, stretch each band to uint8, set no-data pixels to black, and return the tile plus its valid fraction.

**`tile_centres(lo, hi, side, stride)` (144–151).** Tile centres along one axis.
- If the map is narrower than one tile, there is one centred tile.
- Otherwise tiles start at `lo, lo + stride, …`, and one extra tile is added flush with the far edge so that edge is covered too. The last tile may then overlap its neighbour by more than 50%.

**`Encoder` (154–180).**
- 157–169: import torch and transformers only now. Pick the precision (`auto` = bf16 on GPUs that support it, else fp16, and fp32 on CPU), then load the image processor (resize and normalise with the checkpoint's own mean and std) and the model. `patch_size` (16 for DINOv3) is read so the query size can be rounded to a multiple of it.
- 171–180: one call encodes a list of same-sized images.
  - 175–176: the processor normalises the pixels. `size` is set to the image's own size, so it never stretches and only normalises.
  - 177–179: forward pass without gradients. `last_hidden_state[:, 0]` is the **CLS token**, DINOv3's whole-image vector (the tokens after it are register and patch tokens).
  - The vector is L2-normalised, so a dot product later equals cosine similarity.
- **Different sizes are fine.** DINOv3 uses rotary position embeddings (RoPE), so a 208×208 query and 256×256 tiles both work.

**`make_encoder` (183–184).** One place that builds the encoder from the command-line arguments.

### Rendering the query (lines 187–219)

**`render_square(img, row, centre_n, centre_e, gsd, px)` (189–205).** This is the inverse of `footprint`: for every output pixel, ask which raw pixel sees that piece of ground.
- 192: `K`, `dist`, `R`.
- 193–195: `ratio` is how many raw frame pixels fit into one output pixel. If above 1, the frame is being shrunk, so it is blurred first. The Gaussian σ = ½·√(ratio² − 1) adds just enough blur for the new pixel size. The ratio uses the centre-of-image pixel size `alt/fx` and is approximate toward the edges.
- 196–197: build a `px × px` grid of ground points spaced `gsd` metres apart, centred on the square. East increases to the right and north increases **up**, so `centre_n − off` makes row 0 the northernmost row. The output is therefore north-up, like the satellite tiles.
- 198: each ground point relative to the camera is (N, E, `alt`) in NED, with the camera at the origin and the ground `alt` metres down.
- 199: rotate into camera axes. `R` is camera→NED; its transpose `R.T` is NED→camera.
- 200: `cv2.projectPoints` projects the 3-D points through the **same lens model**, distortion included, giving the raw pixel (u, v) for each output pixel. Zero rotation and translation vectors are passed because the points are already in camera axes.
- 202–204: `cv2.remap` reads the raw frame at those fractional (u, v) positions with bilinear interpolation. Anything outside the frame becomes NaN.
- 204: also NaN for any point behind the camera, as a safety check. Because the square lies inside the footprint, no NaN is expected.

**`to_rgb(view, percentiles)` (208–212).** Thermal frames are 16-bit, non-radiometric, and their range changes from frame to frame. So each square gets its own 2–98 percentile stretch to uint8, computed only over finite pixels, then copied into 3 identical channels for the RGB encoder.

**`read_frame(path)` (215–219).** `IMREAD_UNCHANGED` keeps the 16-bit values; a plain `imread` would cut them to 8 bits. If the PNG has channels, the first one is used. Returns float32.

### Sub-commands (lines 222–342)

**`cmd_levels` (224–252).**
- 226–227: save the geometry settings into `cfg`. `query` reads them back from `levels.json`, so the query is cut **exactly** the way the levels were sized.
- 228–232: for each frame, compute the square and **gsd_needed = side / size**, the m/px that makes the square exactly `size` pixels wide.
- 234–239: the level ladder. Either your explicit `--gsd` list, or, starting from the coarsest needed GSD, keep dividing by `step` (√2) until the finest frame is covered. The count `n = floor(log(g_hi/g_lo)/log(step)) + 1` means:
  - every frame gets a level that is ≥ its need;
  - each frame's need is within one step of its level.
- 240–242: record each frame's level and `fill = needed / level`. A fill of 0.71 means the query is 71% of the tile's width; it is never above 1.
- 243–246: write `levels.json` and `frames.csv`.
- 247–252: print a summary per level: GSD, tile size in metres, frame count, altitude range and fill range.

**`cmd_build` (255–284).**
- 256–259: load the levels, open the map and load the encoder.
- 260–264: for each level, tile side = `size · gsd` metres and stride = `side · (1 − overlap)` (half a tile by default). Centres are listed along E and along N, with north first so row 0 is the top strip.
- 265–274: read each tile.
  - Skip it if less than `--min-valid` of it has map data (scene edges).
  - Otherwise queue it with its row, column, centre and valid fraction.
  - Encode in batches of `--batch-size`.
- 275–279: encode the last partial batch; save the vectors as float16 (half the disk space, harmless for cosine ranking) and the matching tile table.
  - **Row i of `L{k}_desc.npy` belongs to row i of `L{k}_tiles.csv`.**
- 280–283: `build.json` records the source file, CRS, bands, stretch limits, overlap, model and precision. That's needed to reproduce the build or check that a later query uses the same settings.

**`cmd_query` (287–342).**
- 288–301: load the settings, every level's vectors (converted to float32 for the dot product) and tile tables. Make the lat/lon ↔ map converters, load the encoder, read metadata (optionally only `--frames` or the first `--limit`), and create `query_views/`.
- 305–308: for one frame:
  - compute the square (centre offset `cn, ce` from the nadir, and side);
  - choose level `k`;
  - set the query size `px` = side / gsd rounded **down** to a multiple of the patch size, so the rendered area stays inside the square. It is at least one patch and at most `size`.
- 309–311: render the square, stretch it to RGB, and save it to `query_views/` so you can inspect it.
- 312: encode and compute cosine against **only level k's tiles** (one matrix-vector product).
- 313–317: optional `--radius-m` keeps only tiles within that distance of the supplied search point `lat_sc, lon_sc`. Off by default; the dev map is small.
- 318: the indices of the top-K tiles, best first.
- 319–321: **position estimate.** A matching tile is centred on the *square*, but the square's centre is `(ce, cn)` metres from the nadir. Subtracting that offset gives the point below the UAV. Then convert the best one to lat/lon.
- 322–325: record:
  - level, GSD, query size, square side and number of candidates;
  - best cosine;
  - **margin**: best minus second-best cosine, a cheap confidence signal (small = ambiguous);
  - the estimate.
- 326–329: **evaluation only**, if ground-truth columns exist:
  - the error of the top-1 estimate;
  - the best error among the top-K (does a right answer appear anywhere in the shortlist?);
  - the stride, for context, since retrieval alone can't beat about 0.7 × stride.
- 330–333: print one line per frame.
- 335–342: save `results.csv`. If ground truth exists, print the share of frames within each tolerance (25/50/100 m) for top-1 and top-K, and the median error.

**`main` (345–397).** The command line. `common` adds `--work` to every sub-command; `encoder_args` adds model, device, precision and stretch percentiles to `build` and `query`. Defaults that matter:

| Option | Default | Meaning |
|---|---|---|
| `--size` | 256 | Tile size in pixels, and the largest query size |
| `--step` | √2 ≈ 1.414 | Ratio between neighbouring level GSDs |
| `--frame-size` | 320 256 | Raw thermal frame width and height |
| `--margin-px` | 2 | Frame edge pixels treated as unusable |
| `--square-res-px` | 2 | Grid cell for the square search, in centre frame pixels (smaller = more precise, slower) |
| `--overlap` | 0.5 | Tile overlap; stride = half a tile |
| `--min-valid` | 0.5 | Drop tiles with less map data than this |
| `--top-k` | 10 | Shortlist length |
| `--radius-m` | off | Restrict candidates around (`lat_sc`, `lon_sc`) |

Lines 400–401 run `main()` when the file is executed directly.

---

## 5. Worked example (dev frame `9053fd83…`, 105 m altitude)

1. **Footprint:** pitch −7.6° and roll 1.7°, so the footprint is a tilted, corner-stretched quadrilateral around the nadir.
2. **Square:** the largest north-up square inside it is about 152 m wide, centred about 6 m north and 24 m west of the nadir.
3. **Level:** needed GSD = 152/256 ≈ 0.59 m/px. The finest level ≥ 0.59 is L1 = 0.705 m/px, tile side 180 m.
4. **Render:** 152/0.705 ≈ 215 px, rounded down to a multiple of 16 = **208 px**. The query is 208×208 at 0.705 m/px, covering about 147 m; the L1 tiles are 256×256 at 0.705 m/px, covering 180 m.
5. **Retrieve and estimate:** encode the query and compare it with the L1 tiles. If the best tile centre is (E_t, N_t), the estimate is (E_t + 24, N_t − 6).

## 6. Known limitations

- **Flat-ground scale.** Terrain above or below take-off changes the true scale, so the chosen level can be one step off. Querying neighbouring levels as well, or using a DEM (digital elevation model), would fix this.
- **The answer is a tile centre.** The error is up to about 0.7 × stride, roughly 45–180 m across the levels. Fine matching is still needed after this step.
- **Thermal vs optical.** A generic DINOv3 CLS token may not rank the right tile first; this is the main risk. Measure top-K hit rate per level before tuning anything else.
- **The query square is smaller than a tile** (fill 0.71–1.0). DINOv3 handles the size difference, but the tile contains extra content around the query. The overlap keeps at least one tile roughly centred on the square.
- **The level ladder is built from the dev metadata (≤ 351 m).** For other altitudes, pass `--gsd` explicitly or rebuild the ladder from that metadata.
- **No timing or memory measurements** for the Jetson Orin NX; nothing here has been profiled on it.
