# Plan: Reference-Map Tiling, Storage, Coarse Retrieval and Fine Localisation

> Project: UAV Visual Geo-Localisation Challenge (Inter-IIT Tech Meet 15.0, ideaForge), thermal (LWIR) UAV frame to satellite map.
> Owner of this part: Grivann Patwa. Generated 2026-10-31. Moment: **validate** (prototype in about 4 weeks; mid-point container is due at the end of week 4).
> Scope: (1) multi-resolution tiling of the satellite map, (2) storage of tile descriptors, (3) coarse retrieval, (4) keypoint/dense matching on top-K candidates, re-ranking, and the final WGS84 coordinate.
> Out of scope (other members): thermal pre-processing, the two DINOv2 encoders and contrastive training, final verification / accept-reject calibration. This plan defines the interfaces to those parts (Section 3).

Evidence labels used below: **(a)** established result with citation, **(b)** reasoning from first principles or from the problem statement, **(c)** speculation / to be tested.

---

## 0. How to read this file

Sections 1 to 2 are the review of the original plan; Section 2b records how each item was resolved after the team's clarifications (updated 2026-10-31). Sections 3 to 9 are the instructions for the coding agent. Section 10 lists open questions. Section 11 holds the agent rules, 12 reviewer objections, 13 the changelog, 14 sources. Section 15 records the latest verification and ADR-012, which takes precedence over conflicting earlier instructions. Section 16 records implementation status and ADR-013 (index manifest). Where Section 2b or a later ADR conflicts with an earlier section, the later ADR wins (ADRs are append-only, so earlier ADRs are kept unchanged).

---

## 1. Facts derived from the problem statement (verified numerically)

| Quantity | Value | Basis |
|---|---|---|
| Focal length in pixels | f = (320/2)/tan(46°) = 154.5 px (nominal; use supplied intrinsics) | (b) |
| Vertical FOV | about 79° | (b) |
| GSD = h/f | 0.65 m/px at h = 100 m; 19.4 m/px at h = 3000 m (about 30x) | (b), matches your numbers |
| Reference error sigma = sqrt(8² + (3·GSD)²) | 8.2 m at 100 m; 21 m at 1000 m; 58.8 m at 3000 m | statement |
| Query ground footprint (nadir) | 0.21 x 0.17 km at 100 m; 6.2 x 5.0 km at 3000 m | (b) |
| Points | <=1 sigma +10, 1-2 sigma +6, 2-4 sigma +3, 4-8 sigma 0, >8 sigma -20, no match 0 | statement |
| Break-even for answering | If errors are mostly either <=1 sigma or >8 sigma, answer only when P(<=1 sigma) > 20/30 = 0.67 | (b); with the +6 and +3 bands the true threshold is a little lower, compute it from a calibrated model |
| Time limit | 30 s per image on Jetson Orin NX 16 GB, 15 W | statement |
| Search region | true position within 5 km of the supplied point; reference region about 100 x 100 km | statement |
| Reference imagery | Airbus optical, 6 bands, not orthorectified. Six bands matches Pleiades Neo (deep blue, blue, green, red, red edge, NIR; 30 cm pan, 1.2 m multispectral at nadir) | (a) Apollo Mapping spec page; the exact product is **unconfirmed** |
| Attitude sensitivity | 1 degree of attitude error moves the nadir point by h·tan(1°): 1.7 m at 100 m, 52 m at 3000 m (about 0.9 sigma at 3000 m) | (b) |

---

## 2. Vulnerabilities and ambiguities in the original plan

> Historical record of the first review. Numbers in this section (3.25 M tiles, 384-d vectors, 256 px tiles, 640 GB, "23,200 tiles") are first-version figures; the current values are in Sections 2b, 4 and 5 and ADR-007 to ADR-011, which take precedence.

Ordered by expected impact on the score. "Fix" points to the section of this plan that implements it.

### V1. The UAV position is the nadir point, not the image centre (critical)
The camera is not gimbal-stabilised. With non-zero roll/pitch the image centre is displaced from the nadir by about h·tan(tilt) (for example 10° tilt at 3000 m is about 530 m, which is about 9 sigma). Ground truth is the GPS position, which is below the UAV.
**Fix:** rectify the query to a virtual nadir-looking, north-up camera at the same optical centre (Section 3.2). Then the virtual image centre is the UAV nadir by construction. Never report "tile centre" or "matched-image centre" as the answer.

### V2. The final coordinate must come from stage 4, not from the retrieved tile (critical)
At the 16 m/px level the tile stride is 2 km (50% overlap, 256 px tiles), so a correct-tile retrieval is only good to about 1 km, against sigma of 59 m. Retrieval only selects the place; the sub-tile offset must come from geometric alignment.
**Fix:** Section 6. Stage 4 returns the position; retrieval returns candidates and a prior.

### V3. Stage 4 needs pixels (or dense features) of the satellite map, and the original plan stores only CLS tokens (critical)
CLS vectors cannot be used for keypoint matching. Storing dense DINOv2 patch features for every tile is not feasible: 3.25 M tiles x 16x16x384 fp16 is about 640 GB (computed), more than the 512 GB SSD.
**Fix:** store a georeferenced multi-resolution pixel pyramid (Cloud-Optimised GeoTIFF, COG) and compute satellite dense features **on the fly** for the top-K windows only (Section 4.4, ADR-003).

### V4. Top-K from overlapping tiles is filled with near-duplicates (high)
With 50% overlap, the best tile's 8 neighbours also score highly. A top-K of 10 can be one place seen 10 times.
**Fix:** spatial non-maximum suppression (NMS) after cosine ranking: keep a candidate only if its centre is at least 0.75 tile footprints (1.5 strides) from every higher-ranked candidate (Section 5; corrected from 0.5 in the first version, because 0.5 footprints equals exactly one stride and would not suppress the 8 immediate neighbours).

### V5. Terrain and altitude reference: GSD is not known exactly (high)
"h" is altitude above the take-off point, not above ground level. If the ground under the UAV is 300 m higher than take-off and h = 1000 m, the true GSD is about 30% smaller than h/f. This breaks the single-level assumption and the "30x range" planning. The reference is also not orthorectified, so relief displacement exists in the map itself; a homography is only an approximation.
**Fix:** use the nearest level (default, matching the team's altitude-based level choice), keep the two neighbouring levels as a config option that is switched on only if the development set shows scale problems, and estimate scale in stage 4 (Section 6). Public DEMs (for example Copernicus GLO-30) are allowed if declared. Use a DEM for georeferencing and for an above-ground-level estimate (Section 4.1, ADR-006).

### V6. "Not orthorectified" means the pixel-to-lat/lon mapping is itself a task (high, unknown)
You asked how to map to accurate coordinates. If the reference arrives as raw/sensor geometry with rational polynomial coefficients (RPC), pixel coordinates are not geodetic until warped with a DEM. The 8 m floor in sigma only covers "errors teams cannot control".
**Fix:** a mandatory georeferencing step (Section 4.1) and a Question to organisers (Q1, Q2).

### V7. The 4x footprint statement is ambiguous
Your text says candidates cover up to 4x the query area. I see two possible meanings and the plan must pick one:
1. Scale mismatch: with level spacing of 2x in GSD, a query can be up to 1.41x off in linear scale from the nearest level (2x in area).
2. A fixed 224/256 px tile covers a different footprint than the query at that level.
**Fix:** define the tile footprint to equal the query footprint at the level's GSD, resample the query to the level GSD before encoding (so scale mismatch is removed, not tolerated), and separately define a **refinement window** of 2x tile side (4x area) around each candidate, which absorbs the half-stride localisation error (Sections 4.2, 6). This turns your "4x" into a deliberate design parameter.

### V8. Rotation and yaw reliability (high)
The tiles are north-up. The query is only comparable if rotated by yaw. The boresight calibration is explicitly not supplied, and yaw may be noisy (c). CLS tokens are not rotation invariant.
**Fix:** rectify to north-up using supplied yaw; add rotation augmentation (about +-15°) in encoder training (owner: encoder team); in stage 4 estimate a residual rotation; measure the yaw error distribution on the development set before trusting it (Task T7).

### V9. 2,400 tiny vector databases and boundary logic are unnecessary complexity (medium)
By my count a 5 km cell with a 5 km search radius touches 7 to 9 cells (8 at a cell corner, 9 at the centre, 7 at an edge), not "9 worst case, maybe fewer". Boundary tiles are handled by centre assignment, but that introduces edge errors (a tile centred in cell A may best match a query whose truth is in cell B, which is fine only if you always load the full 3x3).
More importantly, the candidate count is tiny: in a 5.5 km disc there are about 23,200 tiles at 0.5 m/px, 5,800 at 1 m, 1,450 at 2 m, 362 at 4 m, 90 at 8 m, 22 at 16 m (computed, 256 px tiles, 50% overlap). Exact brute-force cosine over a few thousand to tens of thousands of 384/768-d vectors takes well under a second on the Orin GPU or CPU. No ANN index and no vector-database server is needed.
**Fix:** one flat array per level, sorted by spatial cell (Z-order or simple row-major cell order) with an offset table; select tiles by distance to the supplied point (radius 5 km + margin), not by 3x3 cells. Same I/O benefit, 6 files instead of 2,400 (ADR-002).

### V10. Level-specific strategies (deferred)
Deferred by team decision (2026-10-31): this version uses one pipeline for all levels. See ADR-009.

### V11. CLS-only global descriptor is a weak retrieval baseline (medium, (a)+(c))
DINOv2-based place recognition (SALAD) adds learned aggregation of patch tokens, and ablating the global token alone costs only 0.4 R@1 in that paper (92.2 to 91.8 on MSLS validation), showing most of the signal is in the aggregated patch tokens (a). Aerial thermal-to-satellite with low texture is a different domain, so the size of the gain is (c) and must be measured.
**Fix:** keep CLS as the baseline; store an optional second descriptor (GeM- or SALAD-style aggregation of patch tokens) in the same record layout and A/B them (Section 4.3). This requires the encoder team to expose patch tokens.

### V12. Two towers: both run on the Jetson (medium; corrected 2026-10-31)
The first version assumed only the thermal tower runs on the Jetson. The team's design computes patch tokens online for the query and for the top-K satellite windows, so **both ViT-L towers run on the Jetson** (CLS vectors of the tiles are the only precomputed encoder output). The descriptor dimension must be identical for both (D = 1024). The allowed pre-processing window still permits adapting models on the final region (fully automatic, code frozen before release), a lever for the encoder team. Latency consequence: ADR-008.

### V13. Scale pyramid anti-aliasing (medium)
Build each level by area-averaging from the native GSD, not by nearest-neighbour or point sampling. The thermal query at 19 m/px is blurred by optics; a sharp 0.3 m-derived 16 m tile has different aliasing statistics. Match modulation transfer by applying a modest Gaussian low-pass to the tile or the query (parameter, tune on development set).

### V14. Unmatchable frames and the cost of wrong answers (high, shared with verification team)
A wrong answer is -20 and a perfect one +10. Over open water, cloud, haze, featureless terrain, a confident-but-wrong match is the dominant loss. Retrieval score alone is a poor confidence signal. My part must expose the features the verifier needs (Section 7).

### V15. Region edge and footprint spill (low)
When the supplied point is within 5 km of the region border, or at 3000 m where the footprint is 6 km, the window runs off the reference map. Pad with a validity mask; never let padding pixels act as texture.

### V16. Reproducibility and rule compliance (low, but disqualifying)
No network at evaluation, each image answered independently, no use of file order or names, all public data/models declared with licences (DEM, pretrained weights), and imagery deleted afterwards (derived indexes and weights may stay). The pipeline must be fully automatic between region release and the blind run.

### V17. Edge-compute feasibility is asserted, not measured (medium)
Papers report accuracy, rarely Orin NX 15 W latency. XFeat claims CPU real-time at VGA but the paper reports no Jetson numbers and says nothing about cross-modal matching (a). SCC-Loc (a thermal geo-localisation pipeline using DINOv2 retrieval then MINIMA-RoMa dense matching) reports no edge latency either (a). With a 30 s budget per image, the budget is generous, but dense matchers such as RoMa at fp32 on a 15 W Orin must be profiled before committing (Task T9).

---

## 2b. Resolution of review items (update 2026-10-31)

| Item | Team answer | Result in this plan |
|---|---|---|
| V1 nadir point | Pre-processing provides the nadir view | Ownership moved to pre-processing; contract in 3.2; acceptance test T3; ADR-011. Confirm north-up, GSD, mask (Q10) |
| V2 final coordinate from stage 4 | Not contested (the answer given for this item was the deferral of separate pipelines; treated as applying to V10) | Unchanged |
| V3 CLS only, pixels needed | Patch tokens computed online; DBs hold CLS only | Matches the design; ADR-008; both towers on the Jetson (V12 corrected) |
| V9 per-cell DBs | Keep the small DBs, wants details | Kept as per-cell plain shard files, with the corrected load rule (8 to 16 cells, not at most 9); ADR-007 |
| V4 near-duplicate top-K | Wants an explanation of the method | Kept; NMS radius corrected to 0.75 footprints; Recall@K with and without NMS is measured in T5 |
| V10 coarse-level strategy | Future work, keep out | Removed; ADR-009 |
| V7 "4x area" | Asked whether the query is 1/4 of the candidate | No fixed ratio: depends on S and on where h/f sits in the bracket; S = 336, ratios in 4.2; ADR-010 |
| V5 altitude/terrain | Considered obvious | Level chosen from altitude only; neighbouring levels are an option, default off |
| V14 evidence to verification | Will be provided | Unchanged (Section 7) |
| Doubts: disc offset, accurate attitude, ViT-L D = 1024, data not yet received, focal-length question to organisers | See Section 10 | Q5 resolved; Q6, Q8 partly; Q1 open; Q4 pending |

---

## 3. Architecture and interface contracts

### 3.1 Pipeline

```
 OFFLINE (any hardware, 24-48 h window)                         ONLINE (Jetson Orin NX, 30 s / image)
 -----------------------------------------                       --------------------------------------
 Airbus 6-band reference
   -> georeference (RPC + DEM) -> UTM mosaic                      thermal frame + metadata (h, yaw, pitch, roll)
   -> pixel pyramid, 6 levels, COG                                   -> [other team] undistort + normalise
   -> tile grid per level (S px, 50% overlap; S = 336 default)                      -> [other team] nadir north-up view at level GSD  (3.2)
   -> [other team] satellite encoder -> descriptors                  -> choose level from h/f (nearest in log scale)
   -> per-level, per-5-km-cell descriptor files (CLS, D = 1024)             -> [other team] thermal encoder -> CLS + patch tokens
                                                                     -> load cells inside R_load, disc filter, cosine, NMS  (5)
                                                                     -> top-K windows from COG pyramid (query extent + 1 stride margin)
                                                                     -> [other team] ViT-L patch tokens on windows; matcher -> transform (6)
                                                                     -> re-rank by geometric score -> position (E,N) -> WGS84
                                                                     -> evidence vector -> [other team] accept / "no match"
```

### 3.2 Geometry contract (rectification to a virtual nadir camera) (b)

**Ownership (updated 2026-10-31): the pre-processing team delivers the nadir view; this section is the contract they implement and the acceptance test (T3) I run on their output. It is not my module.** Open point to confirm with them (Q10): the "nadir view" must be north-up (yaw applied), rendered at the GSD of the level I request, with a validity mask, and with the image centre equal to the UAV nadir.

Derived from the statement; **must be unit-tested against synthetic views, signs are the most likely bug**.

- Frames: NED world (x=North, y=East, z=Down); FRD body (x=Forward, y=Right, z=Down); camera OpenCV-style (x_c right, y_c down, z_c forward/optical).
- Mount (from the statement): optical axis along body z (down); camera rotated -90° about its optical axis, so image-right = UAV-left = -y_body and image-down = UAV-front = +x_body. Right-handedness check: x_c × y_c = (-y_b) × (x_b) = +z_b = z_c.
  Hence R_bc (camera to body) = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]] (columns are x_c, y_c, z_c in body coordinates).
- Attitude: R_nb = Rz(yaw) · Ry(pitch) · Rx(roll), body to NED. So R_nc = R_nb · R_bc.
- Virtual camera (north-up, nadir): x_v = East, y_v = South, z_v = Down, so R_nv has columns East=(0,1,0), South=(-1,0,0), Down=(0,0,1) in NED.
- Rotation-only warp from the (undistorted) real image to the virtual image: x_v ~ K_v · R_vc · K⁻¹ · x_c, with R_vc = R_nv^T · R_nc. A pure rotation about the optical centre is **exact for any scene depth** (no parallax); only the footprint changes.
- K_v is chosen so that the virtual GSD equals the level GSD g_L: focal length f_v = h / g_L (pixels), principal point at the output image centre. The virtual image centre is then the UAV nadir.
- Pixels with off-nadir incidence angle above about 60° are masked (extreme stretch, and the horizon can enter at 3000 m with large roll).
- Output of this step: image, validity mask, and the metric transform: pixel (u, v) in the virtual image maps to (dE, dN) = ((u - cx)·g_L, -(v - cy)·g_L) metres from the nadir (note y_v points South).
- This assumes flat ground at height h below the UAV. Residual terrain error is handled by scale search in stage 4 and, optionally, the DEM (ADR-006).

Required unit test (T3): synthesise a camera view from the satellite map with a known pose (including roll/pitch and the -90° mount), run rectification, and verify that the recovered north-up image aligns with the map and the nadir pixel is at the image centre. Repeat with 4 yaw values and 4 tilts.

### 3.3 Interfaces to teammates (agree these in week 1)

| Interface | Provider | Consumer | Contract |
|---|---|---|---|
| `encode_sat_cls(tiles: [N,C,S,S]) -> [N,1024] float16, L2-normalised` (offline, batch) and `encode_sat_patches(window) -> [P,1024]` (online, top-K windows only, on the Jetson) | encoder team | tiling/index and stage 4 (mine) | ViT-L; S must be a multiple of 14 |
| `encode_thermal(img) -> (cls[1024], patch_tokens[P,1024])` | encoder team | retrieval and stage 4 (mine) | same normalisation as above; runs on Jetson via TensorRT or ONNX |
| `preprocess_thermal(raw16, meta, target_gsd) -> (nadir_img, mask)` | pre-processing team | retrieval and stage 4 (mine) | undistorted, intensity-normalised, rectified to the north-up nadir view at `target_gsd` (3.2); I validate it (T3) |
| `localise(img, meta, approx_latlon) -> Result` | **mine** | verification team | see 7.1 |
| `decide(Result) -> {match, lat, lon}` | verification team | entry point | consumes `Result.evidence` |

---

## 4. Offline stage: tiling and storage

### 4.1 Georeferencing and base mosaic (T1)
1. Read the organiser's data spec (end of week 1) and settle Q1, Q2, Q3.
2. Reproject to a metric CRS (UTM zone of the region, EPSG code detected from the region centre). All internal coordinates are UTM metres; convert to WGS84 only at the output (use `pyproj`, geodesic on WGS84).
3. If RPCs are provided with no orthophoto: orthorectify with GDAL/rasterio RPC warp using a declared public DEM. If an orthophoto is provided: skip and record that no further correction was applied.
4. Select the bands used for matching. Start with a luminance composite of red, green, blue plus a separate NIR channel retained; decide which representation to use after a small experiment with the encoder team (T4). Store 8-bit after percentile stretch; keep the original 16-bit mosaic only if the SSD budget allows (it usually does not at 0.5 m).
5. Record native GSD. If native GSD is 1.2 m, the 0.5 m level is an upsample and adds nothing; drop it and re-plan levels (config).

### 4.2 Pyramid levels and tiles (T2)
- Levels as **config**, default GSD = [0.5, 1, 2, 4, 8, 16] m/px (covers the 0.65 to 19.4 m/px range; worst mismatch to nearest level is 1.29x at the fine end and 1.21x at the coarse end, computed). Add the option of a sqrt(2) spacing (11 levels) for an ablation.
- Level image built by **area-averaging** from native resolution (V13), stored as a COG with internal 512x512 tiling and overviews off (the levels are explicit).
- Tile = S x S px at the level GSD, **S = 336 by default** (24 x 14, a multiple of the ViT patch size 14; 224 = 16 x 14 is the ablation alternative). Footprint = 336·g_L metres: 168 m, 336 m, 672 m, 1.34 km, 2.69 km, 5.38 km. Stride = S/2 (50% overlap). S and stride are config.
- Why 336 and not 224 (computed): the full query is 320 x 256 px at the query GSD; resampled to the level GSD it is 226x181 to 453x362 px depending on where h/f falls inside the level's bracket (boundaries at the geometric means 0.71, 1.41, 2.83, 5.66, 11.3 m/px). Query area over tile area is 0.82 / 1.63 / 3.27 for S = 224, but 0.36 / 0.73 / 1.45 for S = 336 (bracket low edge / centre / high edge). With S = 224 the query is usually larger than the tile, so the global descriptor would see only the middle part of what stage 4 will use. The descriptor input is always the centre S x S crop of the resampled nadir view (padded with the mask if the view is smaller).
- Example from the team: h/f = 6 selects the 8 m/px level. The query resampled to 8 m/px is 240 x 192 px, which is 0.31 of the S = 336 tile area (0.92 of an S = 224 tile). It is therefore **not** a fixed 1/4: the ratio depends on S and on where h/f falls in the bracket.
- Tile id = (level, row, col); centre in UTM stored in the index. Cell id = floor(E/5000), floor(N/5000) used only for I/O ordering.
- Counts for 100x100 km (computed, S = 336, 50% overlap): 1.42 M, 354 k, 88.6 k, 22.1 k, 5.5 k, 1.4 k tiles per level (0.5 to 16 m/px); 1.89 M total. For S = 224 the total is 4.25 M.

### 4.3 Descriptor store (T2, ADR-007)
Per level and per 5 km cell, two files (6 levels x 400 cells = 2,400 file pairs):
- `desc_L{level}_{i}_{j}.f16` : `[N, 1024]` float16 CLS descriptors, L2-normalised (ViT-L, D = 1024). A tile belongs to the cell that contains its **centre**.
- `meta_L{level}_{i}_{j}.bin` : fixed-width records `tile_id, centre_E, centre_N, valid_fraction`, same row order as the descriptor file.
- `grid_L{level}.json` : grid origin, cell size (5000 m), list of non-empty cells.
- Plain binary files, memory-mapped with `np.memmap`. **No database engine.**
- Optional second descriptor (V11): `desc2_...` with the same layout.
- Do not store tile pixels separately; pixels come from the COG pyramid.
- Total for all levels: 1.89 M tiles x 1024 x 2 B = 3.9 GB at S = 336 (8.7 GB at S = 224) (computed).
- Which cells to load online: Section 5, step 2.

### 4.4 What is stored vs computed online

| Artefact | Stored? | Size (computed) | Why |
|---|---|---|---|
| Global descriptors (CLS, D = 1024, optional aggregated) | yes | 3.9 GB (S = 336) | retrieval |
| Pixel pyramid (uint8) | yes | one band: 40 GB at 0.5 m, 10 GB at 1 m, 2.5 GB at 2 m, under 1 GB for the rest | stage 4 windows |
| Dense patch features for all tiles | **no** | about 2.2 TB (1.89 M tiles x 576 patches x 1024 x 2 B, computed) | too large; compute for the query and the top-K windows online |

If SSD storage becomes a tie-breaker concern (second tie-break criterion), JPEG- or WebP-compress COG blocks and drop the 0.5 m level when native GSD allows.

---

## 5. Online stage: coarse retrieval (T5)

1. Choose the level L whose GSD is nearest to h/f in log scale (boundaries 0.71, 1.41, 2.83, 5.66, 11.3 m/px; for example h/f = 6 selects the 8 m/px level). Request the nadir view from pre-processing at that level's GSD (3.2). Evaluating L-1 and L+1 as well is a config option, default off (V5).
2. Load cells (ADR-007): R_load = 5000 m + 0.71·stride + 500 m. Reason: the truth lies within 5 km of the supplied point (uniform over a disc, Q5), the best-matching tile centre lies within 0.71·stride of the truth, and 500 m is a safety margin. Load every per-cell shard whose square intersects the disc of radius R_load around the supplied point (8 to 16 cells, not 9 at most; table in ADR-007), concatenate, then keep only tiles whose centre is inside that disc.
3. Exact cosine similarity: `S = D_query · D_tiles^T` (float16 on GPU, float32 accumulate). At most about 42 k rows are loaded (0.5 m level, S = 336, 12 cells) and about 14 k remain after the disc filter, so no ANN index.
4. Spatial NMS (V4): sort by score; accept a candidate only if its centre is at least 0.75·footprint (1.5 strides) from every accepted candidate; stop at K (config; default 10 for retrieval metrics, the number passed to stage 4 is set by profiling, ADR-008). Keep the score and the margin to the next different place.
5. One pipeline for all levels (ADR-009): retrieve, then verify with stage 4. No level-specific strategies in this version.

6. Return for each candidate: tile id, centre, similarity, rank, level.

---

## 6. Online stage: fine localisation and re-ranking (T6, the hardest part)

### 6.1 Why this is easier than it looks
After rectification (3.2) the unknown is mostly **a translation** (plus small residual rotation and scale). You do not need a general homography. That motivates two complementary methods; implement both and compare.

### 6.2 Method A: dense-feature correlation (baseline, robust on low texture)
1. Take the refinement window from the COG pyramid at level L: the query's footprint in level pixels (226 to 453 px wide depending on h/f inside the bracket) plus 1 stride of margin on every side, centred on the candidate centre, with a validity mask. That is about 560 to 790 px wide, 3.4 to 7 times the query area (computed, S = 336); this is the deliberate form of the earlier "4x" statement.
2. Compute patch-token maps of the nadir query and of the window with the encoder team's ViT-L towers, online, for the top-K windows only (CLS vectors are the only precomputed encoder output). Fall back to frozen DINOv2 ViT-L if the tuned towers are not ready. Normalise features per location.
3. Compute normalised cross-correlation of the query feature map over the window feature map (FFT or `conv2d`, with mask). Evaluate a small grid of rotation (+-yaw_err in 2° steps) and scale (+-15% in 3 steps) hypotheses (config).
4. Peak location gives the offset; record **peak value, second-peak value (outside an exclusion radius), and peak-to-sidelobe ratio**. The ratio is the most useful confidence feature for the verification team. (The competition cover shows a correlation curve annotated "PEAK 0.93 / 2nd 0.31", which suggests the organisers have this kind of evidence in mind, an inference (c).)
5. Sub-pixel refinement of the peak by parabolic fit, then convert to metres via the metric transform of 3.2.

### 6.3 Method B: learned cross-modal matcher plus robust geometry
1. Run a cross-modal matcher between the rectified query and the window. Candidates, in order of preference to benchmark:
   - **MINIMA-RoMa** (dense; MINIMA fine-tunes matchers on synthetically generated infrared/depth/normal modalities; reports pose AUC@5° 37.45 on the real RGB-IR set METU-VisTIR against 25.61 for plain RoMa, and 44.68 vs 40.50 zero-shot on remote sensing) (a).
   - **MINIMA-LightGlue** (sparse; much cheaper; same table gives 19.14 vs 2.17 for plain LightGlue) (a).
   - **XoFTR** (semi-dense, built for thermal-visible matching) (a).
   - Plain SIFT/ORB will not work cross-modal: STHN reports failure rates of 99.6% for SIFT+RANSAC and 82.6% for ORB+RANSAC on thermal-to-satellite (a).
2. Estimate a **similarity transform** (rotation, scale, translation: 4 DoF) with MAGSAC++ or RANSAC, not a full homography (V5, fewer DoF is more stable with few inliers). Keep the homography as an option when inliers are many and well spread.
3. Evidence per candidate: inlier count, inlier ratio, spatial spread of inliers (convex-hull area over window area), mean reprojection error, estimated scale and rotation (must be plausible: scale within 0.6 to 1.6, rotation within yaw error bound), and agreement with Method A's offset.
4. The nadir is already the virtual image centre, so the position estimate is `centre_of_query_in_window -> map coordinates` through the fitted transform.

### 6.4 Re-ranking (T6)
- Score each of the K candidates by a geometric score (inliers or correlation peak ratio, penalised for implausible scale/rotation), **not** by retrieval similarity. Retrieval rank is a weak prior only.
- Cross-candidate consistency: if two surviving candidates give positions closer than sigma, merge them (average, weighted by evidence); if two distinct places both score well, flag **ambiguity** (strong reason to decline).
- Multi-level consistency: results at L-1, L, L+1 should agree on the position within a few sigma; disagreement is evidence of wrong match or wrong scale.
- Early exit: stop trying more candidates once one has very strong evidence and the others are weak, to save time. Budget: hard wall-clock guard at 25 s total; on timeout return the best result so far, flagged `timeout`.

### 6.5 Output
`Result` object (7.1). Position in UTM converted to WGS84 with `pyproj`; error handling: any exception returns a no-match record, never crashes the batch.

---

## 7. Evidence for the accept / reject decision (shared interface)

### 7.1 `Result`
```
position_E, position_N, lat, lon
candidates: list of {level, tile_id, retrieval_score, rank, geometric_score, inliers, inlier_ratio,
                     inlier_spread, residual_px, scale, rotation_deg, peak, second_peak, psr, position_E, position_N}
evidence: {top1_geometric_score, top2_geometric_score, margin, n_consistent_candidates,
           multi_level_agreement_m, retrieval_margin, valid_fraction_of_query, altitude_m, gsd_m, timeout:boolean}
```

### 7.2 Calibration (owner: verification team, but I supply the harness, T8)
- Accept only when the estimated probability of error <= 1 sigma exceeds the break-even from the actual score table (about 0.67 under a two-outcome approximation; compute the exact threshold by maximising expected points on the development set).
- Use a simple calibrated model (logistic regression or isotonic regression) on 5 to 10 evidence features. Beware that the development set is small and from a different region than the blind region; be conservative and report the sigma-binned results per altitude band.
- Never tune on the blind region (not allowed after release).

---

## 8. Tasks for the coding agent (ordered, with acceptance tests)

Each task lists its deliverable, how to check it, and its dependencies. Four-week schedule is a target; the mid-point container is due at the end of week 4.

| ID | Task | Deliverable | Acceptance test | Depends | Week |
|---|---|---|---|---|---|
| T0 | Repo skeleton, config system, deterministic seeds, logging | `geoloc/` package, `config.yaml`, `Dockerfile` skeleton on the Jetson base image | `make test` runs; Docker builds on the target base image | none | 1 |
| T1 | Georeference + mosaic | `build_mosaic.py` | Round-trip: known GCP-like points map to UTM within the supplied tolerance; CRS recorded | spec (Q1-Q3) | 1 |
| T2 | Pyramid, tiling, descriptor store | `build_pyramid.py`, `build_index.py`, `store.py` | Tile count equals formula; every tile lands in the shard of its centre; `load_cells(p, R_load)` returns exactly the tiles whose centre is within R_load (property test with random p, including near cell corners and region edges); loading all needed shards takes < 100 ms warm for 42 k rows | T1, encoder API stub | 1-2 |
| T3 | Nadir-view acceptance test (rectification is owned by pre-processing) | `test_nadir_contract.py` | Synthetic-view test from 3.2 run on their module: centre error < 1 px, rotation error < 0.5° across yaw/tilt grid; output is north-up, at the requested GSD, mask present | pre-processing module | 1-2 |
| T4 | Synthetic evaluation set | `make_synth.py`: render pseudo-queries from the reference at random pose/altitude/yaw/tilt with ground-truth position, optional EO-to-thermal-style intensity transform | Covers h from 100 to 3000 m, roll/pitch up to configured max; ground-truth in metres | T1, T3 | 2 |
| T5 | Coarse retrieval | `retrieve.py` | Recall@K (a hit = a candidate whose tile covers the truth) per level on the synthetic set; NMS verified (no two candidates closer than 0.75 footprint); Recall@K with and without NMS; latency report | T2, T4 | 2-3 |
| T6 | Fine localisation (A and B) and re-ranking | `match_corr.py`, `match_learned.py`, `rerank.py` | Median error and %<=1 sigma/2 sigma/4 sigma per altitude band on synthetic and development sets; ablation A vs B vs A+B | T3, T5 | 2-4 |
| T7 | Development-set diagnostics | `diagnostics.ipynb` or script | Sanity check only (organisers state the attitude is accurate; the PDF says exact boresight is not supplied): residual rotation and scale between rectified frames and the map, GSD sanity, thermal intensity stats | dev set (end of week 2) | 3 |
| T8 | Scoring harness | `score.py` implementing the exact scoring table | Reproduces the statement's worked example (+10 up to 17 m, -20 above about 138 m at 1000 m; see note below), unit-tested at every band boundary | none | 1 |
| T9 | Jetson profiling | `profile_orin.py`, TensorRT/ONNX export of matcher and encoders | Per-stage latency at 15 W, peak memory, ViT-L forward time for the query and for one window, then choose K (ADR-008); end-to-end < 25 s p99 | T5, T6 | 3-4 |
| T10 | Single entry point and container | `entrypoint.py REF_DIR IN_DIR OUT_CSV`, Dockerfile | Processes images sequentially in listed order; one row per image; never raises; no network calls (checked by running with network disabled) | all | 4 |
| T11 | Technical report sections for this part | `report_tiling_retrieval.md` | Lists data, DEM, pretrained models and licences; benchmarks; known limitations | all | 4 |

Note on T8: the statement says "at 1000 m sigma is about 17 m". With f = 154.5 px (nominal intrinsics) the computed sigma at 1000 m is 21 m. The 17 m figure corresponds to a different f (the statement's own example, possibly with the supplied intrinsics). Use the supplied intrinsics and flag the difference to the organisers (Q4). The harness must read f from the metadata, not hard-code it.

---

## 9. Architecture decisions, stack and cost

### Use Now
- **Python, NumPy memmap, PyTorch (with TensorRT/ONNX export for the Jetson).** Role: everything. Why now: team of several, prototype phase. When to replace: a stage exceeds the 25 s budget after optimisation.
- **GDAL/rasterio + pyproj.** Role: georeference, COG pyramid, geodesy. Why now: the reference is not orthorectified; these are the standard tools. When to replace: not expected.
- **Per-level, per-5-km-cell descriptor shard files (memmap), D = 1024 (ADR-007).** Role: vector store. Why now: the team's chosen layout; at most about 42 k rows are loaded and about 14 k remain after the disc filter, so exact search is fast. When to replace: candidate set exceeds about 500 k after filtering, or opening the 8 to 16 shard files costs more than 50 ms per query on the Jetson.
- **Pixel pyramid as COG.** Role: windows for stage 4. When to replace: SSD tie-break pressure, then compress or drop the finest level.
- **DINOv2 features (frozen backbone for Method A fallback) and a cross-modal matcher (MINIMA-RoMa, MINIMA-LightGlue, XoFTR; benchmark).** Role: fine localisation.
- **MAGSAC++/RANSAC similarity estimation (OpenCV or poselib).** Role: robust geometry.

### Add Later
- **ANN index (HNSW or IVF via FAISS)**: add when the post-filter candidate count exceeds about 500 k or exact search exceeds 500 ms on the Jetson. Not now because the largest candidate set is about 14 k after the disc filter (42 k rows loaded).
- **Second global descriptor (patch-token aggregation, SALAD- or GeM-style)**: add when Recall@10 of CLS-only is below 90% on the development set at levels 0.5 to 2 m.
- **DEM-aided scale and relief correction**: add when development-set error correlates with terrain height (residual scale estimates differ from 1 by more than 15% on more than 10% of frames).
- **Multi-hypothesis tracking over levels**: add if multi-level disagreement is frequent (more than 10% of frames).
- **Test-time augmentation over rotation and scale** in retrieval: add if Recall@K improves by more than 3 points.

### Don't Use Now
- **A vector database engine or server (Milvus, Qdrant, Chroma, pgvector, one engine instance per cell).** Reason: at most about 42 k vectors loaded per query; exact search in memory is faster than any network or process hop; engines add startup time, storage and failure modes. The per-cell layout itself is allowed, as plain files (ADR-007). Reconsider when post-filter candidates exceed 500 k.
- **Per-altitude-band separate pipelines and exhaustive dense correlation over the whole search area.** Reason: deferred by team decision (ADR-009). Reconsider when the development set shows the 8 and 16 m/px levels clearly worse than the finer ones.
- **Storing dense patch features for all tiles.** Reason: about 2.2 TB at ViT-L, S = 336 (earlier figure of 640 GB assumed a 384-d, 256-patch model). Reconsider never; compute online for the top-K.
- **Full homography as the only geometric model.** Reason: unstable with few inliers and the reference is not orthorectified. Reconsider when inliers are plentiful and well spread.
- **Classical SIFT/ORB as the primary matcher.** Reason: fails cross-modal (STHN reports about 83 to 99.7% failure). Reconsider only as a sanity baseline.
- **Cloud services or runtime downloads.** Reason: forbidden at evaluation.

### ADRs
- **ADR-001, multi-level tiles, levels as config.** Choice: 6 levels at 2x spacing by default. Why: query GSD spans about 30x; nearest-level mismatch is at most 1.41x after the query is resampled to the level GSD. Tradeoff: more storage and 3x online encodes if we search L-1, L, L+1. Revisit when: ablation shows sqrt(2) spacing gains more than 3 points of Recall@K.
- **ADR-002, flat sorted files with a radius query instead of per-cell databases.** Choice: one file per level, spatial offset table. Why: removes boundary bookkeeping and 2,400 files. Tradeoff: slightly more code in the store. Revisit when: partial updates of the map are needed.
- **ADR-003, descriptors stored, dense features computed online.** Why: 640 GB vs 2.5 to 5 GB. Tradeoff: extra compute for top-K windows (K windows x one encoder pass). Revisit when: profiling shows the encoder pass dominates the 30 s budget.
- **ADR-004, rectify to a virtual nadir north-up camera before encoding.** Why: yields the nadir position, removes scale and rotation mismatch, and makes stage 4 mostly a translation problem. Tradeoff: depends on attitude and yaw accuracy, which are not guaranteed (calibration not supplied). Revisit when: T7 shows yaw or attitude errors over a few degrees, then add rotation search wider or learn rotation-invariant descriptors.
- **ADR-005, candidate re-ranking by geometric evidence, not retrieval score.** Tradeoff: needs a matcher on K candidates (latency). Revisit when: latency forces K down; then lean more on retrieval margin.
- **ADR-006, DEM optional.** Public DEM (declared, licence checked) used offline for orthorectification and optionally for above-ground-level scale. Revisit when: Q1 shows the reference is already orthorectified.

### ADR-007: Per-cell shard files instead of one flat file per level (supersedes the storage layout of ADR-002)
- **Choice:** one pair of plain files per (level, 5 km cell): 6 levels x 400 cells = 2,400 pairs. A tile belongs to the cell containing its centre. Online, load every cell whose square intersects the disc of radius R_load = 5000 m + 0.71·stride + 500 m around the supplied point, concatenate, filter to the disc, then cosine-rank. No database engine.
- **Why:** the team prefers small shards; they are small enough (computed, S = 336, D = 1024, fp16): the largest load is 87 MB at 0.5 m/px, 22 MB at 1 m, 5 MB at 2 m, under 2 MB for the coarse levels. ADR-002's argument against a database server still stands, and this layout keeps its benefit (touch only the needed part of the map).
- **Correction to the original assumption ("9 cells worst case"):** the tile is owned by its centre, so the best tile for a query can have its centre outside the 5 km disc by up to 0.71·stride (stride is up to 2.7 km at the 16 m/px level), plus the safety margin. Cells touched per query (min / mean / max over random supplied points, computed): 0.5 m: 8 / 9.3 / 12; 1 m: 8 / 9.5 / 12; 2 m: 8 / 9.7 / 12; 4 m: 9 / 10.3 / 13; 8 m: 9 / 11.4 / 14; 16 m: 9 / 13.8 / 16. Always load by this rule, never a fixed 3x3 block.
- **Tradeoff:** more files (2,400 pairs) and slightly more loading code than one file per level; at the coarse levels a cell holds only 3 to 55 tiles, so file-open time dominates.
- **Revisit when:** opening the shards for one query costs more than 50 ms on the Jetson (then pack each level into one file with a cell offset table, same contents).

### ADR-008: Both ViT-L towers run online; only CLS vectors are precomputed
- **Choice:** CLS descriptors of all tiles (D = 1024) computed offline with the satellite tower. Patch tokens are computed online for the nadir query (thermal tower) and for the top-K refinement windows (satellite tower), both on the Jetson.
- **Why:** dense tokens for all tiles would be about 2.2 TB; the team's design needs tokens only for K windows.
- **Consequences:** per image, 1 thermal forward pass plus K satellite forward passes on windows of about 560 to 790 px (about 40 x 35 to 56 x 50 patches, several times the cost of a 224-px forward pass). Back-of-envelope (c): of the order of seconds for K = 5 to 10 at ViT-L fp16 on Orin NX at 15 W, so the 30 s budget is probably met but is not guaranteed; Task T9 sets K by measurement. Input sizes must be multiples of 14. Offline encoding of 1.89 M tiles with ViT-L is probably a few GPU-hours on one data-centre GPU (c), well inside the 24 to 48 h window.
- **Tradeoff:** two large models in Jetson memory (about 0.6 GB each in fp16, fine) and the latency above.
- **Revisit when:** p99 end-to-end latency exceeds 25 s at K = 5; then reduce K, cache overlapping window tokens, or ask the encoder team for a smaller satellite tower for stage 4.

### ADR-009: One pipeline for all levels; level-specific pipelines deferred
- **Choice:** the same retrieve-then-verify pipeline for every level from 0.5 to 16 m/px. Two separate pipelines (0.5 to 4 and 8 to 16 m/px) and exhaustive correlation over the whole search area are future work, not in this version.
- **Why:** team decision; keeps the first prototype small before the end-of-week-4 container.
- **Tradeoff:** at 8 and 16 m/px the candidate set is tiny (72 and 24 tiles in the disc at S = 336), so retrieval adds little there; accepted.
- **Revisit when:** development-set accuracy within 2 sigma at the 8 and 16 m/px levels is more than 15 points below the finer levels.

### ADR-010: Tile size, level selection, descriptor input, refinement window and NMS radius
- **Choice:** S = 336 px (multiple of 14), stride S/2. Level = nearest GSD to h/f in log scale (boundaries 0.71, 1.41, 2.83, 5.66, 11.3 m/px). Descriptor input = centre S x S crop of the nadir query resampled to the level GSD. Refinement window = query footprint + 1 stride per side. NMS radius = 0.75 tile footprints.
- **Why:** with S = 224 the query is 0.82 to 3.27 times the tile area, so the global descriptor would see only part of the view stage 4 uses; with S = 336 the ratio is 0.36 to 1.45. The 0.75 radius suppresses all 8 neighbours of a tile (at 1 and 1.41 strides) while the refinement window already covers them.
- **Tradeoff:** S = 336 costs about 2.4 times the tokens of S = 224 per forward pass, but gives 2.25 times fewer tiles.
- **Revisit when:** the ablation over S in {224, 336, 448} shows another size better by more than 3 points of Recall@K at the same latency.

### ADR-011: Nadir rectification owned by pre-processing; small residual search kept in stage 4
- **Choice:** pre-processing delivers the north-up nadir view at the requested GSD (Section 3.2). Stage 4 still searches a small residual rotation (+-3 deg) and scale (+-10 %).
- **Why:** the organisers say the attitude is accurate, but the problem statement says only the nominal mount is given and boresight calibration and lever arm are not supplied; the residual search is cheap insurance. 1 degree of error is about 0.9 sigma at 3000 m.
- **Tradeoff:** a little extra compute in Method A (a small grid) and a dependency on another team's correctness (checked by T3).
- **Revisit when:** T3 and T7 show residual rotation under 0.5 degrees and residual scale under 2 percent on the development set; then drop the search.

### Cost estimate
- **Monthly now:** zero cloud cost beyond a GPU workstation for offline building; storage on the Jetson 512 GB SSD: descriptors 3.9 GB (S = 336, D = 1024; 8.7 GB at S = 224) plus pyramid roughly 15 to 60 GB (depending on bands and the 0.5 m level) plus Docker image.
- **Offline compute estimate (c):** encoding 1.89 M tiles (S = 336) with a ViT-L on one modern data-centre GPU probably takes a few hours; georeferencing and pyramid building of an 80 to 250 GB mosaic is I/O bound, plan for several hours. Measure in T2.
- **Cost traps:** storing 6 bands at 0.5 m (about 240 GB at 8-bit), re-encoding all tiles after every encoder change, loading COG windows with cold SSD cache on the Jetson, a dense matcher at fp32 on 15 W.

---

## 10. Open questions (resolve first; each changes the design)

| ID | Question | Why it matters | Ask |
|---|---|---|---|
| Q1 | Is the reference an orthophoto, or sensor-geometry imagery with RPCs? Which CRS and pixel size? | Georeferencing accuracy (V6) and whether a DEM is needed | **Open: reference data not received yet** (2026-10-31); T1 stays blocked on it |
| Q2 | Which product and native GSD (Pleiades Neo is 30 cm pan / 1.2 m MS)? Are bands pan-sharpened? | Decides whether the 0.5 m level is real and which bands to use | organisers |
| Q3 | Is a DEM allowed and is any supplied? Which licence? | V5, ADR-006 | organisers (statement permits public DEMs if declared) |
| Q4 | The statement's "sigma is about 17 m at 1000 m" does not match f = 154.5 px (21 m). What f is in the supplied intrinsics? | Scoring harness and level selection | organisers |
| Q5 | Is the 5 km offset uniform in a disc or a square? | Retrieval radius R | **Resolved: uniform over a disc** (ADR-007 uses a disc) |
| Q6 | What are the maximum roll and pitch, and the expected yaw accuracy of the logged attitude? | Rectification validity, rotation search range | **Partly resolved:** organisers say attitude is "completely accurate"; the PDF still says the exact boresight is not supplied, so ask whether "accurate" includes the camera mount (ADR-011); roll/pitch limits still unknown |
| Q7 | Do the development images come with GPS ground truth, and how many, at which altitudes, day and night? | Calibration, synthetic-versus-real gap | organisers, end of week 2 |
| Q8 | What descriptor dimension D, tile size S and input channels will the encoders use? Will they expose patch tokens? | Store layout, Method A | **Partly resolved:** ViT-L, D = 1024; patch tokens exposed for the top-K candidates (and the query); still open: input size S (multiple of 14) and input channels |
| Q9 | Is lever-arm and boresight offset negligible against sigma? | Floor on achievable accuracy at low altitude (sigma = 8.2 m at 100 m) | organisers |
| Q10 | Does the pre-processing team's "nadir view" come north-up, at a GSD I can request, with a validity mask and the image centre at the UAV nadir? | Section 3.2 contract; otherwise I must add an adapter | pre-processing team |
| Q11 | Which input size S does the encoder team want for tiles and windows (336 recommended, 224 alternative)? | Tile counts, footprint ratios, latency | encoder team, with the ablation in T5 |

---

## 11. Rules for the coding agent

- DO build every tile and window from the pixel pyramid with the same georeferenced transform; DO NOT use pixel coordinates without the transform.
- DO convert to WGS84 only at the final output, with a geodesic library; DO NOT approximate metres per degree.
- DO take the query from the pre-processing team's north-up nadir view (3.2) and run T3 on it; DO NOT re-implement rectification here, and DO NOT report the original image centre as the position.
- DO load per-cell shards by the rule R_load = 5000 m + 0.71·stride + 500 m (ADR-007) and filter to the disc; DO NOT load a fixed 3x3 block of cells.
- DO apply spatial NMS before choosing top-K; DO NOT allow candidates closer than 0.75 tile footprints.
- DO store descriptors as plain per-cell binary shard files (ADR-007); DO NOT add a vector-database engine or server, or an ANN index, unless a trigger in this plan is met.
- DO NOT store dense patch features for all tiles; compute patch tokens online for the query and the top-K windows only.
- DO NOT implement level-specific pipelines or exhaustive correlation over the search area in this version (ADR-009).
- DO choose K from the Jetson profile (T9), and DO NOT let the sum of stage latencies exceed the 25 s guard.
- DO re-rank by geometric evidence, and DO NOT treat the retrieval similarity as a confidence value.
- DO read intrinsics, altitude and attitude from the metadata for every image; DO NOT hard-code f = 154.5 px.
- DO keep levels, tile size, stride, K, margin, search grids and thresholds in `config.yaml`; DO NOT scatter constants in code.
- DO make every stage deterministic (fixed seeds, documented RANSAC iterations) and log per-stage latency.
- DO treat every exception and every timeout as "no match" for that image; DO NOT crash the batch, and DO enforce a 25 s wall-clock guard per image.
- DO process images independently and in the listed order; DO NOT share state between test images, and DO NOT read file names, timestamps or order as signals.
- DO NOT access the network at run time; DO list every public dataset, DEM and pretrained weight with its licence in the report.
- DO NOT tune on the blind region after it is released; all code, weights and configuration are frozen before release.
- DO test on synthetic views with known pose before trusting any real result; a result that looks too good (for example, sub-metre median error at 3000 m) is a bug hypothesis first (check for the query having been cut from the same pixels as the tile, data leakage, or a coordinate-sign error). Falsify by shifting the supplied point by a random offset and checking the answer does not move.
- Report per-altitude-band metrics (<=1, 2, 4, 8 sigma, no-match rate, points per answered image); never report only the mean.

---

## 12. Reviewer objections to pre-empt (strongest first)

1. "Retrieval on CLS tokens trained on synthetic thermal will not transfer to real night thermal." Mitigation: geometric re-ranking of the top-K, evaluation on the real development set, and the option of a patch-aggregated descriptor.
2. "The nadir/attitude assumption fails without boresight calibration." Mitigation: T7 diagnostics, residual rotation search, wider rotation hypotheses, and reporting the sensitivity (1° is about 0.9 sigma at 3000 m).
3. "The reference is not orthorectified, so a planar transform is wrong." Mitigation: DEM-aided georeferencing if allowed; report relief-induced error as a known limitation.
4. "Latency on a 15 W Orin is unmeasured." Mitigation: T9 profiling before the mid-point container.

---

## 13. Changelog

| Date | Reason | Changes |
|---|---|---|
| 2026-10-31 | Initial generation | First version from the problem statement and the original four-step plan |
| 2026-10-31 | Team clarifications | Pre-processing owns the nadir view (3.2, T3, ADR-011); per-cell shard files kept (ADR-007, 4.3, Section 5); D = 1024 and both ViT-L towers online (ADR-008, V12); level-specific pipelines deferred and V10 removed (ADR-009); S = 336, window, level selection (ADR-010, 4.2); corrected NMS radius 0.5 to 0.75 footprints; open questions Q1, Q5, Q6, Q8 updated, Q10 and Q11 added. ADR-001 to ADR-006 unchanged. |
| 2026-10-31 | Verification review | Section 15 and ADR-012: geometry and encoder contracts, coverage-aware NMS with margin s/2 + r, conservative timeout, scoring corrections, numerical corrections, revised execution sequence. |
| 2026-10-31 | Implementation started | Data-independent step 1 of the Section 15 sequence implemented (`geoloc/`, `tests/`, `config.yaml`); refinement margin moved to `config.yaml`; per-level `grid_L*.json` replaced by one index manifest (ADR-013). Status in Section 16 and `WORK_LOG.md`. |

---

## 14. Sources

- Problem statement, "UAV Visual Geo-Localisation Challenge", Inter-IIT Tech Meet 15.0 (ideaForge), supplied by the user.
- Ren et al., "MINIMA: Modality Invariant Image Matching", CVPR 2025: https://arxiv.org/html/2412.19412v2
- Tuzcuoglu et al., "XoFTR: Cross-modal Feature Matching Transformer", CVPRW 2024: https://arxiv.org/html/2404.09692v1
- "STHN: Deep Homography Estimation for UAV Thermal Geo-localization with Satellite Imagery": https://arxiv.org/html/2405.20470v3
- Zhang et al., "SCC-Loc: A Unified Semantic Cascade Consensus Framework for UAV Thermal Geo-Localization": https://arxiv.org/abs/2604.03120
- "Optimal Transport Aggregation for Visual Place Recognition" (SALAD): https://arxiv.org/pdf/2311.15937
- "XFeat: Accelerated Features for Lightweight Image Matching": https://arxiv.org/html/2404.19174v1
- Apollo Mapping, Pleiades Neo specifications: https://apollomapping.com/pleiades-neo-satellite

Caveats on sources: the numbers quoted from MINIMA, STHN, SCC-Loc, SALAD and XFeat are the authors' reported results, summarised from the pages above, and were not independently reproduced. I could not locate Jetson Orin NX latency figures for any of the matchers; Task T9 exists to measure them.

---

## 15. Verification update and ADR-012 (2026-10-31)

Status: architecture accepted as a prototype direction; implementation had not started at the time of this review (current status: Section 16). This update supersedes conflicting instructions above. Paper-specific accuracy claims have not been independently verified in this review.

### Confirmed scope and dependencies

- The user is the sole owner of this subsystem, including tiling, storage, retrieval, fine localisation and geometric re-ranking. Thermal preprocessing, encoder training and the final accept/reject decision remain external interfaces.
- Two separate fine-tuned DINOv2 encoders, probably ViT-L, will be contrastively trained into a shared feature space. ViT-L and D = 1024 remain provisional defaults, not a confirmed deployment contract. If a projection head is used, record its output dimension separately from the backbone patch-token dimension.
- Preprocessing is not yet decided; north-up nadir output is intended. Tile size, channels, padding and output geometry are not yet agreed with that team.
- No reference imagery is currently available; delivery is expected in about two days. Availability of metadata, labelled development frames and target Jetson hardware remains unconfirmed.

### Corrections required before and during implementation

1. **Explicit geometry contract.** Preprocessing must return image, validity mask, nadir pixel coordinates, actual dimensions and a pixel-to-local-metre transform, plus the altitude/ground-plane assumption. The nadir pixel may be outside observed pixels at large tilt; do not assume it is valid. Define any canvas recentering explicitly. The nominal 226–453 px widths apply only to the nominal nadir footprint, not arbitrary rectified views. T3 must exercise tilted views, clipping and an unobserved nadir, as well as coordinate signs.
2. **Encoder contract.** Record input channels, normalization, resizing/padding, input shape constraints, descriptor dimension and normalization, patch grid dimensions, patch-centre coordinates and pixel transforms. Training and offline/online inference must use the same policy. Version the map index against weights, projection head and preprocessing configuration; reject incompatible artifacts. A validity mask does not automatically make an ordinary DINOv2 encoder ignore padded pixels.
3. **Patch correspondence is experimental.** Global contrastive descriptor alignment does not establish local patch-token alignment. Validate Method A with known correspondences and real development frames. Keep a learned cross-modal matcher as an alternative; frozen DINOv2 is an experimental baseline. Implement and measure Method A first, then benchmark one Method B adapter before expanding the matcher list. Do not require both methods to run for every query.
4. **Coverage-aware NMS.** The old 0.75-footprint NMS radius and one-stride refinement margin do not guarantee that a retained window fully covers the query associated with a suppressed candidate. For the synthetic translation baseline, let stride be s, nearest-grid-centre uncertainty be s/2 per axis and suppression distance be r; use at least m = s/2 + r margin per axis to preserve full-query coverage under those assumptions. At S = 336, r = 252 px and s = 168 px, this is 336 px per side, before rotation/scale allowance. This is a conservative initial bound, not a claim that such windows are affordable. Prefer a coverage-aware suppression implementation that only suppresses when the retained window's valid translation domain covers the suppressed candidate's domain. Compare recall, window sizes and latency before fixing r and m. Add tests with truth near tile corners, NMS boundaries and map edges. Use the actual query extent and account for the configured residual transforms.
5. **Retrieval metrics.** Report both tile-covers-truth recall and usable-refinement-window recall, including minimum valid overlap. The latter determines whether stage 4 can succeed after NMS. Synthetic EO-derived queries test geometry and plumbing; they do not establish real IR-to-EO accuracy.
6. **Timeout policy.** Adopt the conservative rule: at the 25 s internal deadline return no match with timeout evidence. This supersedes Section 6.4's best-result-on-timeout behavior. Use deadline checks before expensive calls and reserve time for output; a clock check cannot interrupt an already-running GPU operation. Target-hardware profiling must establish safe call budgets and the external 30 s limit remains authoritative.
7. **Scoring.** Use h_score = max(altitude_above_takeoff_m, 100), supplied focal length, WGS84 geodesic distance and the better band on exact boundaries. Keep scoring GSD separate from any terrain-corrected geometry GSD. Test the formula, not reproduction of the PDF's approximate 17 m example. Expected score is 10*p1 + 6*p2 + 3*p3 - 20*p_over8, where probabilities refer to disjoint error bands; a single P(error <= sigma) threshold is only a two-outcome approximation.
8. **Numerical corrections.** At h/f = 6 and g_L = 8, the 240 x 192 px query occupies 0.408 of a 336-square tile, not 0.31. The six one-band uint8 pyramid levels occupy approximately 53.3 GB uncompressed for 100 x 100 km; multiple retained channels multiply this, and compression is data-dependent. Tile counts are estimates until origin, edge placement and padding policy are fixed. The physical GSD mismatch bound between interior 2x-spaced levels is sqrt(2); resampling changes pixel spacing, not the original information content.
9. **Georeferencing and rules.** The PDF explicitly states the reference is not orthorectified; inspect available RPCs/geolocation metadata when it arrives. Public DEMs are allowed when declared and their terms permit use, but none is supplied. Fail clearly if adequate georeferencing metadata is missing rather than guessing a transform. Frozen, automatic training/adaptation on the final reference is allowed; manual tuning and code changes after release are not. Treat supplied-attitude accuracy beyond the PDF as an external clarification pending confirmation.

### Revised execution sequence

1. Before reference delivery: T0, scoring harness T8, synthetic georeferenced fixtures, configurable tile/grid generation, shard read/write and radius-query tests. Use explicit encoder stubs for plumbing only; do not report their retrieval accuracy as a model result.
2. On delivery: inspect imagery and metadata, settle CRS/geolocation, band choices, native GSD and DEM needs; then complete T1 and build a small real-map T2 sample before processing the full region.
3. Agree encoder and nadir-output contracts; integrate the actual preprocessing output and run T3. Complete retrieval with coverage tests and padding ablations.
4. Implement correlation refinement, validate patch compatibility, and benchmark one cross-modal matcher. Expose evidence to the external verification module.
5. Start representative Jetson profiling as soon as hardware and encoder artifacts are available, before committing to window size, K or running A+B. Complete container and end-to-end validation afterward. The four-week schedule is a target conditional on these dependencies.

Unresolved choices are configurable prototype defaults, not reasons to block the data-independent steps. This review authorizes no deployment and does not start implementation; execution follows the user's next instruction.

---

## 16. Implementation status and ADR-013 (2026-10-31)

Step 1 of the Section 15 execution sequence (data-independent foundation) is implemented in `geoloc/` with tests in `tests/`; task-by-task status, assumptions and checks are kept in `WORK_LOG.md`. No reference imagery, encoder, preprocessing module or Jetson has been used yet.

### ADR-013: One index manifest instead of per-level `grid_L{level}.json` (amends the file list of Section 4.3; shard files of ADR-007 unchanged)
- **Choice:** each descriptor index directory holds the ADR-007 shard pairs `desc_L{level}_{i}_{j}.f16` / `meta_L{level}_{i}_{j}.bin` plus one `manifest.json` with schema version, descriptor dimension, cell size, the list of non-empty shards with row counts, the full encoder/map/preprocessing contract and its SHA-256 fingerprint. Meta records store the tile id as `(level, row, col)` plus `centre_E`, `centre_N`, `valid_fraction`.
- **Why:** ADR-012 #2 requires rejecting artifacts built with different weights, projection or preprocessing; one manifest gives a single compatibility check and the shard list replaces a directory scan. The index is published by directory rename only after all shards and the manifest are written.
- **Requirement on callers:** the contract must include, per level, the map grid (origin, GSD, CRS, size) plus encoder and preprocessing versions, because the manifest has no separate grid field. The demo does this; the real index builder must too.
- **Tradeoff:** any contract change (including unrelated config keys if the whole config is included) invalidates the index, so a rebuild goes to a new directory; existing indexes are never overwritten.
- **Revisit when:** the contract needs partial validation (for example, reuse of an index after changing only retrieval-time settings), then split build-time and query-time settings in the contract.
