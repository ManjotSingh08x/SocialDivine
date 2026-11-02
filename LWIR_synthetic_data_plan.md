# Synthetic LWIR Training Data Pipeline — Implementation Spec

Revision 2: adds streaming generation (no stored sample dataset), a reference-data audit (M-1), and dev-twin calibration (M8b). The agent has read-only access to the organiser-supplied reference images.

Audience: a coding agent. Implement the modules below in order. Do not deviate from the conventions in §3 without asking. Items marked **[UNVERIFIED]** or **[ASSUMPTION]** must be confirmed or exposed as config, never hard-coded silently.

Abbreviations: EO = electro-optical (visible/NIR optical imagery); LWIR = long-wave infrared (8–14 µm thermal); GSD = ground sample distance; DEM = digital elevation model; NAIP = National Agriculture Imagery Program; AOI = area of interest; FRD = forward-right-down body axes; NED = north-east-down; KID = kernel inception distance.

---

## 1. Goal

Generate synthetic (LWIR query view ↔ EO reference) training data to fine-tune a DINOv3 encoder for the Inter-IIT Tech Meet 15.0 / ideaForge "UAV Visual Geo-Localisation Challenge": locate a single 320×256 thermal UAV frame on an Airbus optical satellite map, with a "no match" option.

Why synthetic data is feasible: if both the synthetic LWIR and the EO reference are rendered from the same EO tile, the pair is **registered by construction**. The hard part is making the LWIR **look statistically like real LWIR** (structure, day/night contrast reversal, sensor artefacts), not pixel-accurate temperature.

## 1b. Working mode: stream, do not store

Do **not** persist a large generated dataset. One 320×256 16-bit frame is ≈160 KB uncompressed (≈33 GB per 200k samples, ≈164 GB per 1M, before EO crops). Instead:

1. **Persist only translated AOI pyramids.** Pre-translate each AOI once per (translator, mode) into compressed 16-bit Cloud-Optimised GeoTIFFs. Size estimate: `AOI area / pixel_size^2 * 2 bytes` per variant (e.g. 15 AOIs of 10×10 km at 1 m ≈ 3 GB per variant). Read the budget from `configs/base.yaml: storage.max_gb` and refuse to plan AOIs that exceed it.
2. **Render samples on the fly** in the dataloader from a deterministic per-sample seed: `sample_seed = hash(global_seed, epoch, index)`. Every sample parameter (AOI, position, pose, altitude, mode, translator, sensor params) derives from that seed, so any sample can be regenerated exactly. Persist only a manifest (Parquet) of seeds and parameters for logged samples, never pixels.
3. **GPU rendering.** CPU workers do windowed COG reads; the warp (precomputed distortion maps + `grid_sample`), sensor model, and translator A run on GPU. Translator B output is pre-baked into the pyramids. The renderer must not starve training: `scripts/bench_renderer.py` reports samples/s versus the training step's consumption; target renderer ≥ 1.2× consumption **[ASSUMPTION]**.
4. **Optional rolling shard cache** if rendering is too slow: write WebDataset tar shards to a ring buffer (`storage.shard_ring_gb`), train on them, delete consumed shards. Never exceed the ring size.
5. **Only these are persisted per-sample**: a frozen validation set (≈5–10k samples), debug image grids, and manifests.
6. **Disk guard**: abort generation if free disk falls below `storage.min_free_gb`.
7. **No uploads of derived data** to Hugging Face or any third-party host (see §1c).

## 1c. Reference data access and handling

- Read-only access to the dev thermal PNGs, the metadata CSV, and the Airbus reference imagery is given at the paths in `configs/base.yaml: reference_data`. Never write into those folders.
- Supplied imagery may not be redistributed and must be deleted after the competition. Treat anything rendered from it (twins, translated tiles, sample grids) as supplied-derived: keep it local, do not upload, do not commit to git (add to `.gitignore`), and list its location in `reports/DELETE_AFTER_COMPETITION.md`. Weights and derived indexes may be kept.
- The rules forbid reverse-engineering ground truth from file names, ordering or timestamps. Offline analysis scripts may read file metadata for diagnostics only; nothing in any inference path may use file names, ordering or timestamps.
- Do not use any imagery of the final evaluation region other than what the organisers supply and declared public datasets.

## 2. Competition constraints that affect the data (from the problem statement)

- Test frames: 16-bit, non-radiometric LWIR, nadir-mounted but **not gimbal-stabilised**, day and night, altitude 100–3000 m above take-off. Some frames are inherently unmatchable (open water, cloud, haze, featureless terrain). Real flight imagery, no artificial unmatchables.
- True position is within 5 km of a given approximate point (uniform offset). Reference region ≈ 100 km × 100 km.
- Reference: Airbus optical, 6 spectral bands, **not orthorectified**; no DEM and no thermal reference supplied. Public DEMs, Sentinel-2, OpenStreetMap allowed **if declared and licence permits**.
- Allowed: pretrained models/datasets with licences permitting non-commercial research use (declare them); synthetic data including EO→thermal translation and views generated from the supplied satellite reference; preprocessing the final region in the 24–48 h advance window, fully automatic, with code/weights submitted **before** region release.
- Not allowed: network access at evaluation; using any training/reference imagery of the evaluation region other than organiser-supplied and declared public data; using one test image to answer another.
- Supplied imagery must not be redistributed and must be deleted afterwards; derived indexes and weights may be kept.
- Scoring (implement exactly in `eval/score.py`):
  - `GSD = max(h, 100) / f`, `f` in pixels from supplied intrinsics (**[ASSUMPTION]** use `cam_fx`; fx≈fy so impact is small, confirm with organisers).
  - `sigma = sqrt(8^2 + (3*GSD)^2)` metres.
  - Error ≤ 1σ: +10; ≤ 2σ: +6; ≤ 4σ: +3; ≤ 8σ: 0; > 8σ: −20; "no match": 0. A boundary value takes the better band.
  - `accuracy = total_points / (10 * N)`; negative counts as 0; final = 60 × accuracy.
  - 30 s per image limit on a Jetson Orin NX 16 GB at 15 W.

## 3. Conventions and constants (do not change)

### 3.1 Camera (from the development metadata, constant across all 500 frames)

| Param | Value |
|---|---|
| Image size | 320 (w) × 256 (h) |
| fx, fy | 200.2749481, 200.2043304 px |
| cx, cy | 158.8835449, 131.6855774 px |
| Distortion (OpenCV order k1,k2,p1,p2,k3) | −0.256979108, 0.048323553, 0.00012196, 0.001473685, 0 |

Note: the statement's "92° horizontal FOV" matches the **diagonal** (91.3°). Horizontal FOV from fx is 77.2°. Always use the intrinsics above, never the FOV.

Derived (verified from the CSV; recompute in code, do not hard-code):

| Altitude | GSD (m) | σ (m) | Ground width of 320 px |
|---|---|---|---|
| 100 m | 0.50 | 8.1 | 160 m |
| 350 m | 1.75 | 9.6 | 560 m |
| 1000 m | 5.0 | 17.0 | 1.6 km |
| 3000 m | 15.0 | 45.6 | 4.8 km |

### 3.2 Pose and axes

- Attitude: body-to-world rotation from FRD to NED, aerospace ZYX: `R_ned_body = Rz(yaw) @ Ry(pitch) @ Rx(roll)`, angles in degrees; wrap pitch and roll to [−180, 180] before use (CSV stores 0–360).
- Camera is hard-mounted looking down, nadir at zero roll/pitch, rotated −90° about its optical axis: **image right = UAV left, image down = UAV front**.
- Camera frame is OpenCV (x right, y down, z forward). Derived mount matrix, columns are camera axes expressed in FRD **[derived, must pass test T1]**:
  - `x_cam = (0, -1, 0)`, `y_cam = (1, 0, 0)`, `z_cam = (0, 0, 1)` → `R_body_cam = [[0,1,0],[-1,0,0],[0,0,1]]`
  - `R_ned_cam = R_ned_body @ R_body_cam`
- Lever arm and exact boresight are **not supplied**: ignore lever arm; add small random boresight perturbation (config, default ±1° per axis) as augmentation.
- Camera height above terrain `= alt + alt_takeoff_pt_dem − dem(x, y)` **[ASSUMPTION]**: `alt` is above the take-off point and `alt_takeoff_pt_dem` (=4 m in dev data) is terrain elevation at take-off. Expose as config and confirm with organisers.

### 3.3 Development metadata facts (`1793570908036_metadata.csv`, 500 rows)

Columns: `filename, lat_sc, lon_sc, lat_gtruth, lon_gtruth, alt, alt_takeoff_pt_dem, yaw, pitch, roll, cam_fx, cam_fy, cam_cx, cam_cy, cam_k1, cam_k2, cam_k3, cam_p1, cam_p2`.

- Area: lat 19.1205–19.1340, lon 73.0768–73.0934 (≈1.5 × 1.7 km, Mumbai metropolitan region, inferred from coordinates).
- `alt`: 100.0–350.7 m (mean 188). So **real validation exists only up to ~350 m**. Higher altitudes cannot be validated on real frames.
- Yaw: ≈ uniform 17–354°. Wrapped pitch: mean −6.6°, std 6.0°, range −16.3° to +9.2°. Wrapped roll: mean 0.5°, std 3.3°, range −10° to +15.4°. Tilt from nadir: median 8°, max 18°, 40% above 10°.
- `lat_sc == lat_gtruth` and `lon_sc == lon_gtruth` in every row. The dev file has **no prior offset**. Never use `*_sc` as a feature. Simulate the uniform ≤5 km offset in training.
- Dev images (PNG) and the Airbus reference are provided locally (§1c). Day/night split, image orientation, PNG bit depth and the Airbus band layout are **unverified until the audit (M-1) runs**. Record findings in `reports/audit/` and update `camera.yaml` / `sensor.yaml` accordingly.

## 4. Repository layout

```
lwir_synth/
  configs/            # YAML only; every tunable lives here
    base.yaml  camera.yaml  aoi_us.yaml  aoi_india.yaml  translator_physics.yaml  sensor.yaml
  src/lwir_synth/
    geometry/         # camera.py, pose.py, projection.py, geo.py
    data/             # fetch_naip.py, fetch_dem.py, fetch_landcover.py, tile_store.py
    translate/        # physics.py, thermalgen_wrap.py, pix2pix_wrap.py, mix.py
    render/           # view_sampler.py, warp.py, sensor.py, unmatchable.py
    dataset/          # pairs.py, sampler.py, torch_dataset.py, manifest.py
    audit/            # audit_reference.py, sensor_stats.py
    twin/             # render_twin.py, boresight_fit.py
    eval/             # score.py, realism.py, downstream.py, controls.py
    train/            # finetune_dinov3.py (hooks only, see §9)
  tests/
  scripts/
  README.md
```

Rules: seed every RNG from config; write a manifest (JSON) with source tile IDs, translator variant, sampled pose and sensor params for every generated sample; pin dependency versions; log licences of every external asset to `LICENSES.md`.

## 5. Modules

### M0 — Geometry core (`geometry/`) — build first

- `camera.py`: pinhole + OpenCV distortion (k1,k2,p1,p2,k3); `project(points_cam) -> pixels`, `unproject(pixels) -> rays_cam` (iterative undistortion).
- `pose.py`: `R_ned_body(yaw, pitch, roll)`, `R_BODY_CAM` from §3.2, `R_ned_cam`.
- `geo.py`: per-AOI local tangent plane or UTM via `pyproj` (choose the UTM zone from AOI centre; Mumbai is zone 43N). All internal ground coordinates in metres; convert to WGS84 only at the output boundary.
- `projection.py`: for each output pixel, unproject → ray in NED → intersect with terrain (flat plane first, then DEM by iterative ray march) → ground (E, N) → source-tile pixel. Provide the inverse (ground footprint corners → image) for tests.

Tests (all must pass before M4):
- **T1 mount/axes test**: render a checkerboard ground plane from poses (yaw=0, pitch=0, roll=0): image down must point to UAV front (north at yaw=0); image right must point west at yaw=0. Repeat for yaw=90°, and for nonzero pitch/roll against an independent numpy reference.
- **T2 round trip**: project the four ground corners of a rendered view back into the image, error < 0.5 px.
- **T3 GSD check**: at nadir and altitude h, measured metres/pixel at image centre equals `h / fx` within 1%.
- **T4 distortion**: distort→undistort round trip < 0.1 px across the image.

### M1 — Data acquisition (`data/`)

Sources, in priority order:

1. **Organiser-supplied Airbus reference** (when released): primary source for generating thermal-style views; it is the same sensor/processing as the matching target. Read all 6 bands; keep band order from the supplied metadata.
2. **NAIP** (USDA/USGS, public domain, CONUS only, 4-band RGB+NIR): pretraining source for translators and encoder. Via The National Map downloader or the AWS open-data registry **[UNVERIFIED: access cost/requester-pays; check before bulk download]**. Native resolution varies by state/year (0.3–1 m): read per-tile metadata, do not assume.
3. **DEM**: USGS 3DEP for US AOIs; a global DEM for non-US AOIs **[UNVERIFIED: choose and declare, e.g. a public global DEM, check licence]**.
4. **Land cover**: US: NLCD; elsewhere a public product **[UNVERIFIED licence]**. Fallback: derive water via NDWI and vegetation via NDVI from NIR bands.
5. **Sentinel-2** (optional, seasonal variety only; 10 m, too coarse for ≤350 m views): declare if used.

AOI selection (`aoi_us.yaml`): 15–30 AOIs, each ≈20×20 km (3000 m footprint is ~4.8 km wide, so AOIs must be larger than the footprint plus margin). Stratify by biome: desert, forest, cropland, dense urban, suburban, mountain, coast/wetland. Hold out entire AOIs for validation (§M8). Include at least a few tropical/dense-urban AOIs; US coverage of Indian-style urban morphology is poor and must be flagged in the report.

Output: each AOI stored as a Cloud-Optimised GeoTIFF pyramid (EO, DEM, land-cover aligned to one UTM grid). Record source, date, licence per AOI.

### M2 — Tile store (`data/tile_store.py`)

- Windowed reads at the correct pyramid level for a requested GSD (never read full-res and decimate by nearest neighbour).
- Anti-aliased downsampling (area/Gaussian) to the target GSD.
- Interface: `read_window(aoi, center_enu, size_m, gsd_m) -> dict(eo, dem, landcover)`.

### M3 — EO→LWIR translators (`translate/`)

Two independent generators, mixed per sample so the encoder does not learn one generator's artefacts. Each exposes `translate(eo_window, dem_window, landcover_window, mode, **params) -> lwir_float32` with `mode ∈ {day, night, twilight}` and a `time_of_day_h` parameter.

**A. Physics-guided (`physics.py`)** — fast, deterministic, usable region-wide inside the 24–48 h window. This is a heuristic, not a validated physical model. All coefficients live in `translator_physics.yaml`.
1. Classes: water, vegetation (tree/crop/grass), bare soil/rock, asphalt/concrete, roofs (by brightness), shadow.
2. Per class: emissivity ε, thermal inertia proxy → diurnal amplitude A_c and phase φ_c, mean temperature offset.
3. Surface temperature: `T = T_mean_c + A_c * cos(2π (t − φ_c)/24) + k_solar * max(0, cosθ_inc(t, slope, aspect)) − k_veg * NDVI` where `cosθ_inc` comes from DEM slope/aspect and a solar-position model for the sample's latitude/date/time. Cast shadows from DEM hillshade (and building shadows only if a building height source exists).
4. Radiance: `L = ε * B(T)` (Planck, 8–14 µm band-integrated, or linearised); then normalise.
5. Fine texture: add high-pass of EO luminance with a class-dependent weight (small), to retain edges (roads, building outlines, field boundaries).
6. Water: near-uniform, with day/night polarity opposite to land (contrast inversion is real; Caltech day-trained segmentation dropped from 0.777 to 0.193 mIoU at night mainly due to water/land inversion).
7. Calibrate class means/amplitudes against (a) Landsat 8/9 TIRS band 10 (≈100 m, public domain) at matching local overpass times **[UNVERIFIED details: confirm band/resolution/acquisition times from USGS docs]** and (b) the real dev thermal frames once available (use the training split only).

**B. Learned (`thermalgen_wrap.py`, `pix2pix_wrap.py`)**
- ThermalGen (flow-based, satellite/aerial→thermal, style embeddings for day/night datasets; code and weights listed at github.com/arplaboratory/ThermalGen, Hugging Face collection `xjh19972/thermalgen-models-68d863b498a89060c05fae2f`, dataset `xjh19972/ThermalGen-Dataset`). **[UNVERIFIED]** licence of code/weights, which checkpoints exist, input format and resolution. Inspect the repo, write a thin wrapper, and record licence in `LICENSES.md` before use. If the licence disallows use, stop and report.
- Fallback: a pix2pix-style generator trained on satellite↔thermal pairs (as in STHN's thermal generative module). Training data availability and licence **[UNVERIFIED]**; STHN's base data is night-only.
- Inference cost: ThermalGen uses T=50 sampling steps; budget by measurement, not assumption. Use it offline on sampled tiles only. Anything touching the full 100×100 km region in the advance window must use A or a distilled single-pass generator.
- Optional adaptation: after the dev set arrives, tune day/night style on the **training split** of the dev frames. Keep the validation split untouched.

**Mixer (`mix.py`)**: per sample, draw translator ∈ {A, B, blend} with configurable probabilities (default 0.4/0.4/0.2 — **[ASSUMPTION]**, ablate in M8). Blend = convex combination of the two normalised outputs.

### M4 — View renderer (`render/view_sampler.py`, `warp.py`)

Sampling distribution (all in `base.yaml`):
- Altitude `h`: log-uniform in [100, 3000] m (clip lower bound at 100). Also provide a "dev-like" mode: uniform [100, 350] for comparing against the dev set.
- Yaw: uniform [0, 360).
- Pitch ~ N(−6.6°, 6°), roll ~ N(0.5°, 3.3°), with a mixture component of 20% broad uniform ±20° **[ASSUMPTION]** because dev data cannot constrain high altitudes. Clip tilt from nadir at ~25°.
- Boresight jitter ±1° per axis.
- Ground position: uniform in the AOI interior with margin ≥ half the footprint diagonal.
- Prior offset: sample a uniform offset within a 5 km radius to define the "approximate location"; store it in the manifest. The truth is the exact camera ground position.

Procedure per sample:
1. Choose AOI, pose, `h`, mode (day/night/twilight), time of day.
2. Compute ground footprint (with tilt and distortion); read EO/DEM/land cover at the matching GSD with margin via M2.
3. Translate to LWIR at **native tile resolution first**, then resample to the target GSD with anti-aliasing (first-order assumption: averaging translated radiance approximates mixed-pixel radiance **[ASSUMPTION]**). Then warp to 320×256 through M0 with distortion and DEM-based relief.
4. Apply sensor model (M5), then write the 16-bit frame.
5. Render the matching **EO reference crop**: nadir, north-up, same ground footprint (plus margin), at 2–3 reference scales (config), with EO-side augmentation (§M6).

Render on the fly in the dataloader. Pre-translate AOIs once to 16-bit COG pyramids per (translator, mode) to avoid re-running slow translators. Do not pre-render millions of fixed samples.

### M5 — Sensor model (`render/sensor.py`)

The test frames are 16-bit non-radiometric. Make the output tone-agnostic:
- Per-image percentile stretch with random low/high percentiles; random gain, offset and monotone tone curve; optional CLAHE (contrast-limited adaptive histogram equalisation) with probability from config.
- Noise: temporal Gaussian (noise-equivalent-temperature-difference-like), row/column fixed-pattern noise, vignetting, occasional dead pixels.
- Blur: optical MTF (modulation transfer function) Gaussian plus motion blur from platform motion (not gimbal-stabilised).
- Atmosphere/obstruction: haze (low-frequency attenuation), cloud blobs, over-exposure/saturation.
- Do **not** randomly invert polarity. Day/night reversal comes from the translator mode.
- Final: quantise to uint16, save PNG 16-bit. Mirror whatever bit depth/format the dev PNGs actually use once seen.

### M6 — Pair, negative and unmatchable construction (`dataset/`, `render/unmatchable.py`)

- **Positive**: (synthetic LWIR view, EO reference crop at the same footprint).
- **Hard negatives**: other reference crops from within the same 5 km prior window, plus same-land-cover crops elsewhere in the AOI. Report the fraction of negatives that are near-duplicates (self-similar terrain).
- **Unmatchable samples** (target a configurable share, default 10% **[ASSUMPTION]**): open water only, heavy cloud/haze, featureless terrain, over-saturated frames. Label `matchable=False` for training a reject/confidence head. Real test unmatchables are not labelled, so also derive pseudo-labels from retrieval-score statistics later.
- **EO-side augmentation** to approximate the Airbus reference: band subset/permutation (NAIP has 4 bands, Airbus 6; keep a band-agnostic input or a learned band adapter), colour/gamma jitter, sun-angle/shadow variation, seasonal change (NDVI shift), JPEG-style compression artefacts, relief displacement from the DEM (reference is not orthorectified).
- **Spatial split by AOI** with buffer ≥ 2 km (≥ footprint size): train / val / held-out biome. Persist split in the manifest and assert no spatial overlap.

### M7 — Dataset writer and loader (`dataset/`)

- `torch_dataset.py`: yields `{lwir_u16, eo_ref_crops, pose, gsd, mode, matchable, aoi_id, manifest_id}`; deterministic per-index seeding.
- Also an offline exporter for a fixed validation set (about 5–10k samples) written once and frozen.
- Dataset size guidance: STHN used on the order of 80–163k satellite-only images and ThermalGen about 200k samples. Treat ~100–200k on-the-fly samples per epoch-equivalent as a starting point **[ASSUMPTION]**, tune from M8.

### M8 — Validation gates (`eval/`) — the mechanism that makes the pipeline trustworthy

Implement all gates; run them after every change to generation. Thresholds are set relative to baselines, not invented in advance.

- **G0 geometry**: tests T1–T4 pass in CI.
- **G1 realism vs real dev thermal frames** (once available), per altitude bin (dev covers ≤350 m only) and day/night:
  - KID between synthetic and real, using an encoder different from the one being trained;
  - edge density, radial power spectrum, intensity histogram after the same percentile normalisation;
  - report synthetic vs real side by side as image grids.
- **G2 downstream (primary)**: train on synthetic only, evaluate on real dev frames with `eval/score.py`. Report: availability (fraction answered), mean points per answer, accuracy score, and Recall@k of the retrieval step, within a 5 km prior window. Compare variants: frozen DINOv3, A-only, B-only, mix, with/without sensor model, with/without unmatchables. Use bootstrap confidence intervals: 500 frames over ≈2.6 km² are a handful of independent scenes, so variance is high.
- **G3 falsification controls** (a result that looks too good is a bug until these pass):
  - shuffled-pair control collapses to chance;
  - train/val spatial leakage check (assert zero footprint overlap incl. buffer);
  - artefact check: ensure the encoder cannot separate real vs synthetic or identify AOIs from source-specific artefacts (NAIP JPEG2000 blocking, tile seams, black padding, resampling signatures). Train a small probe; it must be near chance on these cues;
  - held-out biome/AOI score is reported separately and must not be dropped if lower.
- **G4 reject calibration**: with 0 for "no match" and −20 for > 8σ, answering is only worthwhile when expected points are positive. Compute the expected-points curve vs confidence threshold on validation, per altitude bin; never tune the threshold on test frames.
- Dev split: split the 500 dev frames by location (e.g. hold out an east strip with buffer). Never tune on the held-out strip.

## 6. Execution order and deliverables

1. M0 geometry + tests T1–T4. Deliverable: `pytest` green, checkerboard renders saved to `reports/geometry/`.
2. M1/M2 on 2–3 pilot US AOIs and a pilot DEM. Deliverable: COG pyramids, `LICENSES.md`.
3. M3-A physics translator (no heavy dependencies), M4 renderer, M5 sensor model. Deliverable: 200 sample grids (EO ref / LWIR) at 100, 300, 1000, 3000 m, day and night.
4. M3-B learned translator after licence check; mixer. Deliverable: A vs B comparison grids.
5. M6/M7: pair construction, splits, loader, frozen validation set.
6. M8 gates with real dev frames when released; iterate translator parameters against G1/G2, never against held-out data.
7. Scale AOIs to 15–30 and run the full ablation grid.
8. When the Airbus reference is released: add it as the primary EO source (band handling, relief) and rerun gates. Keep the final-region path fully automatic.

## 7. Region-adaptation path (final evaluation window)

- The final reference region is released 24–48 h before the deadline; code, weights and config must be frozen beforehand. No manual steps after release.
- The encoder embeds EO tiles directly, so the full region does **not** need translating. For adaptation, translate only a sampled subset of tiles, and only with translators whose measured throughput fits the window.
- Log wall-clock time of automatic preprocessing (used as a tie-breaker).

## 8. Known risks and open questions (surface in the technical report)

1. Synthetic→real domain gap is the central risk; no guarantee of closure. G2 is the only real evidence.
2. NAIP is US-only and leaf-on summer; the dev region is tropical Mumbai-area terrain. State this limitation; prefer organiser-supplied Airbus imagery as the main source once available.
3. Dev set covers 100–351 m only. Performance at 351–3000 m is unvalidated on real frames.
4. Translators do not model weather, soil moisture or time since sunrise; low-texture terrain is inherently hard, so declining must be rewarded.
5. Novelty: EO→thermal translation for thermal geo-localisation exists (STHN, ThermalGen). Contribution here is altitude-aware view synthesis plus unmatchable-aware training, not the translator. Check before claiming novelty.
6. Ask organisers: (a) is `alt` above take-off and what exactly is `alt_takeoff_pt_dem`; (b) which focal length enters `GSD` (fx vs fy); (c) whether the "92° horizontal FOV" is diagonal; (d) dev PNG bit depth/format and whether day/night is labelled; (e) whether the dev region equals the final region (assume **not**).
7. Licences to verify and declare: ThermalGen code/weights/dataset; Caltech Aerial RGB-Thermal dataset (if used); DINOv3 weights (gated, Meta DINOv3 licence, terms not confirmed from the model page); DEM and land-cover products; Sentinel-2 if used. NAIP is public domain (credit: USGS, USDA, The National Map: Orthoimagery).
8. DINOv3 variant must fit the Jetson Orin NX 15 W budget; the satellite-pretrained ViT-L (SAT-493M, Maxar RGB 0.6 m, patch 16, ~300M parameters) may be too heavy. Benchmark on target hardware before committing.

## 9. DINOv3 fine-tuning hooks (out of scope for this spec, keep interfaces ready)

- Positive/negative sampling from §M6; contrastive objective (InfoNCE) between LWIR-view embeddings and EO-crop embeddings, patch-level and global variants.
- Input handling: LWIR is single-channel 16-bit → normalise and replicate/adapt to the encoder input; EO band adapter for 4 vs 6 bands.
- Log every run's config, data manifest hash and G1–G4 results.

## 10. Sources consulted (verify before citing)

- ThermalGen: arxiv.org/abs/2509.24878; project page xjh19971.github.io/ThermalGen
- STHN (UAV thermal geo-localisation with satellite imagery): arxiv.org/abs/2405.20470
- Caltech Aerial RGB-Thermal Dataset: arxiv.org/abs/2403.08997
- DINOv3 SAT-493M ViT-L: huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m
- USGS NAIP ImageServer: imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer
- USGS Landsat 8 fact sheet: pubs.usgs.gov/fs/2019/3008/fs20193008.pdf (not opened; confirm TIRS details)
- Problem statement PDF and `1793570908036_metadata.csv` (organisers)
