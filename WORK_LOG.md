# Implementation Work Log

This file tracks execution of `plan.md`, with Section 15 / ADR-012 taking
precedence. Update it with each implementation milestone, including assumptions,
checks and unresolved dependencies. No reference imagery or learned encoders are
available at the time of this first milestone.

## 2026-10-31 — Data-independent foundation

### Task status

| Task | Status | Evidence or remaining work |
|---|---|---|
| T0: scaffold/config/logging | Partial | Installable Python package, validated YAML, seeded CPU execution, demo logs, Make targets and Docker scaffold. Target-image build and per-stage production logging remain. |
| T1: georeference/mosaic | Waiting for reference | Metric grid and CRS validation exist; actual input inspection, RPC/DEM correction and mosaic building do not. |
| T2: pyramid/tiling/store | Partial | Tile grid, masked windows, batched binary shards and exact spatial loading implemented. Production COG pyramid, real encoder index builder and Jetson I/O profiling remain. |
| T3: preprocessing contract | Partial | Output type validates mask, geometry and nadir coordinates. Actual teammate preprocessing and pose-rendered acceptance test remain. |
| T4: synthetic evaluation | Partial | Reproducible EO-like map fixture exists. It is not a pose/altitude renderer or a thermal evaluation dataset. |
| T5: retrieval | Partial | CPU cosine baseline and coverage-aware translation NMS tested. Real descriptors, recall metrics, padding experiments and GPU profiling remain. |
| T6–T7: fine localisation/diagnostics | Pending | Requires compatible patch features or a learned matcher and real development frames. |
| T8: scoring harness | Partial | Exact per-image sigma, score bands and geodesic error tested. Dataset CSV adapter, altitude-band reporting and calibration handoff remain. |
| T9: Jetson profiling | Pending | Target hardware/runtime availability unconfirmed. Desktop smoke timings are not Jetson estimates. |
| T10: entry point/container | Partial scaffold | Dockerfile runs the demo only; no production image-format adapter or REF_DIR/IN_DIR/OUT_CSV interface yet. |
| T11: report | Started | This log records engineering assumptions; final benchmarks and data/model licence inventory remain. |

### Code and design decisions

- `pyproject.toml` declares NumPy, PyYAML and pyproj; pytest is a development
  extra and rasterio is reserved as an optional geospatial extra. No torch or
  model downloads are needed for this milestone. Dependency ranges are not a
  deployment lockfile; freeze versions after confirming the target base image.
- `config.yaml` holds provisional 336-pixel tiles, 168-pixel stride, six GSD
  levels, 1024-dimensional descriptors, 5-km cells and a 25-second internal
  deadline. Unknown keys and invalid sizes/scales fail early. The deadline is
  currently configuration only, not a runtime interruption mechanism.
- `geometry.py` uses pixel-centre coordinates: `(0, 0)` is half a pixel east
  and south of the upper-left edge. North decreases as image rows increase.
  Grids must use a projected CRS with metre units. WGS84 conversion uses
  explicit longitude/latitude axis ordering internally, returning latitude first.
- `tiling.py` anchors tile starts at the upper-left raster edge and includes
  partial right/bottom tiles. Counts are `ceil(width/stride) * ceil(height/stride)`.
  Padded pixels have a separate mask. Initial tile `valid_fraction` measures
  rectangular raster coverage only; the future real-image builder must also
  measure internal nodata/cloud validity from masks. Centres can lie beyond the
  raster boundary; shard cells therefore need not be restricted to 400 cells.
- `store.py` consumes encoder-sized batches and writes little-endian fp16
  descriptors and fixed-width metadata per level/cell. It normalises nonzero
  descriptors, rejects invalid features and publishes an index only after
  successful completion. Existing destinations are never overwritten. A JSON
  manifest fingerprints the supplied encoder/map/preprocessing contract.
  Production callers must supply actual hashes and complete grid/input policies;
  the store cannot infer missing contract details. Tile IDs must be unique in
  input batches, as guaranteed by `iter_tiles`; arbitrary external duplicate IDs
  are not currently detected. File-size checks detect truncated/extended shards,
  not arbitrary same-size content corruption.
- Radius searches first select cell squares intersecting the disc, then filter
  tile centres by exact distance. Negative cell coordinates and empty results
  are supported. Full-region descriptors are never concatenated at build time.
- `retrieve.py` recomputes norms after fp16 storage and accumulates cosine
  scores in float32 on the CPU. Ties use tile IDs for reproducibility. NMS
  suppresses only when the higher-ranked window covers the other centre's
  half-stride translation domain. If coverage is insufficient, nearby candidates
  remain; the historical unconditional minimum-distance assertion no longer
  applies. Coverage assumes full query extent plus a specified margin; actual
  missing-map overlap and residual rotation/scale still need validation.
- `contracts.py` describes a north-up square-pixel nadir image with mask,
  GSD, explicit ground-plane assumption and nadir pixel, including nadir outside
  observed pixels. It does not rectify images or establish physical correctness.
  Matching must transform the recorded nadir pixel, not assume the array centre.
- `score.py` clamps scoring altitude at 100 m, reads focal length as an argument,
  assigns the better band on exact boundaries and calculates WGS84 ellipsoidal
  error. Geometry altitude is not silently clamped. Invalid numeric inputs raise
  rather than being scored as successful outputs.
- `synthetic.py` and `demo.py` generate a small UTM-zone-43N fixture and exercise
  cross-cell index building/loading. This CRS and geometry are synthetic only;
  the real map's CRS will be selected from its metadata. Random descriptors do
  not depend on map pixels, and a query vector is deliberately reused. This is
  a plumbing check, not evidence of learned retrieval or localisation accuracy.
- `Dockerfile` intentionally requires an explicit target base image. Its default
  command is the demo. No production container or deadline guarantee is claimed.

### Validation completed

- `python -m pip install -e ".[dev]"` succeeded on the current Windows/Python
  3.14 environment.
- `python -m pytest -q`: **16 passed**. Includes exact scoring boundaries and
  just-above/just-below cases, altitude clamp, known WGS84 distance, metric/pixel
  round trips, padding, out-of-view nadir, deterministic fixtures, shard ownership,
  80 seeded random radius queries plus boundary cases, incompatible/corrupt
  artifacts, failed-build cleanup, stable cosine ranking and NMS coverage.
- `python -m geoloc.demo --config config.yaml --output artifacts/demo` succeeded
  on fresh build and repeat open: 30 tiles across four loaded cells; expected
  top tile `(1, 2, 3)` recovered. Outputs are ignored by Git.
- `git diff --check` passed for tracked changes. New source files are covered
  by the executed test suite; no Jetson, Docker, real-image or model tests ran.

### Next steps

1. When data arrives, inspect CRS, RPC/geolocation files, band order, native GSD,
   nodata and bit depth; choose orthorectification/DEM handling before building
   the real pixel pyramid. Do not guess missing geolocation.
2. Finalise encoder channels, projection dimension, input sizing/padding and
   patch coordinates. Finalise preprocessing canvas, nadir and altitude policy.
3. Add COG windows and the real batched encoder index builder, followed by
   retrieval recall reporting and actual preprocessing acceptance tests.
4. Validate patch correspondence before correlation refinement, benchmark a
   learned matcher alternative, and profile representative calls on the Jetson.

## 2026-10-31 — Plan-conformance fixes

Review of the files against `plan.md` found documentation drift and one
configuration rule violation; no correctness defect in the existing code.

- Refinement margin moved from a formula in `demo.py` to `config.yaml`
  (`refinement_margin_px: 336`, per side beyond the actual query extent, in
  level pixels; equals ADR-012's stride/2 + NMS radius). `Config` gains
  `nms_radius_m(level)` and `refinement_margin_m(level)`; the test checks the
  default equals the ADR-012 bound at every level. Because the demo contract
  includes the full config, an existing `artifacts/demo/index` built before this
  change is rejected as incompatible; use a new output directory.
- `plan.md`: Section 16 added with ADR-013, recording that one `manifest.json`
  per index replaces the per-level `grid_L{level}.json` of Section 4.3 and that
  callers must put each level's map grid in the contract. Section 15's status
  line and the Section 13 changelog updated.
- `AGENTS.md` updated: it described the repository as planning-only with no
  manifest, tests, Makefile or Dockerfile.
- Still open from the review: GNU Make is not installed on this development
  machine, so `make test` has not run; Docker image not built on a target base
  image; T2 warm-load latency (< 100 ms for 42 k rows) not measured.

## 2026-10-31 — SSL4EO-S12 v1.1 fetch script and viewer notebook

Public EO data for encoder pretraining/sanity checks (not the reference map).
Source: Hugging Face `embed2scale/SSL4EO-S12-v1.1`, arXiv 2503.00168; check the
dataset card licence before redistributing anything derived from it.

- Hub layout: `<train|val>/<S2RGB|S2L2A|S2L1C|S1GRD|DEM|NDVI|LULC>/ssl4eos12_shard_NNNNNN.tar`,
  477 train shards per modality. Each shard holds 512 `*.zarr.zip` samples;
  S2RGB sample = `bands` uint8 `(time=4, band=B04/B03/B02, 264, 264)`, 10 m,
  local UTM (`crs` = EPSG), plus `cloud_mask` (7 classes), `x`/`y` pixel
  centres, `center_lat/lon`, Sentinel-2 product IDs. Single chunk per array,
  padded chunks (e.g. `band` shape 3, chunk 12), Blosc/Zstd.
- `tools/ssl4eo/fetch_ssl4eo_shards.sh [-s split] [-m modality] [-o dir] FIRST [LAST]`:
  resumable curl; verifies size and SHA-256 against the Hub's `X-Linked-Size` /
  `X-Linked-ETag` (confirmed equal to the file SHA-256 for train/S2RGB shard 1).
  Default output `data/ssl4eo-s12-v1.1/` (gitignored).
- `tools/ssl4eo/ssl4eo_tar_to_images.ipynb`: streams shards, decodes Zarr with
  `numcodecs` (no `zarr` dependency), writes per-season PNG + `.pgw` world file,
  2×2 season mosaic and `index.csv` (date, EPSG, UL pixel centre, cloud
  fractions). New optional extra `.[ssl4eo]`.
- Checked: train/S2RGB shard 1 downloaded (345,937,920 B, SHA-256 match);
  notebook executed end to end: 512 samples → 2048 images in 43 s; preview
  inspected visually. Fetch script re-run (skips, verifies) and tested on bad
  modality and a non-existent shard (both exit 1).
- Not checked: S2L2A/S2L1C percentile-stretch path and non-optical modalities;
  world-file placement in QGIS.

## 2026-11-02 — NAIP → ThermalGen LWIR map translation (`lwir_synth/`)

Plan steps M1 (NAIP) and M3-B (learned translator), in the §1b "translate the map
once, render views later" form. See `lwir_synth/README.md` for run instructions.

- `fetch_naip.py`: Planetary Computer STAC + anonymous SAS token (no extra deps);
  latest NAIP year covering ≥ 99 % of the AOI; chunked warp to a 0.6 m WGS84-UTM
  4-band GeoTIFF with overviews. Four 10 × 10 km AOIs in the config (Temecula CA,
  SW Phoenix AZ, Rio Grande TX, east Tampa FL); all have ≥ 0.6 m NAIP in recent years.
- `translate_thermalgen.py`: wraps `ThermalGenSIT` from ThermalGen's
  `thermalgen_demo.py` (commit 681f8f9) with configurable ODE sampler, explicit
  per-AOI shared latent noise, style index (1 = BosonPlus day, 2 = BosonPlus night).
  512 px crops at 1 m → 256 px model input (ThermalGen STGL training scale, ~1 m/px
  maps per arXiv 2306.02994), stride 256, Hann overlap-add in a rolling strip buffer
  (bounded memory). uint16 GeoTIFF, nodata 0, manifest CSV + metadata JSON.
- `view_pairs.py`: windowed, overview-backed EO/LWIR viewer (laptop-safe).
- Checked: `tests/test_lwir_synth.py` (blender exactness and coverage, grids);
  NAIP fetch on two small AOIs; stub translator end to end; ThermalGen-B-2 on CPU,
  4 crops per style, 4 Euler steps (wiring only). Visual check: EO and LWIR registered.
- Not checked: GPU run, XL model, dopri5 timing, cfg > 1, a full 10 km AOI, whether
  shared noise removes tone drift, output realism vs dev frames (G1/G2).
