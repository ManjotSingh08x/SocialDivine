# Contracts: module APIs and file formats

These are the fixed interfaces of `coarse-retrieval-explore`. Every module codes against this file, `cre/types.py`, `cre/config.py`, `cre/scorers/base.py`, `cre/rerankers/base.py` and `cre/levels.py`. To change a contract, change this file first.

**Global rules**
- Python 3.10, which is the Jetson's version. Use `from __future__ import annotations`. Do not use `match`, `tomllib`, `typing.Self` or `StrEnum`.
- Only use packages that are already in the repo's `.venv`: numpy 1.26, torch 2.8, opencv, rasterio, pyproj, transformers 4.57, matplotlib, pandas. Never use sklearn, scipy, faiss or shapely.
- **Never import from `submission/`.** Helpers are copied into `cre/vendor/`, each with a header naming its source file and commit `e104fb3`.
- Paths come from `cre.config`. The default for every processed file is `config.PROCESSED_DIR` (`processed_data/`). Every function that touches files takes `processed_dir` (or a path) as an argument, so that tests can point it at a temporary directory.
- Everything is deterministic: seeds come from `config`, and nothing else is random.
- Tests use pytest under `tests/`. They create synthetic data and run on the CPU in seconds. They never need the real map, the frames or the DINOv3 weights.

## 1. Dev set: `processed_data/devset/` (written by `scripts/make_devset.py`)

**`frames.csv`** has one row per frame (500), sorted by `frame_id`. Columns:

| column | content |
|---|---|
| frame_id | the filename without `.png` |
| filename | the image filename |
| split | `tune` or `test` |
| band | from `config.ALT_BANDS` |
| alt | altitude |
| lat_sc, lon_sc | the seeded offset prior |
| lat_gt, lon_gt | the ground truth |
| prior_offset_m | haversine distance from the prior to the truth |
| centre_off_e, centre_off_n | from `vendor.query.prepare`: the footprint centre minus the nadir, in metres |
| debug | 0 or 1 |

How the rows are built:
- **Split:**
  - Group the frames by band. Within each band, sort by frame_id and shuffle with `random.Random(config.SPLIT_SEED)`.
  - One RNG is shared and the bands are processed in `ALT_BANDS` order.
  - Each band gives its first `q_b` frames to `tune`. Here `q_b` is the largest-remainder apportionment of `config.N_TUNE` proportional to the band sizes; ties go to the earlier band. With the real data this gives 8/14/14/21/13/30.
- **Priors:**
  - Iterate the frames sorted by frame_id, with `rng = random.Random(config.PRIOR_SEED)`.
  - Draw `d = PRIOR_MAX_M * sqrt(rng.random())`, then `th = rng.uniform(0, 2π)`.
  - Then `lat_sc = lat + d·cos(th)/111320`, `lon_sc = lon + d·sin(th)/(111320·cos(lat))`. This is the formula of `submission/tools/perturb_sc.py`.
- **Debug:** in each split and band, the first `config.DEBUG_PER_BAND_PER_SPLIT` frames by frame_id.

**`tune100/` and `test400/`** follow the `diagnose_stages.py` dataset format:
- `metadata.csv` has the **original columns in their original order**, with `lat_sc` and `lon_sc` replaced (6 decimals).
- `images/<filename>` are symlinks to `config.DRONE_DIR/frames/<filename>`.

**`manifest.json`** records:
- the seeds
- the counts per (split, band)
- `priors_sha1`, the SHA-1 of the bytes of `frames.csv`, which every store copies

## 2. Map and tiles: `processed_data/` (written by `scripts/build_tiles.py`)

**`map_index.json`**:
```json
{"version": 1,
 "maps": [{"file": "<path relative to SAT_DIR>", "date": "YYYY-MM-DD", "stretch": [lo, hi],
           "pyramid": {"4": "pyramid/m0_d4.npy", ...}}],
 "levels": [...], "tile_px": 256, "stride_fraction": 0.5, "scene_order": "newest",
 "priors_sha1": "...", "tiles_sha1": "..."}
```
- `maps` is ordered **newest date first**. Ties are broken by file path.
- `pyramid` paths are relative to `processed_data/`.
- This is the same format as `submission/code/sd` `index.json`, so `vendor.mapsrc.MapSet.from_index(index, SAT_DIR, PROCESSED_DIR)` works on it.

**`tiles.npy`** is an (N, 5) float64 array with columns `[level_gsd, lat, lon, valid_frac, scene]`:
- `scene` is the index into `maps` of the first map with valid data at the tile centre.
- Rows are ordered by level (in `TILE_GSD_LEVELS` order), then by the `vendor.build.tile_centres` order.
- A tile is kept when two conditions hold:
  - `valid_frac >= TILE_MIN_VALID`
  - its centre lies inside at least one frame's search disc at that level: `hypot(e, n) <= SEARCH_RADIUS_M + SEARCH_MARGIN_M + hypot(centre_off_e, centre_off_n) + TILE_PX*level/2`, around `(lat_sc, lon_sc)`, using `vendor.geo.approx_offsets_m`.

**`tiles_u8.npy`** is (N, 256, 256) uint8, the rendered tiles: `np.rint(img*255)` from `MapSet.render(lat, lon, level, 256, 256)`, the same as serve.

`tiles_sha1` is the SHA-1 of `tiles.npy` bytes.

## 3. Feature stores: `processed_data/stores/<name>/`

Each store has three files:
- `data.npy`: float16, rows aligned with `tiles.npy`. Shape (N, d) for global descriptors, or (N, gh, gw, k) for patch stores.
- `manifest.json`, see below.
- `progress.json` while it is being built: `{"rows_done": int}`. Builds resume from it.

```json
{"name": "cls_L24", "kind": "cls|gem|vlad|patch|salad", "layer": 24, "dim": 1024,
 "grid": null | [gh, gw], "pca": null | {"model": "pca_L24", "k": 64}, "pool": null | 1 | 2 | 4,
 "vlad": null | {"vocab": "vocab_L20_c32", "proj": "vladproj_L20_c32", "k_in": 256},
 "l2": true, "dtype": "float16", "rows": N, "complete": true,
 "tiles_sha1": "...", "priors_sha1": "...", "created": "ISO time"}
```
- Global store names:
  - `cls_L{l}`
  - `gem_L{l}`
  - `vlad_L{l}_c{C}`, where the projected dimension is in the manifest
- Patch store names follow `patch_L{l}_pca{k}_g{gh}`. For example, `patch_L24_pca64_g16` has no pooling and `patch_L24_pca128_g8` has pool 2.

**`cre/index.py`** API:
```python
class TileIndex:
    def __init__(self, processed_dir: str): ...        # loads tiles.npy (+ map_index.json for maps / hashes)
    tiles: np.ndarray        # (N, 5)
    levels: list[float]      # sorted distinct level gsd present
    lat: np.ndarray; lon: np.ndarray; level: np.ndarray   # (N,) views
    def level_rows(self, g: float) -> np.ndarray       # int64 rows of that level, table order (np.isclose)
    def disc(self, g: float, lat0: float, lon0: float, radius_m: float):
        """-> (rows int64 table order, east m, north m) of level-g tiles with e^2+n^2 <= r^2, offsets from
        (lat0, lon0) by vendor.geo.approx_offsets_m (exactly as localise.py candidates())."""

class FeatureStore:
    def __init__(self, processed_dir: str, name: str): ...   # mmap data.npy (read-only), manifest
    name: str; manifest: dict; shape: tuple
    def rows(self, idx: np.ndarray) -> np.ndarray      # float32 copy of data[idx] (gathered in sorted order, returned
                                                       # in the order of idx)
    def check(self, tiles_sha1: str, priors_sha1: str) # raise ValueError on a mismatch or "complete": false
    @staticmethod
    def create(processed_dir, name, shape, manifest) -> "StoreWriter"   # open_memmap float16 + manifest
                                                                        # ("complete": false); resumable
class StoreWriter:
    rows_done: int
    def write(self, start: int, block: np.ndarray)     # rows [start, start+len); updates progress.json
    def close(self)                                    # flush, manifest "complete": true, remove progress.json
```

**`cre/qcache.py`** handles the query cache in `processed_data/queries/<aspect>/<frame_id>.npz`:
- `preview` u8, `preview_valid` bool, `preview_gsd`, `level`, `centre_offset_m` (2,), `lat_sc`, `lon_sc`
- `grid` (2,), `patch_valid` (h, w) bool
- for each l in `CACHE_LAYERS`: `cls_L{l}` (D,) float16 (L2-normalised) and `patches_L{l}` (h, w, D) float16 (raw)

```python
def save_query(processed_dir, query: Query, bundle: TokenBundle) -> str
def load_query(processed_dir, aspect: str, frame_id: str) -> tuple[Query, TokenBundle]   # float32 arrays
def load_frames(processed_dir) -> list[Frame]                                            # devset/frames.csv (+ meta
                                                                                         # from the split metadata.csv)
```

## 4. Models: `processed_data/models/`

**`pca_L{l}.npz`**, written by `scripts/fit_map_models.py`, contains `mean` (D,), `components` (Kmax, D) with eigenvectors as rows in descending eigenvalue order, `eigvals` (Kmax,), and `n`.
- It is fitted on **map tiles only**.
- `Kmax = 256`.

**`cre/pca.py`** API:
```python
class CovAccumulator:                                   # streaming mean/covariance, float64, torch, any device
    def __init__(self, dim: int, device="cpu"); def update(self, x: torch.Tensor)  # x (n, D)
    def finalize(self, kmax: int) -> "PCAModel"         # torch.linalg.eigh on the covariance
class PCAModel:
    mean, components, eigvals                           # numpy float32
    def save(self, path); @staticmethod def load(path) -> "PCAModel"
    def transform(self, x, k: int, whiten: bool = True)  # numpy or torch (...,D) -> (...,k):
                                                         # ((x-mean) @ comp[:k].T) / sqrt(eigvals[:k] + 1e-6) if whiten
def project_patches(patches, pca: PCAModel, k: int, pool: int):
    """(…, h, w, D) raw -> transform(k, whiten) -> average-pool pool x pool cells (floor h/pool, w/pool) ->
    L2-normalise each cell. numpy in -> numpy float32 out, torch in -> torch out. The SAME function builds
    patch stores and projects query patches."""
def project_valid(valid, pool: int)   # (…, h, w) bool -> (…, h//pool, w//pool): cell valid if >= half its patches valid
```
Because whitening is per component, the k-prefix of a whitened PCA-256 equals a whitened PCA-k, so one fit serves every k.

**`vocab_L{l}_c{C}.npz`** holds `centroids` (C, k_in): unit-norm cluster centres in the `pca_L{l}` whitened `k_in` space, with `k_in = 256`.

**`vladproj_L{l}_c{C}.npz`** holds the PCA (`mean`, `components`, `eigvals`) of the raw VLAD vectors (C·k_in), used to project to `d_out = 1024` with whitening. `PCAModel` can load this file.

**`salad_L{l}.pt`** comes later.

## 5. Scorers: `cre/scorers/` (contract in `base.py`)

Class names are fixed. `registry.py` maps the config `type` to the class.

| type | class | file | store_name() |
|---|---|---|---|
| `cls` | `ClsScorer(layer=24, centre=True)` | `cls.py` | `cls_L{layer}` |
| `gem` | `GemScorer(layer=24, p=3.0)` | `gem.py` | `gem_L{layer}` |
| `vlad` | `VladScorer(layer=20, clusters=32, k_in=256, d_out=1024, models_dir=None)` | `vlad.py` | `vlad_L{layer}_c{clusters}` |

**`ClsScorer`**
- `encode` returns the L2-normalised CLS.
- With `centre=True`:
  - In `prepare`, compute the per-level tile mean μ_L (float32 mean of the float16 store rows of that level) and the thermal mean μ_T (mean of the tune query descriptors).
  - `score` returns `unit(T − μ_level) @ unit(q − μ_T)` in float32.
  - **This must reproduce `submission/code/sd/localise.py` and `centring.py` exactly**: the centred float32 tile matrix per level, a dot product with the query.
- With `centre=False`, `score = T @ q`.

**`GemScorer`**: `x = patches − min over (B, h, w) per dim` (a positive shift computed per image), then `(mean over valid patches of x^p)^(1/p)`, then L2-normalised.

**`VladScorer`**:
1. Patches → `pca_L{l}` whitened `k_in` → L2 per patch.
2. Hard-assign each valid patch to its nearest centroid (cosine).
3. Sum the residuals `x − c` per cluster, then intra-normalise each cluster (L2, with empty clusters set to 0).
4. Flatten to C·k_in and L2-normalise.
5. Project with `vladproj` (whitened, `d_out`) and L2-normalise.
6. `score = T @ q`.

Fitting helpers in `vlad.py`:
- `spherical_kmeans(x: torch.Tensor (n, k), clusters, iters=30, seed=0) -> centroids`, with k-means++ init and a torch RNG seeded with `seed`.
- `raw_vlad(xproj, valid, centroids)`, used both for fitting `vladproj` and in `encode`.

## 6. Rerankers: `cre/rerankers/` (contract in `base.py`)

| type | class | file | params (defaults) |
|---|---|---|---|
| `chamfer` | `ChamferReranker` | `chamfer.py` | `symmetric=False` |
| `mnn` | `MnnReranker` | `mnn.py` | `tau=0.0, weighted=False` |
| `grid` | `GridReranker` | `grid.py` | `max_shift=None, min_overlap=0.5, psr=False` |

Notation: `S_n = q_flat @ tiles[n]_flatᵀ`, with shape (n_q_valid, gh·gw), using only valid query cells.

**Chamfer**
- `score = mean_i max_j S_ij`.
- With `symmetric`, the score is `0.5·(that + mean_j max_i S_ij)`.
- `debug["maxsim"]` is (N, hq, wq), with NaN for invalid cells.

**MNN**
- Count the pairs (i, j) where `j = argmax_j S_ij`, `i = argmax_i S_ij` and `S_ij > tau`.
- With `weighted`, sum `S_ij` over those pairs instead of counting them.
- `debug["pairs"]` is a list of N int arrays of shape (M, 4): `(qy, qx, ty, tx)`.

**Grid**
- Place the query grid's centre on the tile grid's centre at shift (0, 0). For every integer shift (dy, dx), with `|dy|, |dx| <= max_shift`, compute `C(d)`: the mean of `<q[u, v], t[u+dy', v+dx']>` over query cells that are valid and land inside the tile.
- The default for `max_shift` is the largest shift that keeps an overlap of at least `min_overlap` of the valid query cells.
- `score = max_d C(d)`. With `psr`, the score is `(peak − mean(C outside a 3x3 window around the peak)) / std(...)`.
- `offsets_m[n] = (dx*·cell_m, −dy*·cell_m)`, as (east, north). Row +1 is south.
- `debug["corr"]` is (N, 2S+1, 2S+1) and `debug["peak"]` is (N, 2) holding (dy, dx).

Every reranker must handle query grids that differ in size from the tile grid (h and w independent) and must work on the CPU. It may also use CUDA through a `device` param, with default `"cpu"`.

## 7. Retrieval: `cre/querying.py`, `cre/extract.py`, `cre/retriever.py`, `cre/registry.py`

**`querying.make_query(prepared: dict, frame: Frame, aspect: str, policy: LevelPolicy) -> Query`**. Here `prepared` is the output of `vendor.query.prepare`. The three aspect modes:
- **`squash`** is exactly `prepare()`'s preview (256×256 `INTER_AREA`/`INTER_LINEAR` as there) with its `preview_gsd`. The valid mask is the same resize applied to `valid` (nearest, then `>0.5`). The level is `policy.choose(preview_gsd)`.
- **`pad`** keeps the aspect ratio:
  - Scale so the long side is 256 px (same interpolation rule).
  - Pad with zeros, symmetrically (any odd pixel goes bottom/right), up to the next multiple of 16 on each side; the pad is invalid.
  - `preview_gsd = long-side metres / 256`.
  - The level is `policy.choose(preview_gsd)`.
- **`native`**:
  - `g0 = max(ho, wo)·gsd / 256`, then `level = policy.choose(g0)`.
  - Resample the north-up image to GSD = `level` exactly. The output size is `round(wo·gsd/level)` × `round(ho·gsd/level)`, padded symmetrically (any odd pixel goes bottom/right) to multiples of 16.
  - `preview_gsd = level`.
  - **The image centre must stay the footprint centre**, which is what the grid reranker relies on.

**`extract.DinoExtractor(model_dir=config.DINO_DIR, device="auto", dtype=config.DINO_DTYPE)`**
- Preprocessing is the same as `vendor.models.DinoEncoder`: grey u8 → /255 → 3 channels → ImageNet mean/std from `preprocessor_config.json`, with bf16 on CUDA and fp32 on the CPU.
- Forward hooks on `model.layer[l-1]` capture the block outputs, and `model.norm` is applied.
- Token layout: index 0 is CLS, then 4 registers, then the patches row-major.
- `__call__(images_u8 (B, H, W), layers) -> {l: (cls (B, D) L2-normalised float32, patches (B, h, w, D) float32)}` as torch tensors on the device. One forward pass, no grad.
- `bundle(preview_u8, preview_valid, layers=config.CACHE_LAYERS) -> TokenBundle` (numpy). `patch_valid` comes from average-pooling the valid mask over 16×16 and keeping values `>= 0.5`.
- **Layer 24's CLS must equal `vendor.models.DinoEncoder` output** to 1e-3, because it is the same computation.

**`retriever.CoarseRetriever`**:
```python
CoarseRetriever(index: TileIndex, scorer: GlobalScorer, global_store: FeatureStore,
                reranker: Reranker | None = None, patch_store: FeatureStore | None = None, pca: PCAModel | None = None,
                shortlist_n=100, shortlist_nms=False, fuse_alpha=1.0, top_k=TOP_K, nms_tiles=NMS_RADIUS_TILES)
.retrieve(query: Query, bundle: TokenBundle, max_k: int | None = None, debug: bool = False) -> RetrievalResult
```
Steps (time each one in `timings_ms`):
1. **Level and disc.**
   - `g = query.level`, `tile_m = TILE_PX*g`.
   - `radius = SEARCH_RADIUS_M + SEARCH_MARGIN_M + hypot(centre_offset) + tile_m/2`.
   - `rows, e, n = index.disc(g, lat_sc, lon_sc, radius)`.
2. **Global scores.** `q = scorer.encode_numpy(bundle.cls[l], bundle.patches[l], bundle.patch_valid)`, then `s = scorer.score(q, global_store.rows(rows), g)`. The global order is `np.argsort(-s)`, as in serve, which is not a stable sort.
3. **Shortlist** (only with a reranker):
   - Take the first `shortlist_n` of the global order.
   - With `shortlist_nms`, take the first `shortlist_n` that survive NMS instead.
4. **Rerank and fuse.**
   - Query patches: `pca.project_patches(bundle.patches[l], pca, k, pool)` and `project_valid`, with k and pool from `patch_store.manifest`.
   - Tile patches come from `patch_store.rows(shortlist)`.
   - `cell_m = DINO_PATCH*pool*g`.
   - `fused = α·z(global) + (1−α)·z(rerank)`, where `z` is a z-score within the shortlist (std 0 maps to 0).
   - The shortlist is re-sorted by fused score, descending and stable. Candidate centres move by `offsets_m` when they are given.
   - `order_rows` is the shortlist in fused order followed by the remaining disc rows in global order. Their fused value is NaN, and they are never shifted.
5. **NMS.**
   - Greedy over `order_rows`: drop a candidate within `nms_tiles·tile_m` of any kept candidate, using the (possibly shifted) e/n.
   - Stop at `max_k or top_k` candidates.
   - **Without a reranker, this must reproduce `localise.py` `candidates()` exactly.**

**`registry.build_retriever(cfg: dict, processed_dir=PROCESSED_DIR) -> tuple[CoarseRetriever, dict]`**
- Loads the index, the stores and the PCA.
- Calls `scorer.prepare` with the encoded **tune-split** queries of `cfg["aspect"]`, loaded through `qcache`.
- Checks the store hashes.
- Returns the retriever plus `info` (the store manifests).

Pipeline config, `configs/<id>.json`:
```json
{"id": "p1_cls_chamfer", "aspect": "squash",
 "scorer": {"type": "cls", "layer": 24, "centre": true},
 "reranker": null | {"type": "chamfer", "store": "patch_L24_pca64_g16", "params": {}},
 "shortlist_n": 100, "shortlist_nms": false, "fuse_alpha": 0.5, "top_k": 16, "nms_tiles": 0.5,
 "notes": "free text"}
```

## 8. Evaluation outputs: `results/<split>/<pipeline_id>/` (written by `scripts/evaluate.py`)

Ground-truth terms:
- **Footprint centre**: `vendor.geo.local_to_latlon(centre_off_e, centre_off_n, lat_gt, lon_gt)`.
- **Hit tiles**: disc rows whose tile centre is within `tile_m/2` of the footprint centre, by haversine.
- A candidate is a **hit** when its candidate centre (lat, lon) is within `tile_m/2` of the footprint centre.

**`frames.csv`** has one row per frame, with these columns:
- **Frame:** `frame_id, split, band, alt, aspect, level, tile_m, n_disc, prior_offset_m`
- **True tile:** `true_row`, the disc row nearest the footprint centre, and `true_dist_m`.
- **Ranks:**
  - `best_hit_global_rank`: 1-based rank, in the global order, of the best-ranked hit tile. Empty if there are no hit tiles.
  - `in_shortlist`: 0 or 1, or empty without a reranker.
  - `best_hit_order_rank`: the same, in `order_rows`.
  - `first_hit_rank`: 1-based rank among the NMS-ed candidates, up to `EVAL_MAX_K`. Empty means none.
- **Hit flags:** `hit_at_1, hit_at_2, hit_at_4, hit_at_8, hit_at_16`, each 0 or 1.
- **Loss cause:** `loss_cause` takes the first value in this list that applies:
  1. `hit`: first_hit_rank ≤ 16.
  2. `outside_index`: there are no hit tiles.
  3. `nms_drop`: a hit tile is in `order_rows` before the position of the 16th kept candidate, but was suppressed.
  4. `shortlist_miss`: there is a reranker and no hit tile is in the shortlist.
  5. `rerank_drop`: there is a reranker, a hit tile is in the shortlist, and it is not a hit.
  6. `global_miss`: everything else.
- `offset_err_m`: for pipelines with offsets, the distance from the first hit candidate's centre to the footprint centre.
- **Timings:** `t_global_ms, t_rerank_ms, t_nms_ms, t_total_ms`.

**`candidates.csv`** holds the top 16 per frame, with columns `frame_id, rank, row, lat, lon, tile_lat, tile_lon, global_score, rerank_score, fused_score, off_e, off_n, dist_m, hit`.

**`summary.json`**:
```json
{"pipeline": <cfg>, "split": "tune|test", "n_frames": int, "created": "...",
 "hit_at": {"1": f, ..., "200": f},                       # every K in 1..EVAL_MAX_K
 "hit_at_by_band": {band: {"1":..,"2":..,"4":..,"8":..,"16":..,"32":..,"64":..,"100":..,"200":..}},
 "shortlist_recall": {"16": f, "32": f, "50": f, "100": f, "200": f, "400": f, "1000": f},  # best_hit_global_rank <= N
 "loss_causes": {cause: count}, "loss_causes_by_band": {band: {cause: count}},
 "mean_first_hit_rank_le16": f, "timings_ms_median": {...}, "stores": {name: manifest}}
```

**`debug/<frame_id>.npz`** is written only for frames with `debug=1`. Keys:
- `disc_rows, disc_lat, disc_lon, disc_scores`
- `order_rows, order_fused, shortlist_rows`
- `true_row`, `fp_lat`, `fp_lon` (the footprint centre), `lat_sc`, `lon_sc`, `tile_m`, `level`
- `preview`, `preview_valid`
- `cand_rows` (top 16), `cand_lat`, `cand_lon`, `cand_hit`
- `tile_u8`: (6, 256, 256), the tiles of `cand_rows[:5]` plus `true_row`, taken from `tiles_u8.npy`
- `q_pca3`: (h, w, 3), the query patches through `pca` with k=3, not whitened, min-max scaled to [0, 1]. Same for `t_pca3`: (6, gh, gw, 3) for the same 6 tiles. Both are omitted when there is no PCA model.
- Reranker debug for the same 6 tiles: `rr_maxsim`, `rr_pairs_<i>`, `rr_corr`, `rr_peak`, depending on the type.

**`scripts/compare.py A B`** compares two `frames.csv` files over the same frames:
- Paired bootstrap with 10 000 resamples and seed 0, giving Δ hit@{1, 4, 8, 16} with a 95 % CI.
- Gained and lost frame lists.

It writes `results/<split>/compare_<A>__<B>.json`.

## 9. Visualisation: `cre/viz.py` (matplotlib + pandas only)

Every function takes already-loaded data or a reports directory, returns a matplotlib `Figure`, and never calls `plt.show()`. Required functions:
- `load_reports(reports_dir, split, pipelines=None) -> dict[id, {"frames": DataFrame, "cands": DataFrame, "summary": dict}]`
- `fig_hit_at_k(reports, by_band=False, kmax=200)`
- `fig_shortlist_recall(reports)`
- `table_hit(reports, ks=(1, 4, 8, 16), baseline=None) -> DataFrame` (includes compare CIs if present)
- `fig_loss_causes(reports, by_band=True)`
- `fig_gain_loss(reports, a, b)`
- `fig_loss_vs_disc(reports)`
- `fig_score_margins(reports)`
- `fig_example(debug_npz_path)`: preview, top 5 candidates and the true tile, the disc heatmap, PCA3 images, and the reranker panels
- `fig_failure_gallery(reports, pipeline, split_reports_dir, n=6)`
- `fig_sweep(reports, param_x, param_y, metric="hit_at_16")`: reads the param values from `summary["pipeline"]`
- `fig_cost(reports, store_sizes: dict)`
- `fig_data_overview(processed_dir)`: map footprint, drone points, prior discs, scene boundaries, altitude histograms
