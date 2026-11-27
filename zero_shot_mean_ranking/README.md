# Zero-shot tile retrieval: mean/median rank on a sqrt(2) GSD ladder

<<<<<<< Updated upstream
=======
## data-ref2: DINOv3-L/16 concatenated patch tokens, highest 450

### CFOG and RIFT on the canonical Pokhran 180/320 split

The runner recreates the seed-0 shuffle, perturbed priors, and 30-row block
split from the original metadata. It verifies both canonical checksums and
accepts either `data-ref2/images/metadata.csv` or the nested `d1/images/` layout.
Use `--split-only` to generate the split before building the CLS cache.

```bash
python zero_shot_mean_ranking/tools/dinov3/ref2_patch_retrieval.py \
  --n 500 --embedding cls --device cuda --output artifacts/ref2-dinov3-l16-cls-all500

python zero_shot_mean_ranking/tools/dinov3/ref2_tune_test_handcrafted.py --device cuda --workers 8
```

The shortlist uses raw CLS, one covering GSD, and up to 128 tile centres inside
5 km of the saved perturbed prior. CFOG sigma and RIFT patch size/consensus
tolerance are swept in three predefined settings on the 180 tune frames. Each
method picks its own highest tune Recall@16, with ties preferring the default
settings, then runs with those settings on the 320 test frames. Candidate
hit flags use GT containment. `--centre gt` retains the previous GT-centred
search for a separate comparison. Use a distinct `--output` for that run.

Results appear under `artifacts/ref2-cfog-rift-tune180-test320/`, including
`tune_recall_at_16.csv`, `selected_settings.json`, and `test_recall_at_16.csv`.
The rerankers also need SciPy in the remote environment.

If the 450-image CLS cache survived, use `ref2_expand_cls_cache.py
--existing-levels-only` to build the 500-image cache from it. The saved
satellite vectors are reused even if the tile PNGs were deleted. The tune/test
runner reconstructs missing shortlisted PNGs from the original PAN maps and
saved tile table under `<output>/restored_tiles/`. A map stored only in a ZIP
may need to be extracted before its windows can be read efficiently.

### CFOG and RIFT on the top 128 raw CLS candidates

Run from the repository root after rebuilding the CLS cache, tile PNGs and query
previews. This uses the same 400 validation filenames, covering GSD rule and
GT-centred 5 km tile-centre filter as the 100/400 experiment.

```bash
RUN=artifacts/ref2-dinov3-l16-patch-concat-top450
SHORTLIST="$RUN/cls_raw_top128_gt5km"

python zero_shot_mean_ranking/tools/dinov3/ref2_rerank_headroom.py \
  --source "$RUN" --results "$SHORTLIST" \
  --frames "$RUN/train100_val400_jointpca/validation_frames.csv" \
  --embedding cls --variant raw --centre gt --radius-m 5000 \
  --exact-radius --nms-tiles 0 --max-n 128 --device cuda

python zero_shot_mean_ranking/tools/dinov3/ref2_handcrafted_rerank_replay.py \
  --source "$RUN" --headroom "$SHORTLIST" --max-n 128 --workers 8
```

`$SHORTLIST/handcrafted_rerank_top128/recall_at_16.csv` compares raw CLS cosine,
CFOG peak and RIFT inlier order. A hit means at least one of the first 16 tiles
contains GT. Queries with fewer than 128 candidates use every eligible tile.
Empty shortlists count as misses. Shortlist recall is the fraction of queries
with a correct tile anywhere in the input shortlist.

### Held-out calibration: lowest 100 / remaining 400, CLS and joint PCA

This experiment starts with all **500** thermal images, sorts altitude ascending
with stable metadata-order ties, reserves the **lowest 100** for calibration, and
evaluates the **remaining 400**, in descending altitude order. Current altitude
ranges are calibration **100.599998–290.399994 m**, validation
**290.799988–2016.599976 m**. No calibration query appears in validation results.

Copy these four scripts under `zero_shot_mean_ranking/tools/dinov3/` to the remote
PC, retaining their filenames:

- `ref2_train100_val400.py` (new entry point)
- `ref2_patch_retrieval.py`
- `ref2_gt5km_retrieval.py` (latest single-covering-GSD version)
- `ref2_pca_cls_retrieval.py` (provides the batched reference-only PCA fitter)

Run from the repository root in the existing CUDA environment:

```bash
python zero_shot_mean_ranking/tools/dinov3/ref2_train100_val400.py --source artifacts/ref2-dinov3-l16-patch-concat-top450 --data-root data-ref2 --device cuda
```

The images/metadata directory is auto-detected as `data-ref2/images/` or
`data-ref2/d1/images/`; override `--images` and/or `--metadata` if necessary.
The original 450-image source cache must contain all 400 validation filenames,
with completed raw CLS and patch caches aligned to its `selected_frames.csv`.
This is true for the current data. The script reuses those 400 validation CLS
and patch vectors and all reference embeddings. Of the 100 calibration CLS
vectors, 50 are also in the old cache; only the missing **50** need new DINOv3-L/16
forward passes. Their input preparation matches the previous north-up previews.
Use the same pretrained weights as the source run; `--weights-root` optionally
specifies the local encoder directory containing `dinov3_l16/`.

The three methods, each with a final descriptor dimension of **1024**, are:

1. **`cls_raw`**: unchanged unit CLS descriptors.
2. **`cls_centred`**: compute `mu = mean(unit_CLS(calibration_100))`, then use
   `normalize(unit_CLS - mu)` for **both validation queries and reference tiles**.
   This uses one common, fixed training mean. There are no opposite validation
   folds and no separate reference-level mean in this method. The 400 validation
   vectors never contribute to `mu`. The saved centre is
   `<output>/calibration/cls_mean.npy`; the 100 calibration vectors and provenance
   are saved beside it.
3. **`joint_pca1024`**: concatenate the saved unit patch-concat and raw unit CLS
   blocks **first** (263,168 dimensions), globally normalize that concatenation,
   and apply a single reference-fitted **PCA to 1024 dimensions**, followed by L2
   normalization for cosine scoring. CLS is part of the PCA input, not appended
   after PCA. This method does not use the calibration CLS mean. PCA fits only
   reference tiles across the saved levels, without whitening; validation queries
   only receive the fitted transform. Fitting a nondegenerate 1024-component PCA
   on 100 calibration images would be impossible (at most 99 centred directions),
   so the unlabelled reference bank is the PCA fitting population.

Every validation query searches **one covering GSD**, with candidate tile centres
within **5 km of GT** used as the approximate coordinate. The same candidate sets
and GSD assignments are used for all three methods. Each method produces exactly
400 per-frame rows. Reference overlap and truth containment are handled as before.

Default output: `<source>/train100_val400_jointpca/` (override `--output`):

- `calibration_frames.csv`, `validation_frames.csv`: the disjoint 100/400 split.
- `comparison.csv`: overall raw CLS, fixed-centred CLS and joint PCA results.
- `results_by_gsd.csv`: each method's metrics for queries assigned to each GSD.
- `<method>/summary.csv`, `<method>/per_frame_dinov3_l16.csv`: incremental metrics
  and individual ranks/distances, with `n_expected=400` and centring policy.
- `candidate_counts_per_query.csv`, `candidate_counts_by_gsd.csv`: validation-only
  candidate counts at selected levels.
- `assignment_audit.csv`: one GSD/result assignment per validation query/method.
- `calibration/`: fitted train-100 CLS mean, vectors and missing-query previews.
- `embeddings/joint_pca1024/`: the joint-input PCA model, provenance and projected
  1024-dimensional validation/reference descriptors.

Raw/centred CLS CSVs are produced before the expensive first PCA fit begins.
PCA and calibration artefacts are cached; the same command reuses completed
artefacts on subsequent runs. PCA batch/sketch/seed options match the previous
PCA runner and the first fit still needs several GB of workspace and multiple
reference-bank reads. `--prepare-only` builds calibration/PCA artefacts without
scoring. `--split-only` validates and writes only the split, requiring no CUDA,
embeddings or map processing. Original experiment artefacts remain separate.

### Final experiment: one covering GSD per query, GT-centred 5 km, three descriptors

To use each query's **ground truth as the assumed approximate coordinate** and
re-score raw CLS, centred CLS and patch concatenation together, copy the latest
`tools/dinov3/ref2_gt5km_retrieval.py` (it imports `tools/dinov3/ref2_patch_retrieval.py`)
within this snapshot to the remote PC, then run from the repository root:

```bash
python zero_shot_mean_ranking/tools/dinov3/ref2_gt5km_retrieval.py --source artifacts/ref2-dinov3-l16-patch-concat-top450 --device cuda
```

This requires the completed original patch and raw CLS caches, `tiles.csv`,
`selected_frames.csv`, `levels.json`, and saved query `metadata.json` files. It
does not extract maps, re-tile or re-encode. It uses the saved 450 highest-altitude
queries. **First assign each query exactly one GSD**, the finest reference level
equal to or larger than its thermal preview GSD (with the existing ladder's
1e-4 relative rounding tolerance). For example, a preview GSD of 4.4 selects
the 4.48 level if that is the next available level. Query geometry, radius masks,
candidate counts, and rankings are computed **only at that assigned level**.
The query is never ranked at the other GSDs. A tile is an eligible
candidate iff its **centre is at most 5,000 m from GT** (great-circle distance).
Tiles from all four maps count separately, including overlap. Tiles merely
intersecting the circle while their centres are outside are excluded, matching
the previous radius convention. Ground truth also defines the correct-tile
containment test used for ranks and position errors.

This is the requested GT-centred controlled experiment; it does not simulate an
approximate coordinate displaced from GT. In the local saved 450-frame selection,
the supplied prior coordinates already equal GT. Therefore original results with
the same 5 km radius, covering levels and centring method may be identical.
Centred CLS retains the previous opposite-fold query means and all-reference
mean at each GSD; candidate eligibility/ranking is restricted to the 5 km circle.

For each of the three methods, every query contributes one result to its assigned
GSD's summary, and once to the overall summary. Thus a complete run has **450
per-frame rows per method**, rather than 450 multiplied by the number of GSDs.
The runner checks filename uniqueness, assigned GSD and exact candidate counts
after every method and rejects results that violate this rule.

New CSVs are written under `<source>/final_gt5km_cover/` (override with `--results`):

- `comparison.csv`: overall `auto_cover` results for all three descriptors,
  including `median_rank`, `mean_tile_center_distance_m`, hit@K and coverage.
- `summary.csv`, `per_frame_dinov3_l16.csv`: patch concatenation.
- `cls/summary.csv`, `cls/per_frame_dinov3_l16.csv`: raw CLS.
- `cls_centred/summary.csv`, `cls_centred/per_frame_dinov3_l16.csv`: centred CLS.
- `results_by_gsd.csv`: all three methods' per-GSD summaries. A GSD's `n_frames`
  and `median_rank` use **only queries assigned to it**, not all 450 queries.
- `candidate_counts_per_query.csv`: exactly one row per query, with its thermal
  preview GSD, selected reference GSD and number of eligible tiles within 5 km.
- `candidate_counts_by_gsd.csv`: reference-bank size; minimum/mean/median/maximum
  candidates for queries **assigned to that GSD**; query count assigned to it;
  total eligible query-tile pairs; and unique reference tiles scored for that group.
  Unused levels have zero assigned queries and blank candidate statistics.
- `assignment_audit.csv`: one row per query, with its selected GSD and a result
  count of **1** for each completed method, making duplication easy to check.

Candidate counts vary with query location, so there is no single count shared by
all queries at a GSD. Both `mean_candidates_checked` and
`mean_candidates_within_5km` describe assigned queries only. The scorer batches the
assigned queries against their candidate union and masks ineligible pairs before
ranking. Thus `total_scored_query_tile_pairs` can exceed
`total_eligible_query_tile_pairs`; only eligible tiles affect retrieval results.

Counts are saved before loading embeddings. Each experiment's summary updates
after every scored level; `comparison.csv` updates after each completed experiment.
Original result CSVs are preserved. `n_candidates` in each per-frame result is the
number eligible within the circle at that query's covering level. To get just the
counts without reading embeddings or running similarity scoring:

```bash
python zero_shot_mean_ranking/tools/dinov3/ref2_gt5km_retrieval.py --source artifacts/ref2-dinov3-l16-patch-concat-top450 --counts-only
```

### Visual inspection of matches

Copy `tools/dinov3/visualize_ref2_matches.py` within this snapshot to the remote PC
and run from the repository root:

```bash
python zero_shot_mean_ranking/tools/dinov3/visualize_ref2_matches.py --run artifacts/ref2-dinov3-l16-patch-concat-top450
```

It creates `<run>/match_gallery.html`, a self-contained HTML report with embedded
images that can be copied to a local PC and opened in a browser, and
`match_gallery.csv` listing the selected examples. No retrieval rerun, GPU or
embeddings are needed. It reads `tiles.csv`, `selected_frames.csv`, both
`cls/per_frame_dinov3_l16.csv` and `cls_centred/per_frame_dinov3_l16.csv`, plus
`queries/<filename-stem>/north_up_preview.png` and `tiles/<top_tile>` PNGs.

Three groups show up to ten distinct queries each:

- Raw CLS top-1 contains ground truth (`rank == 1`), a sample with fixed seed 42.
- Raw CLS top-1 is incorrect and its unshifted centre is at least 1,000 m from GT,
  sorted by distance descending. Change the threshold with `--far-m 500`.
- Raw CLS was correct but centred CLS was incorrect for the same query, selected
  GSD and candidate count, sorted by centred selection distance descending.

Each example shows the north-up query and predicted tile, with a red GT cross
when inside the tile and a cyan tile-centre marker. The first two groups also
show one reference tile containing GT at that GSD for context; this context tile
is not a ranked prediction. The third group shows raw and centred predictions
side by side. Captions include rank, selected GSD, candidate count and centre
distance. Images may have different ground footprints despite equal display size.
If fewer than ten qualifying examples exist, all available examples are shown
without duplicating entries. Query overlap between different groups is allowed.

Use `--baseline pca_patch_cls` or `--baseline patch_concat` to change the first
two groups; the third always compares raw CLS and centred CLS. `--n`, `--seed`
and `--output path/to/gallery.html` customize count, sampling and destination.
The script only needs numpy, pandas, Pillow and pyproj from the existing environment.

### PCA-reduced patch descriptors concatenated with CLS

Once both the patch-concat and raw CLS embedding caches have finished, run:

```bash
python zero_shot_mean_ranking/tools/dinov3/ref2_pca_cls_retrieval.py --device cuda --output artifacts/ref2-dinov3-l16-patch-concat-top450
```

Copy **both** `tools/dinov3/ref2_pca_cls_retrieval.py` (new) and the updated
`tools/dinov3/ref2_patch_retrieval.py` within `zero_shot_mean_ranking/` to the remote
PC. The new runner imports the existing runner and snapshot pipeline scripts.
It loads the saved 262,144-dimensional, normalized **concatenated patch descriptor
per image**, fits a single **1024-component PCA on all reference tiles only**
(all four maps and saved GSD levels), and applies the same transform to references
and queries. The 450 queries and ground-truth labels do not participate in PCA fitting.
At least 1,025 reference tiles are required. This reduces the entire spatially
ordered descriptor; it does not apply a separate PCA independently to each patch.

For each image the final descriptor is:

```text
patch block = L2_normalize(PCA_1024(saved_patch_concat))
CLS block   = L2_normalize(saved_raw_CLS)
descriptor  = L2_normalize(concat(patch block, CLS block))  # 2048 dimensions
```

PCA subtracts its reference-fitted patch mean and does not whiten. CLS is not
centred. The two normalized blocks have equal weight; their fused cosine equals
the average of the reduced-patch cosine and CLS cosine. PCA is fit on the cached
unit patch descriptors, as these are the saved inputs. The script never loads an
encoder, extracts maps or generates tiles. It requires the four completed cache
pairs (each `.npy` and `.json` completion stamp):

```text
<output>/embeddings/dinov3_l16/queries.npy
<output>/embeddings/dinov3_l16/tiles.npy
<output>/embeddings/dinov3_l16/cls/queries.npy
<output>/embeddings/dinov3_l16/cls/tiles.npy
```

PCA uses a batched randomized range approximation with seed 42, 16 oversamples,
and one stabilized power iteration by default. It never forms the prohibitive
262,144 x 262,144 covariance matrix. **The first PCA fit is still substantial**:
the default method reads the reference bank in five passes, then projects each
reference once more. Workspace includes several roughly 1.1 GB feature/sketch
matrices and a reference-count x 1040 matrix; `--pca-batch-size 32` reduces input
batch memory but does not remove the PCA matrix workspace. Progress is printed
during each pass. `--pca-power-iterations 0` reduces fitting to three reference
passes, with a potentially less accurate approximation; changing PCA settings
invalidates the derived cache and fits a new transform.

The fitted mean/components, variance estimate, source signatures, and fused
descriptors are cached under `<output>/embeddings/dinov3_l16/pca_patch_cls/`.
The components alone take approximately 1 GiB; fused descriptors take 8 KiB per
image. Rerunning the same command reuses the completed model/descriptors. Use
`--prepare-only` to stop after building them; use `--score-only` to require already
completed fused caches. Original patch and CLS caches are preserved.

Retrieval uses the original selected images, each query's covering GSD, saved
candidate radius, and the same ranking/distance metrics. Only eligible candidates
at that covering level are scored. Results are separate:

```text
<output>/pca_patch_cls/summary.csv
<output>/pca_patch_cls/per_frame_dinov3_l16.csv
```

Read `median_rank` and `mean_tile_center_distance_m` in the `auto_cover` summary
row. CSVs update after each scored GSD group. CPU tests (small synthetic inputs):

```bash
python -m unittest discover -s zero_shot_mean_ranking/tests -p 'test_ref2*.py' -v
```

### Original patch / CLS runner

Run from the **repository root**, in the existing CUDA environment with the
dependencies in `zero_shot_mean_ranking/tools/dinov3/requirements.txt`:

```bash
python zero_shot_mean_ranking/tools/dinov3/ref2_patch_retrieval.py --device cuda --batch-size 8
```

This runner uses only pretrained `dinov3_l16` (LVD-1689M), without fine-tuning.
It selects exactly the highest 450 `alt` values from `data-ref2/images/metadata.csv`
(automatically falling back to `data-ref2/d1/images/metadata.csv`),
preserving metadata order for ties. The current selection spans **170.699997 to
2016.599976 m**, out of 500 frames. It saves the selection as `selected_frames.csv`.
`--n` can reduce this for debugging, but cannot exceed 450.

At 256 x 256 input, the descriptor concatenates the 256 final-layer patch tokens,
each of dimension 1024, in their original spatial order: **262,144 dimensions**.
CLS and all four register tokens are removed. One L2 normalization is applied to
the entire concatenated vector; scoring is raw cosine similarity. There is no
patch averaging, patch matching, centering, or PCA. Patch concatenation is the
default; `--embedding cls` runs the same experiment with only the final-layer
1024-dimensional CLS token, also globally L2-normalized for cosine similarity.

To compare CLS with an existing patch-concat run, reuse its output directory:

```bash
python zero_shot_mean_ranking/tools/dinov3/ref2_patch_retrieval.py --embedding cls --device cuda --batch-size 8 --output artifacts/ref2-dinov3-l16-patch-concat-top450
```

This reuses the same selected queries, prepared previews, map tiles and GSD
ladder when the input/preparation settings match. The encoder must run again to
extract CLS: the CLS token cannot be recovered from the saved patch descriptors.
CLS embeddings go to `<output>/embeddings/dinov3_l16/cls/`; its CSVs and scoring
status go to `<output>/cls/`. Existing patch embeddings and CSVs are preserved.
If you changed overlap/radius/data/model paths in the original run, pass the same
settings for CLS. Both modes score only covering levels with identical ranking rules.
After CLS encoding completes, `--embedding cls --score-only` can score its caches.

For **centred CLS**, reuse the same completed CLS embeddings without encoding again:

```bash
python zero_shot_mean_ranking/tools/dinov3/ref2_patch_retrieval.py --embedding cls --variant centred --score-only --device cuda --output artifacts/ref2-dinov3-l16-patch-concat-top450
```

Results are saved separately to `<output>/cls_centred/summary.csv` and
`<output>/cls_centred/per_frame_dinov3_l16.csv`, marked `variant=centred`.
If CLS embeddings do not exist yet, omit `--score-only` to encode and score.
The centring operates on the cached **L2-normalized CLS descriptors**: subtract
the mean of **all reference tiles at that GSD** from reference descriptors, and
subtract the opposite-fold query mean from each query (even selection indices
use the mean of odd indices and vice versa, across the full selected query set).
Normalize both centred vectors again, then compute cosine similarity. The means
use no ground-truth matches. Tile means are computed before candidate-radius
filtering. At least two queries are required. The fold/per-level centring rule
matches the previous experiment, but these caches contain unit CLS vectors;
subtracting means of unnormalized model outputs can give different results.
Only the covering GSD is searched, just as for raw CLS and patch concatenation.

For each query, all eligible candidate tiles at its selected covering level are
ordered by descending cosine similarity. The query's `rank` is the 1-based rank
of the **first tile containing the ground-truth location**. If overlap or map
overlap yields several correct tiles, the best rank is used. The top predicted
candidate always has rank 1, whether correct or incorrect. `median_rank` is the
median of the ground-truth ranks over queries with at least one correct candidate;
it excludes queries with no correct candidate. For example, a correct tile with
five higher-scoring candidates has rank 6. The default candidate set is the 5 km
prior-centred region, rather than every tile across all maps and GSDs.

In the per-frame CSV, `chance_rank = (n_candidates + 1) / (n_true_tiles + 1)` is
the expected rank of the first correct tile under uniformly random ordering.
It accounts for overlap/multiple correct tiles. For example, 99 candidates and
one correct tile give a chance rank of 50. It is undefined if no correct candidate
exists. `rank_ratio` in the summary averages each valid query's `rank / chance_rank`;
values below 1 indicate better-than-random average relative rank.

Distance metrics report how far the **top-1 predicted tile's unshifted centre**
is from the query's ground-truth coordinates (great-circle distance in metres).
`tile_center_distance_m` is recorded per frame, with the tile-centre and truth
coordinates. `mean_tile_center_distance_m` and `median_tile_center_distance_m`
are recorded in each summary row. The average includes every query with a
selected tile, even when no correct tile exists in its candidate set; it excludes
queries with no selected tile. `n_selected_tiles` gives this denominator.
The existing `error_m`/`median_error_m` metrics retain the pipeline's query-derived
offset correction; they can differ from these unshifted centre distances.

To add the distance metrics to already finished patch, raw CLS and centred CLS
CSVs, without encoding or scoring again, copy the updated runner and run:

```bash
python zero_shot_mean_ranking/tools/dinov3/ref2_patch_retrieval.py --update-distances-only --output artifacts/ref2-dinov3-l16-patch-concat-top450
```

This updates existing per-frame CSVs and their existing summary CSVs under the
output root, `cls/`, and `cls_centred/`. It needs `tiles.csv` and
`selected_frames.csv`, but no GPU, model weights, embedding arrays or source maps.
It preserves ranking results. Use `mean_tile_center_distance_m` in the
`auto_cover` summary row for the overall average distance. Stop any process still
writing those result files before updating them.

All four new Cartosat-3 PAN products (`2684532111`, `2684532121`, `2684532171`,
`268453231`) contribute to a shared candidate bank at each level. Overlapping
scenes remain separate candidates. The runner prefers `<product>/BAND.tif`; if
absent, it extracts that raster sequentially from its corresponding ZIP into the
output directory. Extraction needs approximately **44.7 GB** in total. It uses
the full-resolution GeoTIFFs, rather than the notebook overview/chip caches.

The previous runner supplies query preprocessing (undistortion, 2–98 percentile
stretch, north-up 256 x 256 preview, no DEM), reference tiling (PAN replicated to
three channels), a sqrt(2) GSD ladder anchored at the map's native resolution, and
the summary metrics. Defaults retain the latest experiment's **50% tile overlap**
(`--overlap 128`) and **5 km candidate radius around `lat_sc, lon_sc`**.
Use `--overlap 0` for the original nonoverlapping grid or `--radius-km 0` for all
reference tiles, with a fresh output directory when changing settings.
Ground truth is used for containment/ranking and position-error evaluation.
In this dataset the supplied prior coordinates equal the ground-truth coordinates,
so the default radius is a truth-centred search region; use radius 0 to evaluate
retrieval over the entire reference bank.

Descriptors are stored as float32 disk-backed `.npy` arrays, approximately **1 MiB
per tile/query**; allow additional disk space proportional to the tile count,
plus tile PNGs. Each query now searches **only the finest level whose GSD is equal
to or larger than its north-up thermal preview GSD** (`auto_cover`, using the
existing ladder's rounding tolerance). It does not search every GSD or evaluate
nearest-scale `auto`. Queries are grouped by covering level; levels with no assigned
queries are skipped, as are tiles outside every assigned query's candidate radius.
Each group's query descriptors remain on the GPU while tile chunks are streamed,
using float32 matrix products. Progress is printed at least every tile chunk that
takes the elapsed interval past five seconds, and at the end of each level.
`--tile-chunk 64 --query-chunk 32` controls tile input and matrix-product chunk sizes;
all queries assigned to the current level remain resident (at most 450 MiB).
These settings are independent of the encoder's `--batch-size`.
Cache signatures cover inputs, selection, preprocessing,
model source/precision, and local weight files. Interrupted embedding writes are
recomputed on the next run.

Default output: `artifacts/ref2-dinov3-l16-patch-concat-top450/`, containing
`experiment.json`, `selected_frames.csv`, `levels.json`, `tiles.csv`, `coverage.csv`,
`summary.csv`, and `per_frame_dinov3_l16.csv`. Results include an overall `auto_cover`
row, plus each used GSD's subset of assigned queries, with hit@1/5/10, mean/median rank,
rank ratio, median position error, and competition score. Use the **`median_rank`
column of the `auto_cover` row** for the overall coarse retrieval median.
Per-frame rows also record selected GSD, thermal preview GSD, top tile, product,
and cosine. Truth outside the candidate bank is
reported explicitly and excluded from rank/hit denominators, as previously.

Both result CSVs are updated after **each completed level**, with `n_completed`,
`n_expected`, and `complete` in the summary. `scoring_status.json` records the
current run's completion state. Partial medians describe completed queries only.
The old runner wrote result CSVs only after all queries at all levels finished;
if that run stopped during scoring, the absence of `summary.csv` is expected.
Paths are relative to the directory where the command was launched; the updated
runner prints the absolute summary path after each level. Stop the old process
before running the replacement against the same output folder.

To score an existing run whose tile/query embeddings finished, copy the updated
runner and reuse the **same output directory**:

```bash
python zero_shot_mean_ranking/tools/dinov3/ref2_patch_retrieval.py --score-only --device cuda --output artifacts/ref2-dinov3-l16-patch-concat-top450
```

`--score-only` uses saved selection, levels, tile table, query metadata, candidate
radius and completed embeddings. It skips map extraction, tiling, image selection,
and encoder loading entirely. Original source images/maps are not needed for this
mode. Both `queries.npy`/`queries.json` and `tiles.npy`/`tiles.json` must exist under
`<output>/embeddings/dinov3_l16/`; a missing completion stamp requires the normal
command to finish encoding. Keep the cached metadata and arrays together and
unmodified. Cover-only scoring does not invalidate old completed embedding caches.

Optional arguments:

```bash
# Validate the 450-frame selection and map archives without rasterio/GPU work:
python zero_shot_mean_ranking/tools/dinov3/ref2_patch_retrieval.py --select-only
# Prepare previews and tiles without loading model weights:
python zero_shot_mean_ranking/tools/dinov3/ref2_patch_retrieval.py --prepare-only
# Local weights (directory must contain dinov3_l16/):
python zero_shot_mean_ranking/tools/dinov3/ref2_patch_retrieval.py --weights-root /path/to/encoders
# CPU verification of selection, token exclusion/order, chunked cosine and ranking:
python -m unittest discover -s zero_shot_mean_ranking/tests -p test_ref2_patch_retrieval.py -v
```

Copy this new runner alongside the existing snapshot's `tools/dinov3/` scripts
and `pipeline/` directory when running remotely. Point `--data-root` at the new
data folder if it is stored elsewhere. Use `--output` to choose a fresh run folder.

>>>>>>> Stashed changes
Snapshot of the files used for the IR-to-EO tile retrieval experiment (output: `artifacts/ir-eo-tile-retrieval-sqrt2`).
Originally copied from branch `pipe` at commit 32250b7; the runner now also supports grayscale inputs and overlap. The folder layout is kept because
`ir_eo_tile_retrieval.py` finds `pipeline/` through `Path(__file__).parents[2]`.

| File | Role |
|---|---|
| `tools/dinov3/ir_eo_tile_retrieval.py` | Main script: tiles, query previews, ranking, metrics (hit@K, mean/median rank, rank_ratio, error, score) |
| `tools/dinov3/ft_two_tower.py` | Loads the fine-tuned checkpoints (`--finetuned`); tiles go through the RGB tower, queries through the thermal tower |
| `tools/dinov3/ir_eo_similarity.py` | Provides `encode()` (zero-shot embeddings) |
| `tools/dinov3/prepare_reference.py` | Imported by `ir_eo_similarity.py` (`choose_bands`, `scene_stretch`) |
| `pipeline/offline_grid_setup/prepare_reference.py` | Tiler: north-up 256 px tiles at each GSD level (run as a subprocess) |
| `pipeline/offline_grid_setup/gsd_ladder.py` | sqrt(2) ladder and the `auto_cover` level rule |
| `pipeline/preprocessor/query_image_preprocessor.py` | Query preprocessing to `north_up_preview.png` |
| `tools/dinov3/requirements.txt` | Python dependencies |

Run from this folder (data paths are relative, so point `--images`/`--tif` at `data-reference/` or symlink it here):

```bash
python tools/dinov3/ir_eo_tile_retrieval.py --n 400 --ladder --models dinov3_l16 --output artifacts/ir-eo-tile-retrieval-sqrt2
```

Fine-tuned weights: add `--finetuned path/to/best.pt` (see `--ft-base`, `--ft-act`, `--ft-size`).

## New checkpoint: grayscale + 50% overlap

Run the following from the **repository root** on the remote PC, in your existing CUDA PyTorch environment:

```bash
python -m pip install -r zero_shot_mean_ranking/tools/dinov3/requirements.txt
python zero_shot_mean_ranking/tools/dinov3/ir_eo_tile_retrieval.py \
  --n 400 --ladder \
  --finetuned artifacts/20261109-235648/best.pt \
  --grayscale --overlap 128 \
  --device cuda --batch-size 8 \
  --output artifacts/ir-eo-tile-retrieval-sqrt2-gray-overlap50-20261109
```

Omitting `--models` runs all 12 original pretrained encoders (DINOv2 small/base/large with registers;
DINOv3 small/small-plus/base/large/large-satellite; ConvNeXt tiny/small/base/large), plus the supplied
fine-tuned checkpoint. The checkpoint is labelled `dinov3_l16_ft-20261109-235648-best` in the CSVs.
To run only pretrained and fine-tuned ViT-L/16, add `--models dinov3_l16`.
To run only the fine-tuned checkpoint, add `--models` with no model names.

Defaults use `data-reference/d1/images/metadata.csv`, images in that directory, and
`data-reference/small_sat_area/PNEO3_acq20260114_dela3b31007.tif`.
Override `--images`, `--metadata`, and `--tif` if the remote paths differ.
For locally downloaded pretrained encoders, add `--weights-root /path/to/encoders`
(subfolders named by model key, e.g. `dinov3_l16`). Add `--ft-base /path/to/base-dinov3-l16`
if the fine-tuning base is stored elsewhere. Otherwise weights load from Hugging Face using your existing access/cache.

`--grayscale` converts RGB to PIL luminance (`L`) and repeats that channel three times before each
encoder's usual resizing/normalisation, including the fine-tuned RGB branch. Thermal preprocessing
for the fine-tuned checkpoint retains its configured percentile stretch and thermal normalisation.
Per-channel normalisation can make the final normalised channels differ; the image channels are
identical before normalisation. Tile PNGs remain RGB; conversion happens when loading encoder inputs.

`--overlap 128` uses 256 px tiles with a 128 px stride along **both axes** at every GSD level.
This produces roughly four times as many tiles as the old grid. Ranking already accepts any tile
containing the truth, taking the best rank; `rank_ratio` accounts for multiple correct tiles.
Both switches are opt-in so old commands keep their original behaviour.

Use the fresh output directory above. Existing tile caches are checked for matching tile size/overlap;
embedding caches are checked against input paths/file stats, grayscale/overlap settings, model settings,
and fine-tuned checkpoint path/file stats. Old embeddings without a signature are recomputed.

Optional preparation-only run (same arguments, add `--prepare-only`) builds tiles and query previews
without loading encoders. Rerun the command without that flag to evaluate.
Results are in `<output>/summary.csv` (`median_rank`, `mean_rank`, `hit@K`, `rank_ratio`, etc.) and
`<output>/per_frame_<model>.csv`, for CLS/mean pooling, raw/centred embeddings, each GSD and auto/auto_cover.

Copy these changed files to the remote PC, preserving paths:

- `zero_shot_mean_ranking/tools/dinov3/ir_eo_tile_retrieval.py`
- `zero_shot_mean_ranking/tools/dinov3/requirements.txt`
- `zero_shot_mean_ranking/README.md`
- `zero_shot_mean_ranking/tests/test_retrieval_inputs.py` (new; verification only)

Also copy `artifacts/20261109-235648/best.pt` if it is not already on the remote PC.
The existing snapshot's other Python files, including `ft_two_tower.py` and `pipeline/`, are required.

```bash
python -m unittest discover -s zero_shot_mean_ranking/tests -v
```
