# coarse-retrieval-explore

A benchmark of coarse-retrieval pipelines for the UAV thermal frames (`refdata/drone/d1`) against the Cartosat-3 PAN map (`refdata/satellite/cartosat3_pan`). Every pipeline runs through one `CoarseRetriever` interface. The interfaces and file formats are fixed in [CONTRACTS.md](CONTRACTS.md).

This folder is self-contained. It never imports `submission/`; the helpers it needs are copied into `cre/vendor/`, with their source named in each file.

## Pipelines (`configs/*.json`)

| id | global stage | rerank |
|---|---|---|
| `p0_cls`, `p0_cls_pad`, `p0_cls_native` | centred DINOv3 CLS (today's serve), by preview aspect mode | – |
| `p1_cls_chamfer`, `p1_cls_mnn`, `p1_cls_grid_native` | centred CLS, top-N shortlist | PCA patch tokens: Chamfer / mutual NN / shift-correlation |
| `p2_vlad_L20`, `p2_gem_L24` | VLAD (AnyLoc-style) / GeM over patch tokens | – |

A new pipeline is a new JSON file in `configs/`; the schema is in CONTRACTS.md §7. A new scorer or reranker is a class registered in `cre/scorers/__init__.py` or `cre/rerankers/__init__.py`.

## Protocol

- **Tuning and test sets.** The 500 frames are split into 100 tuning frames and 400 test frames, stratified by altitude band (`scripts/make_devset.py`, seeded). Every setting is tuned on the 100 and reported on the 400.
- **Offset priors.** The metadata has `lat_sc` equal to the truth, so the priors are moved by a seeded random offset of up to 5 km.
- **Map crop.** Tiles are kept only inside the union of the frames' real search discs (all 4 scenes, newest date first). Every frame sees the same distractors it would see on the full map.
- **Scoring.** Scoring follows the serve rule: NMS at half a tile, and a hit is a kept candidate within tile/2 of the true footprint centre.

## Run order

Run everything from this folder with the repo `.venv`.

```bash
PY=../.venv/bin/python
$PY scripts/make_devset.py                 # devset: split + priors           (CPU, ~1 min)
$PY scripts/build_tiles.py --workers 8     # pyramids + cropped tiles         (CPU, ~6 min + ~8 min pyramids once)
scripts/run_gpu_chain.sh                   # fit -> feats -> queries -> sdpre -> p0   (GPU, ~1.2 h on an RTX 3050)
$PY scripts/evaluate.py configs/p1_cls_chamfer.json --split tune
$PY scripts/compare.py results/tune/p0_cls results/tune/p1_cls_chamfer
$PY scripts/render_report.py --split tune  # PNGs -> results/figures/tune/
```

For interactive analysis, use `notebooks/explore_results.ipynb`: recall curves, loss causes, example frames and the reranker internals.

To check P0 against the unmodified serve code, `scripts/write_sd_preprocess.py` prints the `diagnose_stages.py` command.

**Jetson.** On the Jetson, run timing only: `scripts/jetson_timing.py`. It refuses to run unless the board is in 15 W mode with the clocks unlocked.

## Layout

- `cre/`: the library. Types, index/stores, PCA, extractor, query modes, scorers, rerankers, retriever, registry, viz.
- `scripts/`: the command-line tools.
- `tests/`: pytest, synthetic data only. Run `$PY -m pytest tests -q`.
- `processed_data/`: tiles, stores, models, query cache, devset. It is git-ignored and holds derived competition data.
- `results/<split>/<pipeline>/`: `frames.csv`, `candidates.csv`, `summary.json`, `debug/` (all of results/ is git-ignored).
