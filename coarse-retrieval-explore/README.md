# coarse-retrieval-explore

A benchmark of coarse-retrieval pipelines for the UAV thermal frames (`data/d1/images`) against the Cartosat-3 PAN map (`data/satellite/cartosat3_pan`). Every pipeline runs through one `CoarseRetriever` interface. The interfaces and file formats are fixed in [CONTRACTS.md](CONTRACTS.md).

This folder is self-contained. It never imports `submission/`; the helpers it needs are copied into `cre/vendor/`, with their source named in each file.

## Pipelines (`configs/*.json`)

| id | global stage | rerank |
|---|---|---|
| `p0_cls`, `p0_cls_pad`, `p0_cls_native` | centred DINOv3 CLS (today's serve), by preview aspect mode | – |
| `p1_cls_chamfer`, `p1_cls_mnn`, `p1_cls_grid_native` | centred CLS, top-N shortlist | PCA patch tokens: Chamfer / mutual NN / shift-correlation |
| `p2_vlad_L20`, `p2_gem_L24` | VLAD (AnyLoc-style) / GeM over patch tokens | – |
| `ext/x2_mixvpr` | MixVPR (ResNet-50), cosine on global descriptors | – |

A new pipeline is a new JSON file in `configs/`; the schema is in CONTRACTS.md §7. A new scorer or reranker is a class registered in `cre/scorers/__init__.py` or `cre/rerankers/__init__.py`.

## Protocol

- **Tuning and test sets.** The 500 frames are split into 100 tuning frames and 400 test frames, stratified by altitude band (`scripts/make_devset.py`, seeded). Every setting is tuned on the 100 and reported on the 400.
- **Offset priors.** The metadata has `lat_sc` equal to the truth, so the priors are moved by a seeded random offset of up to 5 km.
- **Map crop.** Tiles are kept only inside the union of the frames' real search discs. The reported Pokhran benchmark uses seven scenes, newest date first.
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

### MixVPR and DINOv3 on the same split

From the repository root on the GPU box, run:

```bash
CRE_CAEVL=1 bash coarse-retrieval-explore/scripts/kratos/run_coarse_eval.sh
```

The runner reads the seven map archives from `data/` and the checkpoint bundles from `weights/{mixvpr-weights,dinov3-weights}/`, with `coarse-retrieval-explore/` as the fallback for the bundles. Split MixVPR checkpoints are rejoined in the processed cache and verified against `MANIFEST.json`. The DINOv3 bundle supplies the LoRA adapter. The frozen Hugging Face ViT-L/16 LVD-1689M backbone is read from `submission/models/dinov3/` by default. Export `CRE_DINO_DIR` if the backbone is elsewhere.

The CAEVL sweep uses both MixVPR VICRegL variants, both MixVPR stage-1 encoders, and the DINOv3 VICRegL adapter. It applies Canny 70/200 with no blur, centers query descriptors on the 100 tune frames, and centers tiles per GSD level. Queries are prepared directly from the dev-set images. The legacy DINOv3 token sweep runs when `CRE_CAEVL` is unset.

The comparison evaluates each encoder's ranked tiles, standalone DSMAC orientation peaks, and encoder/DSMAC interleaves with spatial NMS. CFOG and RIFT rerank the top 128 candidates of each list by default. The sweep evaluates individual signals and all subsets using reciprocal rank fusion, equal z-score fusion, and z-score weights selected on tune recall. Positions used for scoring recall are candidate centers. DSMAC peaks receive the cosine score of the nearest eligible tile at the same level. Reports are under `results/{tune,test}/caevl_combinations/` in `recall.csv` and `summary.json`.

If the shared tiles already exist, pass `caevl` to the runner to reuse them. SciPy is required for the handcrafted rerankers. Set `CAEVL_WORKERS` to control CPU parallelism or `CAEVL_POOL_SIZE` to change how many candidates are reranked. The evaluator saves compressed scores after each frame so a restarted run can resume. Set `CRE_CAEVL_CACHE` and `CRE_REPORTS` to write new scores and reports to another filesystem. The evaluator can still read saved scores from the original location.

For interactive analysis, use `notebooks/explore_results.ipynb`: recall curves, loss causes, example frames and the reranker internals.

To check P0 against the unmodified serve code, `scripts/write_sd_preprocess.py` prints the `diagnose_stages.py` command.

**Jetson.** On the Jetson, run timing only: `scripts/jetson_timing.py`. It refuses to run unless the board is in 15 W mode with the clocks unlocked.

## Layout

- `cre/`: the library. Types, index/stores, PCA, extractor, query modes, scorers, rerankers, retriever, registry, viz.
- `scripts/`: the command-line tools.
- `tests/`: pytest, synthetic data only. Run `$PY -m pytest tests -q`.
- `processed_data/`: tiles, stores, models, query cache, devset. It is git-ignored and holds derived competition data.
- `results/<split>/<pipeline>/`: `frames.csv`, `candidates.csv`, `summary.json`, `debug/` (all of results/ is git-ignored).
