### Mid eval pipeline

### Drone/satellite similarity calibration with fine-tuned MixVPR

`coarse_retrievel/calibrate_similarity.py` reproduces the similarity study in `threshold-calibration-of-drone-satellite-embedding.ipynb`. It prepares north-up thermal previews and aligned masks, encodes those previews and the satellite tiles with the same CAEVL checkpoint, and compares the ground-truth tile to negatives at the selected GSD. The default encoder is the all-scenes VICRegL MixVPR checkpoint. Use `--weights` to select a different supplied MixVPR checkpoint, including split bundles.

From the repo root, provide either a flat tile directory with `tiles.csv` or the notebook's `gsd_*/` directories and tables. The table needs `file`, `gsd`, `crs`, tile bounds, and projected tile-center coordinates. Example using the Pokhran tiles available in the local artifacts:

```bash
python pipeline/coarse_retrievel/calibrate_similarity.py \
  --images data/d1/images \
  --tiles artifacts/ref2-dinov3-l16-patch-concat-top450/tiles \
  --tiles-csv artifacts/ref2-dinov3-l16-patch-concat-top450/tiles.csv \
  --out artifacts/mixvpr_calibration
```

For a new GeoTIFF in a projected metre CRS, run `python pipeline/offline_grid_setup/prepare_reference.py <map.tif> <tiles-dir> --gsd <levels> --write-valid-masks` first. For multiple scenes, write each scene to a separate folder under `<tiles-dir>` and pass their parent to `--tiles`. The calibrator also accepts separate metadata through `--metadata` and `--gt-metadata`, and a DEM through `--dem`. Use `--write-previews` to save the 256-pixel input PNGs and masks for inspection. Prepared tiles without masks or alpha use their documented full-valid status or the legacy black-pixel convention.

The results are in `similarity_results/` under `--out`, including per-frame ranks and scores, sampled negative scores, a JSON summary with overall and per-GSD Recall@K, and a distribution plot. Satellite descriptors are stored in resumable per-GSD float16 caches, and the same weights and input fingerprints are checked on retry. The study uses cosine similarity and produces score distributions for choosing a threshold.
