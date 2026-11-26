# Zero-shot tile retrieval: mean/median rank on a sqrt(2) GSD ladder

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
