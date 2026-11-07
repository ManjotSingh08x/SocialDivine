# Zero-shot tile retrieval: mean/median rank on a sqrt(2) GSD ladder

Snapshot of the files used for the IR-to-EO tile retrieval experiment (output: `artifacts/ir-eo-tile-retrieval-sqrt2`).
Copied unchanged from branch `pipe` at commit 32250b7. The folder layout is kept because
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
