# Configuration Presets

The default production cascade (CAEVL coarse + DSMAC + CFOG/RIFT rerank + DISK/LightGlue 3D DEM cascade + low-altitude branch) is active out of the box from `src/thermal_geoloc/settings.py`.

Pass any preset JSON file via `--overrides` (or the `GEOLOC_OVERRIDES` environment variable) to override settings defined in `src/thermal_geoloc/settings.py`. Nested dictionary settings support dotted keys (for example, `CASCADE_CONFIG.s1_k` or `KERNELS.render`).

| Preset | Purpose | Required Weights |
| :--- | :--- | :--- |
| `mixvpr_coarse.json` | MixVPR ResNet-50 edge encoder for coarse retrieval (requires map store preprocessed with the same preset) | `mixvpr`, `disklg`, Copernicus DEM |
| `xoftr_fallback.json` | Two-pass schedule running DISK+LightGlue first with an XoFTR fp16 fallback on the top-4 candidates | `caevl`, `disklg`, `xoftr` |

**Table explanation:** Lists each preset JSON file in `configs/`, the pipeline configuration it activates, and the model directories required under `GEOLOC_MODELS`.

## Example

```bash
# Preprocess using MixVPR coarse retrieval
thermal-geoloc-preprocess \
  --map-dir /path/to/satellite_geotiffs \
  --out-dir /path/to/ref_store \
  --overrides configs/mixvpr_coarse.json

# Run batch inference with XoFTR fallback
thermal-geoloc-infer \
  --ref-dir /path/to/ref_store \
  --input-dir /path/to/thermal_frames \
  --output /path/to/predictions.csv \
  --overrides configs/xoftr_fallback.json
```
