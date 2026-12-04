# Pipeline presets

Each file overrides a few `sd/settings.py` values on top of the current code; anything not listed keeps its default.
The default (no file) is the best configuration measured so far. Use one with

    SD_OVERRIDES=$PWD/configs/<name>.json code/run serve          # or copy it to code/overrides.json before building

| preset | what it is | Orin, 400 real test frames (15 W) |
|---|---|---|
| *(none, default)* | CAEVL + centring -> DSMAC il_16 -> CFOG/RIFT rerank (equal weights) -> SP+LG -> XoFTR, TOP_K 16, DSMAC at >= 3.2 m/px, matcher crops up to 1280 px (960 px below 500 m), float16 tiles, 29 / 29.5 s | **1974 points, 0.493, 0 wrong**, 18.0 s/frame mean, max 29.5 s, memory peak 12.3 GB (`low500_real400`) |
| `match1280_all.json` | default with 1280 px crops at every altitude | 1943, 0 wrong (`ls1280_real400`) |
| `match960.json` | matcher crops up to 960 px at every altitude | 1897, 0 wrong, 15.8 s/frame mean, memory peak 9.9 GB (`g32_real400`) |
| `dsmac_gsd16.json` | DSMAC at >= 1.6 m/px and 960 px crops | 1872, 0 wrong, 17.1 s/frame mean, memory peak 15.5 GB (`fast16_real400`) |
| `topk32.json` | TOP_K 32 with DSMAC at 1.6 m/px and 960 px crops (the `fast32_real400` configuration) | 1872, 0 wrong, 20.0 s/frame mean (`fast32_real400`) |
| `xeon_optimize.json` | the old head-branch pipeline: no DSMAC, TOP_K 16, float32 tiles, 960 px crops, 24 s | 1877 on kratos (not measured on the Orin) |
| `xeon_optimize_dsmac.json` | the old pipeline + the DSMAC coarse search (1.6 m/px), 29 s | not yet measured on the Orin |
| `dsmac_rowI.json` | default with the team's fusion_sweep row-I weights (pipe/CFOG/RIFT 0.1/0.8/0.1) | 1804 with the slower rerank, 27 s (`new_real400`) |

Code-only speed-ups (windowed map render, RIFT descriptors from integral images, tiles rendered per rerank batch)
give the same output as before and have no switch. The serve supervisor (`code/run serve`) is not a setting.
