# SocialDivine submission (team kit layout)

The `pipeline/` stages wired into the kit contract (`team_kit/interface/SPEC.md`):

```
code/preprocess   map -> uint8 pyramid + 256 px tiles at 11 GSD levels -> DINOv3 CLS tokens   (once per map)
code/run serve    per image: north-up query -> DINOv3 retrieval inside 5 km of lat_sc/lon_sc
                  -> XoFTR on the top-K satellite crops -> MAGSAC homography -> UAV lat/lon
```

| File | From |
|---|---|
| `code/sd/query.py` | `pipeline/preprocessor/query_image_preprocessor.py` (same math, in memory) |
| `code/sd/models.py` | `pipeline/coarse_retrievel/inference.py`, `pipeline/fine_matching/inference.py`, `eo_ir_pipeline/xoftr_match.py` |
| `code/sd/mapsrc.py`, `code/sd/build.py` | `pipeline/offline_grid_setup/prepare_reference.py` (tiles rendered on a local north-up metric grid, so any map CRS works) |
| `code/sd/localise.py` | retrieval + `eo_ir_pipeline/xoftr_match.py` homography -> lat/lon, without the ground-truth crop centre |
| `code/sd/settings.py` | every threshold and budget |

`code/XoFTR/` (inference sources only) and `models/` are not in git. Fill them with
`./setup_assets.sh [/home/box/SocialDivine]`.

## Answering rule

`match` only when the best candidate has >= `MIN_INLIERS` inliers, an inlier ratio >= `MIN_INLIER_RATIO`,
a homography scale near 1 and a rotation <= 30 deg (both images are north-up at the same GSD), the UAV
inside the crop, and the answer within 5.5 km of the search centre. Otherwise `no_match` with a best
guess (not scored). A wrong answer costs -20, so tune these on a dev set with `tools/perturb_sc.py`.

## Run (Jetson, from the kit root)

```bash
./setup_assets.sh                                   # in this folder, once
docker build -t socialdivine:dev <this folder>      # needs uav-geoloc-base:jp6-arm64 loaded
python3 harness/evaluate.py --image socialdivine:dev --code <this>/code --models <this>/models \
    --preprocess <this>/preprocess --run-preprocess --map <map dir> --dataset <dataset>
```

Dev set with an evaluation-like search centre (the dev `lat_sc` equals the truth):

```bash
python3 tools/perturb_sc.py ~/dataset ~/sd_test/dev_sc --map <map.tif> --limit 100
```

Without Docker (logic checks in an environment with the dependencies), point the code at local folders:
`SD_MAP`, `SD_MODELS`, `SD_PREPROCESS`, `SD_IMAGES`.

## Known limits

- AGL = `alt` (flat ground at take-off height); no DEM is used.
- One tile level is searched (the closest to the query preview GSD).
- Preprocess tokens grow with map area: about 4 x (area / (51 m)^2) tiles at the finest level. A 21 km
  Cartosat scene is about 170k tiles at 0.4 m/px. Run it on a big GPU, or drop the levels the flight
  altitudes do not need (`TILE_GSD_LEVELS`).
- Jetson: load GPU models before reading a large map. Page cache can starve NvMap allocations.
