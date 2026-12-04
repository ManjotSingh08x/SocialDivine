# SocialDivine submission (team kit layout)

The `pipeline/` stages wired into the kit contract (`team_kit/interface/SPEC.md`):

```
code/preprocess   map -> uint8 pyramid + 256 px tiles at 11 GSD levels -> DINOv3 CLS tokens
                  + mean token per level (sat_means.npz)                                    (once per map)
code/run serve    per image: north-up query -> centred DINOv3 retrieval inside 5 km of lat_sc/lon_sc
                  -> XoFTR (fp16) on the top-16 satellite crops -> MAGSAC homography -> UAV lat/lon
```

Frozen 8 Nov 2026 as team 4389 (`frozen/freeze.json` value `878646019d25f383...0a0b61`, image `team4389:mid2`,
same image digest as the 7 Nov freeze). Changes from the mid-term: centred descriptors, fp16 XoFTR, `TOP_K` 16,
and `MIN_INLIERS` 40 -> 30 (440 held-out frames on the Orin: 1200 -> 1354 points, 0 wrong; first wrong answer at
T = 24). The fine-tuned DINOv3 (`scripts/ft_e2e/`) tied with the pretrained one end to end (1203 vs 1200 points),
so the pretrained one ships; `sd/models.py` switches to the fine-tuned preprocessing only when
`models/dinov3/finetune.json` exists. Centring (`code/sd/centring.py`): query token minus the thermal mean of the 60 tuning frames
(`code/sd/thermal_mean.json`, frozen), tile token minus its level's mean, then L2-normalised. Evidence for every
setting: `results/README.md` (git-ignored). Ablation scripts that set only the value they test run on these
frozen defaults: `scripts/jetson_ablations/sweep.sh` and `scripts/gpu_ablations/run_variant.sh` put the mid-term values underneath
(in `sweep.sh` through `BASE_SETS`; `BASE_SETS=` runs on the frozen defaults).

| File | From |
|---|---|
| `code/sd/query.py` | `pipeline/preprocessor/query_image_preprocessor.py` (same math, in memory) |
| `code/sd/models.py` | `pipeline/coarse_retrievel/inference.py`, `pipeline/fine_matching/inference.py`, `eo_ir_pipeline/xoftr_match.py` |
| `code/sd/mapsrc.py`, `code/sd/build.py` | `pipeline/offline_grid_setup/prepare_reference.py` (tiles rendered on a local north-up metric grid, so any map CRS works) |
| `code/sd/localise.py` | retrieval + `eo_ir_pipeline/xoftr_match.py` homography -> lat/lon, without the ground-truth crop centre |
| `code/sd/centring.py`, `code/sd/thermal_mean.json` | centred retrieval descriptors |
| `code/sd/settings.py` | every threshold and budget |

`code/XoFTR/` (inference sources only) and `models/` are not in git. Fill them with
`./setup_assets.sh [/home/box/SocialDivine]`.

## Answering rule

`match` only when the best candidate has >= `MIN_INLIERS` inliers, an inlier ratio >= `MIN_INLIER_RATIO`,
a homography scale near 1 and a rotation <= 30 deg (both images are north-up at the same GSD), the UAV
inside the crop, and the answer within 5.5 km of the search centre. Otherwise `no_match` with a best
guess (not scored). A wrong answer costs -20, so tune these on a dev set with `tools/perturb_sc.py`.

## Run and freeze (kit `interface/SPEC.md` v3, end-term)

Two images, each only the environment (`Dockerfile` = kit `starter/Dockerfile`); the harness mounts `code/` and
`models/`. Load the published base on each machine first (`docker load -i uav-geoloc-base_*.tar.gz`).

```bash
./fetch_models.sh                                 # models/, once (add the released region's DEM tiles to models/dem/)
./build_image.sh jetson                            # on the Orin: team4389:dev, FROM uav-geoloc-base:jp6-arm64
./build_image.sh x86                               # on an x86_64 + NVIDIA host: team4389:x86, FROM uav-geoloc-base:x86-twin
python3 <kit>/harness/evaluate.py --image team4389:x86 --code code --models models \
    --preprocess pre --run-preprocess --map <map dir> --dataset <dataset>   # then the Orin with the same pre/
./freeze.sh <kit> <team_dir> team4389:dev team4389:x86                      # -> <team_dir>/frozen/
```

Both images must be on the machine that runs `freeze.sh`. First submission: `frozen/` + `report/` on 6 December.
Final: `frozen/`, `README.md`, `report/`, `presentation/` on 12 December 18:00.

`code/preprocess` (no arguments) runs once on the GPU server, offline, and writes `/data/preprocess` plus
`preprocess.log`. Development region (7 Cartosat-3 scenes, 72.9 GiB raw, 711,775 tiles): about 1 h 15 min on an
H100 under shared load (pyramid 21 min, tiles and CAEVL descriptors 54 min), about 4.5 GiB of output (pyramid
3.1 GiB, descriptors 1.4 GiB), 10 GiB peak RAM. The map is read from `/data/map` and not copied.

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
