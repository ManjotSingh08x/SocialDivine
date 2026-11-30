# synthetic_thermal

Paired training data for cross-modal geo-localisation: a **synthetic UAV LWIR frame** and the
**Cartosat-3 PAN EO crop** under it, with an exact per-pixel correspondence. Satellite: the 7 Pokhran
Cartosat-3 scenes in `refdata/satellite/cartosat3_pan`. Thermal appearance: fitted to the 500 real frames
in `refdata/drone/d1`.

## Bands and formats (same as the real data)

| | Real data | Generated |
|---|---|---|
| Thermal | 320x256, 1 band, uint16 PNG, raw counts (~19.6k-23.8k), distorted lens (fx 202.4, k1 -0.278) | same: same intrinsics and distortion, counts drawn from a real frame at a similar altitude |
| EO | Cartosat-3 PAN, 1 band, uint16 (11-bit DN), 0.28 m, UTM 42N GeoTIFF | same DN, GeoTIFF in EPSG:32642; GSD 0.28 m x 2^k, the coarsest level <= the thermal centre GSD |
| Metadata | `metadata.csv`, team-kit schema | same columns; `lat_sc` = truth unless `--prior-km` |

## How a pair is made

1. **Pose.** Altitude band chosen by `--band-weights` (score bands 0-300 / 300-1000 / 1000-2000 / >=2000 m,
   default 25 % each, up to `--max-alt` 2500 m), log-uniform inside the band. Pitch and roll are drawn from
   the real d1 attitudes (+-1 deg jitter), yaw is uniform, and the position is uniform over the scenes.
   Positions within 2 km of a d1 frame are excluded (`--exclude-dev-km`), so the real set stays a clean test set.
   Train/val/test split by 4 km grid cell.
2. **Geometry.** Every raw pixel goes through `cv2.undistortPointsIter`, then
   `R = Rz(yaw) Ry(pitch) Rx(roll) @ R_BODY_FROM_CAM` (the scored pipeline's convention, `submission/code/sd/query.py`),
   hits flat ground at AGL = alt, and goes through the azimuthal-equidistant local frame to UTM.
   UTM grid convergence (~1.1 deg here) is handled. Rendered 3x3 supersampled, then area-averaged.
3. **Thermal appearance** (`st/thermal.py`, parameters from `scripts/calibrate.py`):
   `z = a*F + shading_poly + k*tone(G_psf(PAN)) + smooth_field + noise + column_FPN`, then counts.
   - `F`: the camera's fixed pattern (vignetting, bottom-left obstruction, small hook at the bottom right). It is
     the mean of the 500 z-scored real frames (`figures/fixed_pattern.png`).
   - `tone`: a monotone (isotonic) PAN->thermal curve measured on a real "donor" frame at a similar altitude. It
     sets the polarity: real d1 is daytime, so trees are cool and tracks/sand warm in >=98 % of donors below 1 km.
   - `k`, noise and count range come from the same donor. Noise is a robust MAD estimate on the raw frame.
   - PSF by altitude (0.7 px at 100 m to 1.6 px at 3 km) was tuned with `scripts/tune_psf.sh` so that gradient,
     noise and high-frequency power match real frames per band.
4. **Outputs** (`--out`): `thermal/<id>.png`, `eo/<id>.tif`, `corr/<id>.npy` (float32 HxWx2 = EO (col,row) of
   each thermal pixel, NaN = sky / no ground), `metadata.csv`, and `pairs.csv`. `pairs.csv` holds the split,
   alt band, scoring GSD = max(alt,100)/fx, sigma = sqrt(8^2 + (3 GSD)^2), footprint centre, EO GSD,
   satellite date and the thermal-model parameters.

## Validation (Pokhran, 2026-11-27)

- **Twins:** synthetic frames rendered at the pose of every real frame (`--twin`, donor = another frame).
  Median count std, gradient, pixel noise and high-frequency power match real within ~10 % in every band
  (`figures/stats.csv`, `figures/twin_*.png`).
- **Alignment:** `scripts/check_pairs.py` warps the EO crop into the thermal frame through `corr` and phase-correlates
  the result with the thermal frame. Residual is 0 px on 399/400 pairs and 1 px on one. The centre re-projected
  through the GeoTIFF transform is within 7 mm of `pairs.csv`.
- **Known gaps:** flat-ground assumption (no DEM); no clouds or haze (one real 2 km frame has cloud); one season
  and time of day (daytime d1); trees can look smaller than in real low-altitude frames (no warm/cool halo model).
  `--p-night` inverts polarity as a crude night augmentation.

## Run (on kratos)

```bash
cd ~/SocialDivine-synth/synthetic_thermal
PY=~/SocialDivine/.venv/bin/python; export ST_OVERVIEWS=$PWD/work/overviews
$PY scripts/build_overviews.py ~/SocialDivine/refdata/satellite/cartosat3_pan work/overviews   # once, ~10 min
$PY scripts/diag_real.py --out work/diag            # satellite rendered at each real pose (~5 min)
$PY scripts/calibrate.py --diag work/diag --out work/calib
$PY scripts/generate.py --twin --calib work/calib --out work/twin            # real-pose twins
$PY scripts/generate.py --n 10000 --calib work/calib --out work/syn --workers 12   # ~0.1 s / pair
$PY scripts/check_pairs.py work/syn
$PY scripts/report.py --twin work/twin --syn work/syn --out work/report      # figures + index.html
```

Disk: ~1.9 MB per pair (EO 1.2 MB, corr 0.6 MB, thermal 0.1 MB), so 10k pairs is ~19 GB.
