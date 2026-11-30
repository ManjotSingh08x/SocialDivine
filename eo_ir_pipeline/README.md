# LWIR + satellite → synthetic IR pipeline

Builds, for every LWIR drone frame, the matching satellite RGB crop on the same north-up ground grid
and turns that crop into a synthetic IR image with MINIMA's fine-tuned StyleBooth RGB→IR model
([MINIMA, CVPR 2025](https://github.com/LSXI7/MINIMA), data engine). Stage 1 is the preprocessing
from [`../preprocessing.ipynb`](../preprocessing.ipynb), batched on the GPU.

```
LWIR frames + metadata.csv                         satellite GeoTIFF (UTM)      Copernicus 30 m DSM
   │ stage1_prepare.py                                     │                           │
   │  undistort → valid mask → 2–98 % stretch → NED rays (GPU batches, preprocess.py)  │
   │  AGL = (alt + alt_takeoff_pt_dem) − mean terrain along the rays ◄─────────────────┘
   │  north-up thermal grid (GSD = AGL / fx)                │
   │  satellite bands 1–3 on that exact grid ◄──────────────┘  (satellite.py)
   ▼
sat_crop.png  (satellite RGB, pixel-aligned with north_up.npy)
   │ stage2_style_transfer.py  (StyleBooth base + MINIMA LoRA step-210000, CUDA fp16)
   ▼
sat_ir.png / sat_ir_gray.npy  (synthetic IR, still pixel-aligned with north_up.npy)
```

## Setup

```bash
cd eo_ir_pipeline
pip install -r requirements.txt          # stage 1 only
python setup_minima_ir.py --install-deps  # stage 2: on the GPU machine
```

`setup_minima_ir.py` clones MINIMA at a pinned commit, installs its engine requirements plus
`requirements.txt`, and downloads about 6.4 GB of weights into `minima_assets/` (git-ignored):

| Component | Source | Size |
|---|---|---|
| Base StyleBooth `stylebooth-tb-5000-0.bin` | `scepter-studio/stylebooth` | 4.3 GB |
| MINIMA RGB→IR LoRA `step-210000/0_SwiftLoRA` | `lsxi77777/MINIMA` | 383 MB |
| CLIP ViT-L/14 text encoder | `openai/clip-vit-large-patch14` | 1.7 GB |

xformers is left out because MINIMA pins a version that forces torch 2.0.1. Install a build that
matches your torch/CUDA if you want lower VRAM use.

## Stage 1: LWIR preprocessing and satellite RGB crops

```bash
python stage1_prepare.py \
    --images    /path/to/dahiser/images \
    --metadata  /path/to/dahiser/images/metadata.csv \
    --satellite /path/to/dahiser/small_sat_area/PNEO3_acq20260114_dela3b31007.tif \
    --output    lwir_sat_out
```

Stage 1 processes every CSV row, as the notebook does. It runs on a GPU if one is available and
otherwise on the CPU: the 500 dahiser frames took 46 s on a laptop CPU. The DEM is read over the
internet from the Copernicus tile that contains each position.

| Option | Default | Effect |
|---|---|---|
| `--position-columns` | `lat_gtruth lon_gtruth` | CSV columns giving the drone position for the DEM and the satellite crop |
| `--dem` | `copernicus` | or a local EPSG:4326 DEM GeoTIFF (offline) |
| `--sat-bands` | `1 2 3` | satellite bands read as R G B (the PNEO file tags 1–3 as red/green/blue) |
| `--batch-size` | 32 | frames per GPU preprocessing batch |
| `--limit N` | all | only the first N CSV rows (the notebook's `N`) |
| `--skip-existing` | off | resume an interrupted run |

Outputs, one folder per frame:

| File | Content |
|---|---|
| `model_input.npy`, `preview.png` | (1, H, W) float32 [0,1] normalized undistorted LWIR |
| `undistorted.npy`, `valid_mask.png` | raw counts (NaN where invalid) and validity |
| `rays_ned.npy`, `source_pixel_map.npy` | (H, W, 3) viewing rays in local NED; (H, W, 2) original distorted pixel per output pixel |
| `north_up.npy`, `north_up_preview.png`, `north_up_valid.png` | (1, Ho, Wo) north-up thermal and its validity |
| `north_up_info.json` | AGL, DEM terrain statistics, GSD, extent, UAV pixel |
| `sat_crop.png`, `sat_crop_gray.npy` | satellite RGB on the north-up grid (per-channel 2–98 % stretch) and its gray mean |
| `overlay.png` | red = thermal, cyan = satellite: a quick alignment check |
| `metadata.json` | calibration, pose, position used, geometry, satellite info; written last |

## Stage 2: style transfer

```bash
python stage2_style_transfer.py --stage1 lwir_sat_out --seed 42
```

Stage 2 runs every `sat_crop.png` through the RGB→IR model and writes `sat_ir.png` (plus
`sat_ir_<k>.png` with `--num-samples`), `sat_ir_gray.npy` (num_samples, Ho, Wo) and `stage2.json`
into the same folder. The IR has the crop's size, so it stays aligned with `north_up.npy`. Other
options: `--steps`, `--text-scale`, `--image-scale` (higher keeps more satellite structure),
`--always-1024`, `--skip-existing` and `--clear-tuner-cache`.

Requirements: NVIDIA GPU with about 12 GB VRAM. The crops are under 900 px, so MINIMA's engine
upsamples each to 1024² for diffusion and resizes the result back. Diffusion runs one crop at a time,
because MINIMA's StyleBooth inference takes a single edit image per call.

If the IR looks like a plain restyle rather than thermal, the LoRA was not applied. Stage 2 refuses
to start when `swift` cannot be imported, which is the cause of
[LSXI7/MINIMA#25](https://github.com/LSXI7/MINIMA/issues/25).

## Fine matching with XoFTR

[XoFTR](https://github.com/OnderT/XoFTR) (cross-modal visible–thermal matcher, CVPRW 2024) matches
the north-up thermal frame against its satellite patch, as in the notebook's XoFTR cells.

```bash
python setup_xoftr.py --install-deps        # once: pinned repo + weights_xoftr_640.ckpt -> xoftr_assets/
python xoftr_match.py --frame lwir_sat_out/<frame> --plot
python xoftr_match.py --stage1 lwir_sat_out --sat-source ir --gt-csv /path/to/metadata.csv
```

Each frame gets `xoftr_<rgb|ir>/result.json` (status, inliers, homography, UAV pixel in both images,
easting/northing and latitude/longitude) and `matches.npz`; `--plot` adds `matches.png` and
`overlay.png`. `--stage1` also writes `xoftr_<rgb|ir>_results.csv`. Matching reads only local files.

- The satellite patch is stage 1's crop around `--position-columns`. With the default
  `lat_gtruth lon_gtruth`, it is centred on the truth, so the result checks fine registration,
  not localisation; `result.json` then carries a `warning`.
- `status: ok` means at least `--min-inliers` MAGSAC inliers. This is not a calibrated accept/reject rule.
- `error_m` (evaluation only) comes from `lat_gtruth`/`lon_gtruth`, never from the prediction path.

## Fidelity to the notebook

- Each step copies the notebook: the undistortion with K kept, the validity rule, the 2–98 % stretch,
  the nominal nadir mount, the 8-iteration DEM ray intersection with `2·alt + 500 m` windows, AGL from
  the mean terrain, GSD = AGL / fx capped at 1500 px, satellite bands 1–3 with average resampling and
  the per-channel stretch.
- Two changes: the DEM tile is chosen from each frame's position (the notebook hard-codes N19 E073),
  and the drone position comes from `--position-columns`.
- `tests/` checks the torch undistortion against OpenCV and the batched preprocessing and north-up
  grid against the notebook's cv2/numpy code. It also runs both stages on a synthetic satellite map
  and DEM, with a stand-in for the diffusion model. On the real dahiser data, frame
  `2029f1fd97eb4cf491ea016599c62834` reproduces the notebook's printed values: AGL 120.5 m,
  terrain 7.4–13.3 m (mean 10.0 m) and per-pixel AGL 117.2–123.1 m.

```bash
pip install pytest
python -m pytest tests -q
```
