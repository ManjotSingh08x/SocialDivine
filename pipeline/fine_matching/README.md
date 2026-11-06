# XoFTR fine matching

Local setup of [OnderT/XoFTR](https://github.com/OnderT/XoFTR), using only
`/home/box/uav_env`. The upstream checkout is in `XoFTR/`; the reusable inference
entry point is `inference.py`. Both official pretrained checkpoints are in `weights/`.
The checkout includes source, configurations, documentation, scripts, the demo
notebook, and its two sample images. A sparse checkout omits the remaining large
assets and dataset-index files after the full clone failed during transfer.
See [the repository review](REPOSITORY_REVIEW.md) for architecture and compatibility
details, and [verification results](VERIFICATION.md) for the checks performed.

## Run a pair

```bash
source /home/box/uav_env/bin/activate
cd /home/box/SocialDivine/pipeline/fine_matching
python inference.py /path/to/query.jpg /path/to/reference.jpg \
  --geometry homography \
  --output results/pair.npz \
  --visualization results/pair.jpg
```

Alternatively, `./run_xoftr.sh` accepts the same arguments and always uses
`uav_env`, without requiring activation.

Use `--geometry fundamental` for general two-view epipolar filtering. Use
`--geometry none` (the default) to save the model's matches without a geometric
fit. Homography assumes that a single projective transformation adequately
describes the scene; this may not hold for large viewpoint changes or terrain
relief. A fitted matrix alone does not establish a valid UAV geolocation.

`--resolution 640` is the default and loads the corresponding checkpoint.
`--resolution 840` loads the larger-resolution checkpoint. `--device auto` selects
CUDA when available, otherwise CPU; explicit `--device cpu` and `--device cuda:0`
are supported. No model downloads occur during inference.

Preprocessing follows upstream: convert to grayscale, resize the longer edge,
round dimensions down to a multiple of eight, and normalize pixels to [0, 1].
The model additionally standardizes each image internally. Matches are rescaled
to the original input image coordinates, with `(x, y)` ordering. Path inputs use
OpenCV decoding; coordinates refer to that decoded image rather than any
separately EXIF-oriented display. Array inputs must be uint8 grayscale or BGR.

## Python integration

Run from this directory, or add it to your application's import path:

```python
from inference import XoFTRMatcher, estimate_geometry

matcher = XoFTRMatcher(device="auto")  # Load once for repeated candidate pairs.
result = matcher("query.jpg", "candidate.jpg")
points_query = result["mkpts0"]       # float array, (N, 2)
points_reference = result["mkpts1"]   # float array, (N, 2)
confidence = result["mconf"]         # float array, (N,)
geometry = estimate_geometry(result, "homography", threshold=3.0)
```

The CLI saves `mkpts0`, `mkpts1`, `mconf`, and `matches` (N, 4) in a compressed
NumPy `.npz`. When geometry is requested, it also saves the named 3×3 matrix,
an `inliers` boolean mask aligned with all raw matches, and `geometry_valid`.
Failed/insufficient fits produce an empty matrix and an all-false mask.
The homography maps image0 into image1. RANSAC thresholds use original pixels.
The optional visualization draws up to 1,000 highest-confidence matches (only
inliers when geometry is enabled). Stdout contains a JSON result summary.

## Environment and dependencies

The upstream `environment.yaml` creates a separate Python 3.8 environment. This
setup instead retains the existing Python 3.10 environment and NVIDIA's
CUDA-enabled PyTorch 2.8.0 / torchvision 0.23.0 builds for Jetson Orin.
Use this folder's requirements, rather than the old pins in the upstream file:

```bash
/home/box/uav_env/bin/python -m pip install 'pip==24.0'
/home/box/uav_env/bin/python -m pip install \
  -r requirements.txt -c uav_env.constraints.txt
/home/box/uav_env/bin/python -m pip check
```

Pip 24.0 accepts Lightning 1.7.7's legacy dependency metadata. The constraints
preserve packages that were already installed. `uav_env.before.txt` records the
initial environment, including the original Jetson wheel URLs.
OpenCV headless supplies `cv2`; installing a second OpenCV distribution into the
same environment is unnecessary. Albumentations, HDF5, Lightning, metrics, Ray,
notebook, development, and logging dependencies are included as well.

## Checkpoint source

The files came from the author's
[official weights folder](https://drive.google.com/drive/folders/1RAI243OHuyZ4Weo1NiTy280bCE_82s4q).
SHA-256 checksums:

```text
6e7f24e553f76746ef49061bf44c7d11252e56057470d1421bcd4e6506af3a67  weights_xoftr_640.ckpt
9b56ca3baa58201031ac102481788aa19e8a46a170fe833040f408eec6004f3f  weights_xoftr_840.ckpt
```

The repository contains sample images for inference. Full training and benchmark
datasets are separate downloads; see `XoFTR/docs/TRAINING.md` and the upstream
README before running those workflows. This setup does not start training,
download full datasets, or connect to an external logging account.
