# XoFTR repository inspection

Inspected upstream commit `e0fbea431b30be9742effbf5577c90aa8eb938f9`
from [OnderT/XoFTR](https://github.com/OnderT/XoFTR).

## What the model does

XoFTR performs dense local correspondence estimation between an image pair,
with pretrained weights intended for visible/thermal cross-modal matching.
It is the fine matching stage after candidate retrieval: pass a UAV query and
each retrieved reference image, then assess the geometric consistency of the
returned correspondences. The model does not itself query the vector database,
rank an entire reference collection, or convert pixels into geographic coordinates.

The forward path in `XoFTR/src/xoftr/xoftr.py` is:

1. Standardize each grayscale image by its own mean and standard deviation.
2. Extract 1/2, 1/4, and 1/8 resolution features using a shared ResNet backbone.
   Channel widths are 128, 196, and 256. Equal-size pairs share one concatenated
   backbone pass; unequal sizes are processed separately.
3. Add sinusoidal position encodings to coarse features. Four alternating
   self-attention/cross-attention pairs exchange information between images,
   using eight attention heads and linear attention.
4. Form coarse similarities and select directional nearest-neighbor matches
   above the coarse threshold. This selection allows more than strict mutual
   one-to-one correspondence. The default threshold is 0.3.
5. Refine selected neighborhoods through the medium/fine modules (3×3 medium
   windows, 5×5 fine windows), apply fine confidence filtering (default 0.1),
   and predict subpixel offsets with an MLP.
6. Return matching coordinates and fine confidence scores. The I/O wrapper
   maps resized-image coordinates back to original pixel coordinates.

The default returns the best fine correspondence per coarse window. The
`denser` option instead retains mutual matches within each fine window.
Confidence is a matching score, not a calibrated probability of geolocation
correctness. Geometry and spatial coverage still need to be checked downstream.

## Repository map

| Path inside `XoFTR/` | Purpose |
| --- | --- |
| `src/xoftr/` | Backbone, coarse transformer, local refinement, subpixel matching |
| `src/config/default.py` | YACS defaults for architecture, matching, data, training |
| `src/utils/data_io.py` | Image loading, resizing, device placement, coordinate scaling |
| `notebooks/xoftr_demo.ipynb` | Official single-pair example and optional geometry filtering |
| `test_relative_pose.py` | Standalone METU-VisTIR relative-pose evaluation |
| `src/utils/metrics.py` | Epipolar errors, pose estimation, AUC aggregation |
| `src/lightning/`, `src/losses/` | Legacy Lightning training/pretraining/evaluation logic |
| `src/datasets/`, `configs/data/` | MegaDepth, KAIST pretraining, VisTIR, ScanNet data handling |
| `docs/TRAINING.md`, `scripts/reproduce_train/` | Dataset setup and paper reproduction commands |
| `assets/METU_VisTIR_samples/` | Small visible/thermal sample collection |

## Local adaptations

The original environment assumes Python 3.8 and pins several old binary packages.
This machine uses Python 3.10, ARM64, an Orin GPU, and an existing Jetson CUDA 12.6
PyTorch installation. The top-level requirements preserve that installation and
existing UAV packages. Lightning 1.7.7 avoids the protobuf cap in older Lightning
versions, while retaining legacy API aliases. Pip 24.0 is retained to parse its
old dependency metadata. Runtime code does not need Lightning or Ray to match a pair.

`compatibility.patch` records the small upstream source changes:

- Accept an explicit device and replace hardcoded `.cuda()` placement.
- Load tensor-only checkpoints on CPU with `weights_only=True`, then move the
  model to the requested device.
- Use a local inference context instead of globally disabling gradients.
- Keep inference configuration changes isolated from later training configurations.
- Return zero fine matches when none pass the threshold during inference.
  Upstream otherwise injects a confidence-1 match. Training fallback is retained.
- Replace the removed `np.bool` alias in the pose-evaluation failure path.
- Report unreadable images and zero-sized resized dimensions clearly.

The new top-level `inference.py` adds a reusable matcher and CLI, optional
homography/fundamental-matrix MAGSAC filtering, compressed match export, and
visualization. `run_xoftr.sh` always invokes `/home/box/uav_env/bin/python`.

## Training and benchmark boundaries

Full METU-VisTIR pose evaluation needs its scene indices, camera calibration,
poses, and image dataset. Inference on ordinary pairs requires only the two
images and a checkpoint. The two public checkpoints are trained for 640 and
840 resize settings; use the corresponding pair of checkpoint and resize.

The optimizer implementation is in `src/optimizers/__init__.py`, with Adam and
AdamW choices and configured learning-rate schedulers. The training CLI imports
successfully with the installed packages. Full training is not validated:
`train.py` and `pretrain.py` still use old Lightning trainer arguments such as
`weights_summary` and `reload_dataloaders_every_epoch`, which need migration
before training with Lightning 1.7.7. Their dataset paths, distributed setup, and
optimizer hooks also need validation for a real training run. The standalone
`test_relative_pose.py` does not use the Lightning trainer.

Training data requirements are KAIST visible/LWIR pairs for pretraining and
MegaDepth images, depths, camera metadata, and pair indices for fine-tuning.
The paper reproduction scripts target multiple GPUs. No training or full-dataset
accuracy evaluation is implied by a successful sample inference check.

The upstream code is Apache-2.0 licensed. METU-VisTIR has its own
CC BY-NC-SA 4.0 dataset license, as documented in the upstream README.
