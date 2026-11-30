# Setup verification

Verified on 2026-11-05 with `/home/box/uav_env/bin/python`, Python 3.10.12,
PyTorch 2.8.0, torchvision 0.23.0, CUDA 12.6, and NVIDIA Orin.

## Environment

- `python -m pip check`: **No broken requirements found**.
- All direct dependency imports passed, including Lightning, Ray, Kornia,
  Albumentations, HDF5, OpenCV, JupyterLab, W&B, and development tools.
- Existing Transformers, Qdrant, and rasterio imports passed.
- Every pre-existing package version was preserved, except pip intentionally
  changed from 22.0.2 to 24.0. The original NVIDIA torch wheel builds are retained.
- The complete installed package snapshot is `uav_env.installed.txt`.

## Pretrained inference

Used the official notebook pair:

```text
XoFTR/assets/METU_VisTIR_samples/cloudy/scene_7/visible/images/IM_04525.jpg
XoFTR/assets/METU_VisTIR_samples/cloudy/scene_7/thermal/images/IM_01139.jpg
```

| Device | Checkpoint/resize | Raw matches | Fundamental-matrix inliers |
| --- | --- | ---: | ---: |
| Orin CUDA | 640 | 930 | 540 |
| Orin CUDA | 840 | 1,152 | 764 |
| CPU | 640 | 931 | Not requested |

GPU runs used MAGSAC with a 3-pixel threshold, confidence 0.999, and 10,000 maximum
iterations. Saved arrays passed shape, finite-value, and confidence-range checks.
Small CPU/GPU differences around matching thresholds are expected; these are
sample smoke tests, not an accuracy benchmark or deterministic performance claim.

Artifacts: `results/demo_640.npz`, `results/demo_840.npz`, `results/demo_cpu.npz`,
and the two GPU match visualizations `results/demo_640.jpg` and `demo_840.jpg`.
GPU access required running outside the agent sandbox. The Jetson driver printed
allocation warnings during startup, but both runs completed successfully.

## Regression tests

```bash
/home/box/uav_env/bin/python -m unittest discover -s tests -v
```

All six tests passed: CPU preprocessing and original-coordinate scaling,
unchanged global gradient state, isolated inference configuration, no fabricated
fine match when every score fails, synthetic homography recovery/outlier
filtering, insufficient-match handling, and input validation. Related assertions
are grouped into six test methods.

The CLI help for local inference, upstream relative-pose evaluation, and upstream
training loaded successfully. Full dataset evaluation and training were not run.
The training scripts retain legacy Trainer arguments requiring migration;
see `REPOSITORY_REVIEW.md`.
