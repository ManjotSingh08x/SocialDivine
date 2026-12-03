# GPU server container (accuracy run): x86_64 + NVIDIA GPU

The same pipeline as `container_jetson/`. The code, models, weights, thresholds and decision logic are identical (the
`code/` and `models/` folders are byte-identical copies; see `../MANIFEST.sha256`), and so are the entry point and
I/O. Only the platform layer differs: a standard CUDA base image (`nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04`) and
the x86_64 CUDA 12.8 builds of the same pinned packages (torch 2.8.0, torchvision 0.23.0, numpy 1.26.4, OpenCV 4.10.0.84,
`requirements.txt`). No TensorRT engines are used.

Results may differ slightly from the Jetson run in two ways:
- **Timing:** the pipeline starts a fine-matching candidate only while the elapsed time allows it (29 s budget). The
  faster server tries more candidates, so it can answer frames the Jetson leaves as `no_match`.
- **Arithmetic:** floating-point results differ in the last bits between GPU architectures.

## Build
```
docker build -t team4389:endterm-gpu .     # needs BuildKit; network only during the build
```
The default flavour is CUDA 12.8. It runs on Volta to Blackwell GPUs (sm_70 to sm_120).
A Blackwell GPU needs an NVIDIA driver ≥ 570; older GPUs also run it on an older CUDA 12 driver through CUDA minor-version
compatibility (tested on 3 Dec 2026: H100 with driver 550 and RTX 5070 Ti with driver 580, full dev runs).
ideaForge shares the exact server specification on 4 Dec 2026. If the image does not start on that driver, the
Dockerfile header gives the one-command CUDA 12.6 build: `CUDA_BASE` and the two wheel URLs change, nothing else.

## Run
```
docker run --rm --gpus all --network none \
  -v <preprocessed_reference_dir>:/ref:ro -v <input_dir>:/input:ro -v <output_dir>:/output \
  team4389:endterm-gpu /ref /input /output/results.csv
```
The arguments, input handling and output format are those of `container_jetson/README.md`.

The same image runs the reference preprocessing; see `../preprocessing/`.
