# GPU evaluation server container (end-term guidelines 1.2): x86_64 + NVIDIA GPU, standard CUDA base image.
# The same pipeline as container_jetson/: same code, models, weights, thresholds and decision logic, same entry point
# and I/O. Only the platform layer differs (CUDA base image and the x86_64 builds of the same pinned packages).
#
#   docker build -t team4389:endterm-gpu .
#   docker run --rm --gpus all --network none \
#       -v <preprocessed_reference_dir>:/ref:ro -v <input_dir>:/input:ro -v <output_dir>:/output \
#       team4389:endterm-gpu /ref /input /output/results.csv
#
# The same image runs the reference preprocessing (preprocessing/run_preprocessing.sh):
#   docker run --rm --gpus all --network none -v <raw_ref>:/raw:ro -v <artefacts>:/art \
#       --entrypoint /opt/sd/code/preprocess team4389:endterm-gpu /raw /art
#
# Default: CUDA 12.8 builds of the same torch 2.8.0 / torchvision 0.23.0. They carry kernels for sm_70 .. sm_120
# (Volta to Blackwell). Blackwell needs an NVIDIA driver >= 570; older GPUs run them on an older CUDA 12 driver through
# minor-version compatibility (tested: H100 with driver 550). The CUDA 12.6 builds that match the Jetson stack have no
# Blackwell (sm_120) kernels. ideaForge shares the exact server specification on 4 Dec 2026. If the image does not start
# on that driver (no Blackwell GPU), build the cu126 flavour; only the platform layer changes:
#   docker build -t team4389:endterm-gpu \
#     --build-arg CUDA_BASE=nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04 \
#     --build-arg TORCH_WHL_X86="https://download-r2.pytorch.org/whl/cu126/torch-2.8.0%2Bcu126-cp310-cp310-manylinux_2_28_x86_64.whl#sha256=6bf3c0085af4176137f216c39995dede9beda9af1307fd1dee2305f4f351eb42" \
#     --build-arg TORCHVISION_WHL_X86="https://download-r2.pytorch.org/whl/cu126/torchvision-0.23.0%2Bcu126-cp310-cp310-manylinux_2_28_x86_64.whl#sha256=29750c7b2236e1714823b3441a64c498d84366672c9f09a87d72bd2be8867080" .
ARG CUDA_BASE=nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04
FROM ${CUDA_BASE}

ARG TORCH_WHL_X86="https://download-r2.pytorch.org/whl/cu128/torch-2.8.0%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl#sha256=0c96999d15cf1f13dd7c913e0b21a9a355538e6cfc10861a17158320292f5954"
ARG TORCHVISION_WHL_X86="https://download-r2.pytorch.org/whl/cu128/torchvision-0.23.0%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl#sha256=460bc8d70f63bdb433a7351decc2c1ae1903f7f378e4a7614fc8e8c97a5c36aa"
ARG NUMPY_VERSION="1.26.4"
ARG OPENCV_VERSION="4.10.0.84"
ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip ca-certificates libopenblas0 libgomp1 libjpeg-turbo8 libpng16-16 \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache/pip \
    pip3 install "${TORCH_WHL_X86}" "${TORCHVISION_WHL_X86}" "numpy==${NUMPY_VERSION}"
RUN python3 -c "import importlib.metadata as m; \
print('\n'.join(f'{d}=={m.version(d)}' for d in ('torch', 'torchvision', 'numpy')))" > /opt/constraints.txt
ENV PIP_CONSTRAINT=/opt/constraints.txt
COPY requirements.txt /opt/sd/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip3 install "opencv-contrib-python-headless==${OPENCV_VERSION}" -r /opt/sd/requirements.txt

COPY models /opt/sd/models
COPY code /opt/sd/code
ENV SD_MODELS=/opt/sd/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/tmp/hf TORCH_HOME=/tmp/torch \
    PYTHONDONTWRITEBYTECODE=1
RUN python3 -c "import os, sys; sys.path.insert(0, '/opt/sd/code'); \
import torch, cv2, rasterio, kornia, scipy; \
from sd import build, disklg, render_compare_pnp, settings, ttiers; \
assert settings.FINE_SCHEDULE == 't11', settings.FINE_SCHEDULE; \
assert settings.T_FAST_TIER == 't11_fast', settings.T_FAST_TIER; \
assert settings.RETRIEVAL_ENCODER == 'caevl', settings.RETRIEVAL_ENCODER; \
assert os.path.isfile(settings.CAEVL_WEIGHTS), settings.CAEVL_WEIGHTS; \
assert os.path.isfile(settings.DISK_LG_WEIGHTS), settings.DISK_LG_WEIGHTS; \
assert os.path.isfile(os.path.join(settings.MODELS_DIR, 'disklg', settings.T_TIER_CKPT['t11'])); \
print('image OK | torch', torch.__version__, torch.cuda.get_arch_list() if hasattr(torch.cuda, 'get_arch_list') else '', '| scipy', scipy.__version__, '| schedule', settings.FINE_SCHEDULE, '| models', settings.MODELS_DIR)"
WORKDIR /opt/sd
ENTRYPOINT ["/opt/sd/code/run"]
