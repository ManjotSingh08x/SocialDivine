# Jetson container (end-term guidelines 1.1): Jetson Orin NX 16 GB, JetPack 6 (L4T R36.4), 15 W.
# Built FROM the specified Jetson base image; all code, models and scripts are inside the image.
#
#   docker build -t team4389:endterm-jetson .
#   docker run --rm --runtime nvidia --network none \
#       -v <preprocessed_reference_dir>:/ref:ro -v <input_dir>:/input:ro -v <output_dir>:/output \
#       team4389:endterm-jetson /ref /input /output/results.csv
#
# Needs BuildKit (docker buildx) and the base image loaded: docker load -i uav-geoloc-base_jp6-arm64.tar.gz
# The pinned versions are the kit's (base/versions.env); the same stack produced every Orin result in the report.
ARG BASE_IMAGE=uav-geoloc-base:jp6-arm64
FROM ${BASE_IMAGE}

ARG TORCH_WHL_ARM64="https://pypi.jetson-ai-lab.io/jp6/cu126/+f/62a/1beee9f2f1470/torch-2.8.0-cp310-cp310-linux_aarch64.whl#sha256=62a1beee9f2f147076a974d2942c90060c12771c94740830327cae705b2595fc"
ARG TORCHVISION_WHL_ARM64="https://pypi.jetson-ai-lab.io/jp6/cu126/+f/907/c4c1933789645/torchvision-0.23.0-cp310-cp310-linux_aarch64.whl#sha256=907c4c1933789645ebb20dd9181d40f8647978e6bd30086ae7b01febb937d2d1"
ARG CUSPARSELT_URL_ARM64="https://developer.download.nvidia.com/compute/cusparselt/redist/libcusparse_lt/linux-aarch64/libcusparse_lt-linux-aarch64-0.7.1.0-archive.tar.xz"
ARG CUSPARSELT_SHA256_ARM64="d3b0a660fd552e0bd9a4491b15299d968674833483d5f164cfea35e70646136c"
ARG NUMPY_VERSION="1.26.4"
ARG OPENCV_VERSION="4.10.0.84"

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        libopenblas0 libgomp1 libjpeg-turbo8 libpng16-16 \
    && rm -rf /var/lib/apt/lists/*
# cuSPARSELt (torch >= 2.6 links it; JetPack 6 does not ship it), then the Jetson torch / torchvision wheels
RUN --mount=type=cache,target=/root/.cache/pip \
    set -eu; \
    curl -fsSL "${CUSPARSELT_URL_ARM64}" -o /tmp/cusparselt.tar.xz; \
    echo "${CUSPARSELT_SHA256_ARM64}  /tmp/cusparselt.tar.xz" | sha256sum -c -; \
    mkdir -p /tmp/cusparselt; tar -xJf /tmp/cusparselt.tar.xz -C /tmp/cusparselt --strip-components=1; \
    cp -a /tmp/cusparselt/lib/*.so* /usr/local/cuda/lib64/; rm -rf /tmp/cusparselt*; \
    for i in 1 2 3; do timeout 120 ldconfig && break; done; \
    pip3 install "${TORCH_WHL_ARM64}" "${TORCHVISION_WHL_ARM64}" "numpy==${NUMPY_VERSION}"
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
print('image OK | torch', torch.__version__, '| scipy', scipy.__version__, '| schedule', settings.FINE_SCHEDULE, '| models', settings.MODELS_DIR)"
WORKDIR /opt/sd
ENTRYPOINT ["/opt/sd/code/run"]
