# Encoder profiling image for Jetson Orin NX (JetPack 6 / L4T R36). Built by run.sh.
# The base image provides CUDA-enabled PyTorch for Jetson; pick the tag matching the
# board's L4T release (BASE_IMAGE in config.env).
ARG BASE_IMAGE=dustynv/l4t-pytorch:r36.4.0
FROM ${BASE_IMAGE}

ARG DINOV2_REF=7764ea0f912e53c92e82eb78a2a1631e92725fc8
ARG DINOV3_REF=6876159a11b4df116f30f667f8c9888617df0751
ENV DINOV2_REF=${DINOV2_REF} DINOV3_REF=${DINOV3_REF} MODELS_DIR=/opt/models PYTHONUNBUFFERED=1

# Model code (architecture only) at pinned upstream commits; no git needed in the base image.
ADD https://github.com/facebookresearch/dinov2/archive/${DINOV2_REF}.tar.gz /tmp/dinov2.tar.gz
ADD https://github.com/facebookresearch/dinov3/archive/${DINOV3_REF}.tar.gz /tmp/dinov3.tar.gz
RUN mkdir -p /opt/models/dinov2 /opt/models/dinov3 \
 && tar -xzf /tmp/dinov2.tar.gz -C /opt/models/dinov2 --strip-components=1 \
 && tar -xzf /tmp/dinov3.tar.gz -C /opt/models/dinov3 --strip-components=1 \
 && rm /tmp/dinov2.tar.gz /tmp/dinov3.tar.gz \
 && test -f /opt/models/dinov2/dinov2/hub/backbones.py \
 && test -f /opt/models/dinov3/dinov3/hub/backbones.py

# The backbones need only torch and numpy. Do not upgrade numpy if present: the
# Jetson torch wheel is built against the image's numpy.
RUN python3 -c "import numpy" 2>/dev/null || pip3 install --no-cache-dir "numpy<2"

WORKDIR /bench
COPY bench/ /bench/
ENTRYPOINT ["bash", "/bench/run_models.sh"]
