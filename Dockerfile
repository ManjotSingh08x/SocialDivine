# Prototype scaffold only. Supply the organisers' actual Jetson base image.
# Example: docker build --build-arg JETSON_BASE_IMAGE=<specified-image> -t geoloc .
ARG JETSON_BASE_IMAGE
FROM ${JETSON_BASE_IMAGE}
WORKDIR /app
COPY pyproject.toml README.md ./
COPY geoloc ./geoloc
RUN python3 -m pip install --no-cache-dir .
COPY config.yaml ./
# Smoke-test command, NOT the competition's REF_DIR/IN_DIR/OUT_CSV entry point.
CMD ["python3", "-m", "geoloc.demo", "--output", "/app/artifacts/demo"]

