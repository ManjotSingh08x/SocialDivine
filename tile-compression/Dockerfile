# Tile decode benchmark image for Jetson Orin NX (JetPack 6 / L4T R36). Built by run.sh.
# Decode only, CPU only; the tile stores are mounted at run time. The base is the same L4T image
# random-input-profile uses, as a stand-in for the evaluation stack (Ubuntu 22.04, Python 3.10);
# pick the tag matching the board's L4T release.
ARG BASE_IMAGE=dustynv/l4t-pytorch:r36.4.0
FROM ${BASE_IMAGE}
ENV PYTHONUNBUFFERED=1

# Install from PyPI explicitly (the base image points pip at a Jetson mirror) and keep the
# image's numpy: the Jetson torch wheel is built against it.
COPY bench/requirements.txt /tmp/requirements.txt
RUN (python3 -c "import numpy; print('numpy==' + numpy.__version__)" || true) > /tmp/constraints.txt \
 && pip3 install --no-cache-dir --index-url https://pypi.org/simple -c /tmp/constraints.txt -r /tmp/requirements.txt \
 && python3 -c "import zstandard, lz4.frame, blosc2, imagecodecs, numpy; assert imagecodecs.JPEGLS.available and imagecodecs.JPEGXL.available; print('ok', numpy.__version__, imagecodecs.__version__)"

WORKDIR /bench
COPY bench/tilecodecs.py bench/decode_bench.py /bench/
ENTRYPOINT ["python3", "/bench/decode_bench.py"]
