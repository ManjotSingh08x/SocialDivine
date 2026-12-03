#!/usr/bin/env bash
# One command (end-term guidelines 1.3): raw reference folder -> artefacts folder that both containers load.
#   ./run_preprocessing.sh <raw_reference_dir> <artefacts_dir>
# Builds the image from this folder (x86_64 + NVIDIA GPU, the same image as container_gpu/) unless it exists, then
# runs code/preprocess in it with no network access. Fully automatic: no prompts, no manual steps.
# Logs: <artefacts_dir>/preprocess.log (timed steps, written by the pipeline) and <artefacts_dir>/run_preprocessing.log
# (this script: start, end and total wall-clock time).
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: $0 <raw_reference_dir> <artefacts_dir>" >&2; exit 2; }
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
raw="$(cd -- "$1" && pwd)"; mkdir -p "$2"; art="$(cd -- "$2" && pwd)"
tag="${IMAGE_TAG:-team4389:endterm-gpu}"
DOCKER="${DOCKER:-docker}"
log="$art/run_preprocessing.log"
echo "[$(date -Is)] start: raw $raw -> artefacts $art (image $tag)" | tee -a "$log"
t0=$(date +%s)
if ! $DOCKER image inspect "$tag" >/dev/null 2>&1; then
  echo "[$(date -Is)] building $tag from $here" | tee -a "$log"
  DOCKER_BUILDKIT=1 $DOCKER build -t "$tag" "$here" 2>&1 | tee -a "$log"
fi
t1=$(date +%s)
$DOCKER run --rm --gpus all --network none --shm-size=8g -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$raw":/raw:ro -v "$art":/art --entrypoint /opt/sd/code/preprocess "$tag" /raw /art 2>&1 | tee -a "$log"
t2=$(date +%s)
echo "[$(date -Is)] done: preprocessing $((t2 - t1)) s (image build $((t1 - t0)) s), total $((t2 - t0)) s" | tee -a "$log"
