#!/usr/bin/env bash
# Runs ON one test host (kratos or the Jetson). Started by run.sh; run it by hand only to debug.
#   remote.sh <work_dir> <gpu|jetson>
# <work_dir>/src holds this commit's endterm/ and submission/. Settings come from the environment (run.sh sets them
# from hosts.env): MODELS REF DATA XOFTR, and optionally LIMIT RAW PREPROCESS DOCKER RUNNER PY.
# Everything is written under <work_dir>: build.log tests.log run.log out/results.csv summary.json status.txt.
#
#   0. host state: Jetson in 15 W with clocks not locked and the base image loaded; GPU visible; Docker usable
#   1. package: endterm/make_package.sh with the host's models (the submission layout, guidelines section 2)
#   2. image: docker build of container_jetson/ or container_gpu/
#   3. unit tests inside that image (the target's own Python and libraries)
#   4. preprocessing (GPU hosts, only with --preprocess and RAW): preprocessing/run_preprocessing.sh -> <work_dir>/ref
#   5. the run: the image's entry point on the first LIMIT images of DATA (all if LIMIT=0), no network
#   6. score.py: output format, per-image latency under 30 s, points against the ground truth
set -uo pipefail
W="$(cd -- "$1" && pwd)"; PLAT="$2"
DOCKER="${DOCKER:-docker}"; RUNNER="${RUNNER:-docker}"; LIMIT="${LIMIT:-0}"; TAG="team4389:e2e-$PLAT"
S="$W/src"; P="$W/pkg"
cd "$W" || exit 2
pass=(); fail=()
ok() { pass+=("$1"); echo "PASS  $1"; }
bad() { fail+=("$1"); echo "FAIL  $1"; }
step() { echo; echo "[$(date +%T)] == $*"; }
finish() {
  { for p in "${pass[@]}"; do echo "PASS  $p"; done; for f in "${fail[@]}"; do echo "FAIL  $f"; done; } > status.txt
  echo; echo "== $(hostname) ($PLAT, $RUNNER): ${#pass[@]} passed, ${#fail[@]} failed"
  [ ${#fail[@]} -eq 0 ]; exit
}
abort() { bad "$1"; finish; }
case "$PLAT" in
  jetson) GPU=(--runtime nvidia) ;;
  gpu) GPU=(--gpus all) ;;
  *) abort "platform '$PLAT' (expected gpu or jetson)" ;;
esac

step "0. host state"
for v in MODELS DATA; do [ -d "${!v:-}" ] || abort "$v=${!v:-} is not a folder"; done
[ -f "$DATA/metadata.csv" ] || abort "$DATA/metadata.csv missing"
if [ "$PLAT" = jetson ]; then
  mode="$(nvpmodel -q 2>/dev/null | sed -nE 's/^NV Power Mode: *//p')"
  [ "$mode" = 15W ] || abort "Jetson power mode is '$mode', not 15W (sudo nvpmodel -m 2): timings would not count"
  g="$(compgen -G '/sys/class/devfreq/17000000.g*' | head -n1)"
  [ -n "$g" ] && [ "$(cat "$g/min_freq")" = "$(cat "$g/max_freq")" ] && abort "GPU clocks are locked (jetson_clocks)"
else
  nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader || abort "no NVIDIA GPU visible"
fi
if [ "$RUNNER" = docker ]; then
  $DOCKER info >/dev/null 2>&1 || abort "'$DOCKER info' fails: this account cannot use Docker (set DOCKER or RUNNER)"
  [ "$PLAT" = gpu ] || $DOCKER image inspect uav-geoloc-base:jp6-arm64 >/dev/null 2>&1 \
    || abort "Jetson base image uav-geoloc-base:jp6-arm64 not loaded (docker load -i uav-geoloc-base_jp6-arm64.tar.gz)"
else
  "${PY:?RUNNER=native needs PY}" -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())' \
    || abort "PY=$PY cannot import torch"
fi
ok "host state ($(hostname), $PLAT, $RUNNER)"

step "1. package"
[ -z "${XOFTR:-}" ] || [ ! -d "$XOFTR" ] || [ -d "$S/submission/code/XoFTR/src" ] || cp -r "$XOFTR" "$S/submission/code/XoFTR"
if bash "$S/endterm/make_package.sh" "$P" "$MODELS" > package.log 2>&1; then ok "package"; else
  tail -5 package.log; abort "package (package.log)"; fi
CODE="$P/container_$PLAT/code"
export SD_MODELS="$P/container_$PLAT/models"   # native runs; the images set it themselves

if [ "$RUNNER" = docker ]; then
  step "2. image $TAG"
  if DOCKER_BUILDKIT=1 $DOCKER build -t "$TAG" "$P/container_$PLAT" > build.log 2>&1; then ok "image build"; else
    tail -15 build.log; abort "image build (build.log)"; fi
fi

step "3. unit tests"
if [ "$RUNNER" = docker ]; then   # pytest is not in the image: install it into /tmp of this throw-away container
  $DOCKER run --rm "${GPU[@]}" -e PYTHONDONTWRITEBYTECODE=1 -v "$S/submission:/w:ro" -w /w --entrypoint sh "$TAG" \
    -c 'pip3 install -q --target /tmp/pt pytest && PYTHONPATH=/tmp/pt python3 -m pytest -q -p no:cacheprovider tests' \
    > tests.log 2>&1
else
  ( cd "$S/submission" && PYTHONDONTWRITEBYTECODE=1 "$PY" -m pytest -q -p no:cacheprovider tests ) > tests.log 2>&1
fi && ok "unit tests ($(tail -1 tests.log | tr -d '=' | xargs))" || { tail -15 tests.log; bad "unit tests (tests.log)"; }

if [ "${PREPROCESS:-0}" = 1 ]; then
  step "4. preprocessing"
  [ "$PLAT" = gpu ] && [ -d "${RAW:-}" ] || abort "--preprocess needs a GPU host with RAW set to the raw map folder"
  rm -rf "$W/ref"
  if [ "$RUNNER" = docker ]; then
    IMAGE_TAG="$TAG" DOCKER="$DOCKER" bash "$P/preprocessing/run_preprocessing.sh" "$RAW" "$W/ref"
  else
    "$PY" "$P/preprocessing/code/preprocess" "$RAW" "$W/ref"
  fi > preprocess.log 2>&1 && ok "preprocessing ($(grep -o 'done in [0-9]* s' "$W/ref/preprocess.log" | tail -1))" \
    || { tail -15 preprocess.log; abort "preprocessing (preprocess.log)"; }
  REF="$W/ref"
fi
[ -f "${REF:-}/index.json" ] || abort "REF=${REF:-} is not a preprocessed reference folder (no index.json)"

step "5. run"
IN="$DATA"
if [ "$LIMIT" -gt 0 ]; then   # the first LIMIT images, as their own input folder (copies: mounts do not follow links)
  IN="$W/input"; rm -rf "$IN"; mkdir -p "$IN/images"
  head -n $((LIMIT + 1)) "$DATA/metadata.csv" > "$IN/metadata.csv"
  imgs="$DATA/images"; [ -d "$imgs" ] || imgs="$DATA"
  tail -n +2 "$IN/metadata.csv" | cut -d, -f1 | while read -r f; do cp "$imgs/$f" "$IN/images/"; done
fi
rm -rf out; mkdir -p out
t0=$(date +%s)
if [ "$RUNNER" = docker ]; then
  $DOCKER run --rm "${GPU[@]}" --network none -v "$REF":/ref:ro -v "$IN":/input:ro -v "$W/out":/output \
    "$TAG" /ref /input /output/results.csv 2> run.log
  rc=$?
  $DOCKER run --rm -v "$W/out":/o --entrypoint chown "$TAG" -R "$(id -u):$(id -g)" /o   # written as root
else
  "$PY" "$CODE/run" "$REF" "$IN" out/results.csv 2> run.log; rc=$?
fi
n=$(($(wc -l < "$IN/metadata.csv") - 1))
[ $rc -eq 0 ] && ok "run: $n images in $(($(date +%s) - t0)) s" || { tail -15 run.log; bad "run exited $rc (run.log)"; }

step "6. score"
if python3 "$S/endterm/e2e/score.py" "$IN/metadata.csv" out/results.csv run.log --json summary.json; then
  ok "output format, 30 s deadline, solution started"; else bad "output checks (errors in summary.json)"; fi
finish
