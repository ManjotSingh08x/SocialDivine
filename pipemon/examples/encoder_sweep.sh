#!/usr/bin/env bash
# Sweep every candidate encoder x precision x input size through pipemon, one fresh container
# per configuration (so each has its own clean process and startup). Run it under run_eval.sh:
#
#   IMG=random-input-profile:7764ea0-6876159
#   bash run_eval.sh -n 3 --label encoder_sweep --image "$IMG" -- bash examples/encoder_sweep.sh "$IMG"
#
# Environment (defaults match random-input-profile's candidates):
#   MODELS, PRECISIONS ("fp32 fp16"), SIZES ("224 336"), QUERIES (100), WARMUP (3)
#   CONFIG_COOLDOWN_S (5)       pause between configurations
#   TEMP_START_MAX_C (60)       then wait (max 2 min) until the GPU is at most this temperature
# A configuration that fails (e.g. out of memory) is recorded with a config_failed mark and the
# sweep continues.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
IMG=${1:?usage: encoder_sweep.sh IMAGE}
MODELS=${MODELS:-"dinov2_s14_reg dinov2_b14_reg dinov2_l14_reg dinov3_s16 dinov3_splus16 dinov3_b16 dinov3_l16 convnext_t convnext_s convnext_b convnext_l"}
PRECISIONS=${PRECISIONS:-"fp32 fp16"}
SIZES=${SIZES:-"224 336"}
QUERIES=${QUERIES:-100}
WARMUP=${WARMUP:-3}
CONFIG_COOLDOWN_S=${CONFIG_COOLDOWN_S:-5}
TEMP_START_MAX_C=${TEMP_START_MAX_C:-60}
SOCK=${PIPEMON_SOCK:-/run/pipemon/pipemon.sock}
SOCK_DIR=$(dirname "$SOCK")

log() { echo "[$(date +%H:%M:%S)] $*"; }
gpu_temp() {
  local z
  for z in /sys/class/thermal/thermal_zone*; do
    if [ "$(cat "$z/type" 2>/dev/null)" = "gpu-thermal" ]; then awk '{ printf "%.1f", $1 / 1000 }' "$z/temp"; return; fi
  done
}
wait_cool() {
  sleep "$CONFIG_COOLDOWN_S"
  local deadline=$((SECONDS + 120)) t
  while t=$(gpu_temp); [ -n "$t" ] && ! awk -v t="$t" -v m="$TEMP_START_MAX_C" 'BEGIN { exit !(t <= m) }'; do
    [ $SECONDS -ge $deadline ] && { log "GPU still at ${t} C; continuing"; return; }
    sleep 5
  done
}

read -ra MS <<< "$MODELS"; read -ra PS <<< "$PRECISIONS"; read -ra SZ <<< "$SIZES"
total=$(( ${#MS[@]} * ${#PS[@]} * ${#SZ[@]} )) k=0 failed=0
log "encoder sweep: $total configurations, $QUERIES queries each, image $IMG"
for hw in "${SZ[@]}"; do
  for m in "${MS[@]}"; do
    for p in "${PS[@]}"; do
      k=$((k + 1))
      name="$m.$p.$hw"
      wait_cool
      log "--- [$k/$total] $name (GPU $(gpu_temp) C)"
      docker run --rm --runtime nvidia --ipc=host \
        -v "$SOCK_DIR:$SOCK_DIR" -e PIPEMON_SOCK="$SOCK" \
        -v "$HERE/python:/pipemon:ro" -v "$HERE/examples:/examples:ro" -e PYTHONPATH=/pipemon \
        --entrypoint python3 "$IMG" /examples/encoder_pipeline.py \
        --model "$m" --precision "$p" --hw "$hw" --queries "$QUERIES" --warmup "$WARMUP"
      code=$?
      if [ "$code" -ne 0 ]; then
        failed=$((failed + 1))
        log "FAILED: $name (exit $code)"
        "$HERE/bin/pipemon" mark --sock "$SOCK" mark config_failed "$name" "exit=$code" || true
      fi
    done
  done
done
log "encoder sweep done: $total configurations, $failed failed"
[ "$failed" -eq 0 ]
