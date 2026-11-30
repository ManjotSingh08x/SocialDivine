#!/usr/bin/env bash
# Host entry point on the Jetson: enforce 15 W with no clock locking, then build the image and
# time reading + decoding the tile stores shipped from the laptop (ship_stores.sh). Nothing is
# compressed on the Jetson.
#
# The checks (which may need sudo) run in your terminal; everything after runs in a detached
# background worker, so the run survives Ctrl-C and SSH disconnects.
#   bash run.sh               checks, start the worker, follow its log
#   bash run.sh --attach      follow the log of the latest run again (after reconnecting)
#   bash run.sh --foreground  same as the default but without detaching
#   SMOKE=1 bash run.sh       decode data/stores_smoke instead (shipped with SMOKE=1 bash ship_stores.sh)
# Settings are in config.env; environment variables override them.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=config.env
source "$HERE/config.env"
LATEST="$HERE/results/latest"
STORES_ABS="$HERE/$STORES"

die() { echo "ERROR: $*" >&2; exit 1; }
log() { echo "[$(date +%H:%M:%S)] $*"; }
power_mode() { nvpmodel -q 2>/dev/null | sed -nE 's/^NV Power Mode: *//p'; }

follow() {  # follow a run's log until its worker exits; Ctrl-C only stops following
  local dir=$1 pid
  pid=$(cat "$dir/worker.pid" 2>/dev/null || echo "")
  trap 'echo; echo "Stopped following; the run continues. Reattach: bash run.sh --attach"; exit 0' INT
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    tail -n +1 -f --pid="$pid" "$dir/run.log"
  else
    cat "$dir/run.log"
  fi
  if [ -f "$dir/exit_code" ]; then
    echo "Run finished with exit code $(cat "$dir/exit_code"). Results: $dir"
    exit "$(cat "$dir/exit_code")"
  fi
  echo "Worker is not running and left no exit code (killed or rebooted?). Results so far: $dir"
  exit 1
}

checks() {
  [ -f /etc/nv_tegra_release ] || die "not a Jetson (/etc/nv_tegra_release missing)"
  L4T=$(head -n1 /etc/nv_tegra_release)
  [[ $L4T == "# R36"* ]] || die "expected JetPack 6 (L4T R36), found: $L4T"
  command -v "${DOCKER%% *}" >/dev/null || die "docker not found"
  [ -f "$STORES_ABS/manifest.json" ] || die "no $STORES_ABS/manifest.json; run ship_stores.sh on the laptop first"

  # 15 W power mode; the ID differs by module, so look it up by name.
  local mode_id
  mode_id=$(sed -nE 's/^< *POWER_MODEL +ID=([0-9]+) +NAME=15W *>.*/\1/p' /etc/nvpmodel.conf | head -n1)
  [ -n "$mode_id" ] || die "no 15W POWER_MODEL in /etc/nvpmodel.conf"
  if [ "$(power_mode)" != "15W" ]; then
    log "Switching power mode $(power_mode) -> 15W (ID $mode_id)"
    sudo nvpmodel -m "$mode_id" </dev/null || true
  fi
  [ "$(power_mode)" = "15W" ] || die "power mode is '$(power_mode)', not 15W (the switch may need a reboot)"

  # No clock locking / overclocking: jetson_clocks pins min frequency to max.
  local gpu_devfreq
  gpu_devfreq=$(compgen -G "/sys/class/devfreq/17000000.g*" | head -n1 || true)
  [ -n "$gpu_devfreq" ] || die "GPU devfreq node not found under /sys/class/devfreq"
  local gpu_min gpu_max
  gpu_min=$(cat "$gpu_devfreq/min_freq"); gpu_max=$(cat "$gpu_devfreq/max_freq")
  CPU_MIN=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)
  CPU_MAX=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq)
  if [ "$gpu_min" = "$gpu_max" ] || [ "$CPU_MIN" = "$CPU_MAX" ]; then
    die "clocks are locked (GPU $gpu_min-$gpu_max Hz, CPU $CPU_MIN-$CPU_MAX kHz); run 'sudo jetson_clocks --restore' or reboot"
  fi
  GPU_FREQ_RANGE="$((gpu_min / 1000000))-$((gpu_max / 1000000))MHz"
  log "Power mode 15W, GPU $GPU_FREQ_RANGE, CPU $((CPU_MIN / 1000))-$((CPU_MAX / 1000))MHz"

  # The disk the stores are read from: the cold read times depend on it.
  STORE_DEV=$(findmnt -n -o SOURCE,FSTYPE -T "$STORES_ABS" | tr -s ' ' || echo unknown)
  log "Stores: $STORES_ABS ($(du -sh "$STORES_ABS" | cut -f1)) on $STORE_DEV"

  STAMP=$(date +%Y%m%d_%H%M%S)
  RUN_DIR="$HERE/results/$(hostname)_$STAMP"
  mkdir -p "$RUN_DIR"
  ln -sfn "$RUN_DIR" "$LATEST"
  export L4T CPU_MIN CPU_MAX GPU_FREQ_RANGE STORE_DEV STAMP RUN_DIR
}

worker() {
  status=1  # global: the EXIT trap reads it after this function returns
  trap 'echo "$status" > "$RUN_DIR/exit_code"' EXIT
  echo $$ > "$RUN_DIR/worker.pid"
  log "Worker started (pid $$); log: $RUN_DIR/run.log"

  local image="tile-decode:latest"
  log "Step 1/2: building $image"
  $DOCKER build --progress=plain -t "$image" --build-arg BASE_IMAGE="$BASE_IMAGE" "$HERE" \
    || { log "docker build failed"; return; }

  local git_sha
  git_sha=$(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo unknown)
  git -C "$HERE" diff --quiet HEAD -- . 2>/dev/null || git_sha="$git_sha-dirty"

  tegrastats --interval 500 --logfile "$RUN_DIR/tegrastats.log" &
  local ts_pid=$!
  log "Step 2/2: reading and decoding the stores (cold random, cold sequential, warm passes)"
  # Same user as on the host, so the results are not root-owned. Stores are mounted read-only.
  # shellcheck disable=SC2086  # word-split the lists on purpose
  $DOCKER run --rm --ipc=host --name "tiledec_$STAMP" --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$STORES_ABS:/stores:ro" -v "$RUN_DIR:/results" \
    -e POWER_MODE=15W -e GIT_SHA="$git_sha" -e HOST_HOSTNAME="$(hostname)" \
    "$image" --stores /stores --out /results --require-power-mode 15W \
    --variants $VARIANTS --tile-m $TILE_M --codecs $CODECS \
    --warmup "$WARMUP" --seed "$SEED" --cooldown-s "$COOLDOWN_S"
  status=$?
  kill "$ts_pid" 2>/dev/null || true

  local mode_after
  mode_after=$(power_mode)
  cat > "$RUN_DIR/run_meta.json" <<EOF
{
  "stamp": "$STAMP", "hostname": "$(hostname)", "l4t": "$L4T",
  "power_mode_before": "15W", "power_mode_after": "$mode_after",
  "gpu_freq_range": "$GPU_FREQ_RANGE", "cpu_freq_range_khz": "$CPU_MIN-$CPU_MAX",
  "git_sha": "$git_sha", "image": "$image", "base_image": "$BASE_IMAGE",
  "stores": "$STORES", "store_device": "$STORE_DEV", "smoke": "$SMOKE",
  "variants": "$VARIANTS", "tile_m": "$TILE_M", "codecs": "$CODECS", "container_exit": $status
}
EOF
  [ "$mode_after" = "15W" ] || log "WARNING: power mode changed during the run (now '$mode_after')"
  log "Done (exit $status). Results: $RUN_DIR"
}

case "${1:-}" in
  --attach)
    [ -e "$LATEST" ] || die "no previous run in $HERE/results"
    follow "$(readlink -f "$LATEST")" ;;
  --worker)
    set +e; worker ;;
  --foreground)
    checks; set +e; worker 2>&1 | tee "$RUN_DIR/run.log" ;;
  "")
    checks
    setsid nohup bash "$0" --worker > "$RUN_DIR/run.log" 2>&1 < /dev/null &
    # Wait for the worker to record its pid so follow() can track it.
    for _ in $(seq 50); do [ -s "$RUN_DIR/worker.pid" ] && break; sleep 0.1; done
    log "Running in the background; safe to disconnect. Reattach: bash run.sh --attach"
    follow "$RUN_DIR" ;;
  *)
    die "unknown option $1 (use --attach or --foreground)" ;;
esac
