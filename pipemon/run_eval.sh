#!/usr/bin/env bash
# Jetson host runner: check 15 W / no clock locking, start the pipemon daemon (root), run a
# command N times with run_start/run_end marks and a cooldown before each, then stop the daemon.
# The checks and sudo prompt run in your terminal; the repeats run in a detached background
# worker, so the run survives Ctrl-C and SSH disconnects.
#
#   bash run_eval.sh [options] -- COMMAND [ARGS...]
#   bash run_eval.sh --attach        follow the latest run's log again
#   bash run_eval.sh --stop          stop the latest run (command and daemon)
# Options:
#   -n N                 repeats (default 5)
#   --label NAME         label stored with the results (default: first word of the command)
#   --image IMAGE        Docker image whose size to record
#   --interval-ms MS     system/RSS sampling period (default 20)
#   --nvmap-interval-ms MS   per-process GPU memory sampling period (default 100)
#   --hwm-reset          exact per-span RSS peaks via VmHWM (only for non-nested spans)
#   --foreground         don't detach
#   --no-checks          laptop dry run: no Jetson checks, no sudo, socket under $XDG_RUNTIME_DIR
# Environment: COOLDOWN_S (20), TEMP_START_MAX_C (60), PIPEMON_SOCK (/run/pipemon/pipemon.sock),
#              PIPEMON_RESULTS (results folder, default ./results).
#
# A containerised command must mount the socket directory, e.g.
#   bash run_eval.sh -n 5 -- docker run --rm --runtime nvidia -v /run/pipemon:/run/pipemon IMAGE python3 eval.py
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
BIN="$HERE/bin/pipemon"
RESULTS_ROOT=${PIPEMON_RESULTS:-$HERE/results}
LATEST="$RESULTS_ROOT/latest"
COOLDOWN_S=${COOLDOWN_S:-20}
TEMP_START_MAX_C=${TEMP_START_MAX_C:-60}

die() { echo "ERROR: $*" >&2; exit 1; }
log() { echo "[$(date +%H:%M:%S)] $*"; }
power_mode() { nvpmodel -q 2>/dev/null | sed -nE 's/^NV Power Mode: *//p'; }

gpu_temp() {  # GPU temperature in C, empty if unknown
  local z
  for z in /sys/class/thermal/thermal_zone*; do
    if [ "$(cat "$z/type" 2>/dev/null)" = "gpu-thermal" ]; then
      awk '{ printf "%.1f", $1 / 1000 }' "$z/temp"; return
    fi
  done
}

follow() {  # follow a run's log until its worker exits; Ctrl-C only stops following
  local dir=$1 pid
  pid=$(cat "$dir/worker.pid" 2>/dev/null || echo "")
  trap 'echo; echo "Stopped following; the run continues. Reattach: bash run_eval.sh --attach"; exit 0' INT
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

# --- arguments -----------------------------------------------------------------
# The worker inherits its settings through the environment, so defaults apply only outside it.
MODE=detach
case "${1:-}" in
  --attach) [ -e "$LATEST" ] || die "no previous run in $RESULTS_ROOT"; follow "$(readlink -f "$LATEST")" ;;
  --stop)
    [ -e "$LATEST" ] || die "no previous run in $RESULTS_ROOT"
    dir=$(readlink -f "$LATEST")
    pid=$(cat "$dir/worker.pid" 2>/dev/null || echo "")
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"  # the worker leads its own process group
      log "Stopped worker $pid"
    fi
    sock=$(sed -n 's/^socket=//p' "$dir/meta.txt" 2>/dev/null || true)
    if "$BIN" mark --sock "${sock:-${PIPEMON_SOCK:-/run/pipemon/pipemon.sock}}" shutdown 2>/dev/null; then
      log "Sent shutdown to the daemon"
    else
      log "Daemon not reachable (already stopped?)"
    fi
    sleep 0.5
    [ -f "$dir/exit_code" ] || echo 130 > "$dir/exit_code"
    exit 0 ;;
  --worker) MODE=worker; shift ;;
esac

if [ "$MODE" != worker ]; then
  REPEATS=5 LABEL="" IMAGE="" INTERVAL_MS=20 NVMAP_MS=100 HWM_RESET="" CHECKS=1
  while [ $# -gt 0 ]; do
    case "$1" in
      -n) REPEATS=$2; shift 2 ;;
      --label) LABEL=$2; shift 2 ;;
      --image) IMAGE=$2; shift 2 ;;
      --interval-ms) INTERVAL_MS=$2; shift 2 ;;
      --nvmap-interval-ms) NVMAP_MS=$2; shift 2 ;;
      --hwm-reset) HWM_RESET=--hwm-reset; shift ;;
      --foreground) MODE=foreground; shift ;;
      --no-checks) CHECKS=0; shift ;;
      --) shift; break ;;
      *) die "unknown option $1 (see the header of run_eval.sh)" ;;
    esac
  done
  [ $# -gt 0 ] || die "no command given; usage: bash run_eval.sh [options] -- COMMAND [ARGS...]"
  [[ $REPEATS =~ ^[0-9]+$ ]] && [ "$REPEATS" -ge 1 ] || die "-n must be a positive integer"
  LABEL=${LABEL:-$(basename "$1")}
fi

checks() {
  [ -f /etc/nv_tegra_release ] || die "not a Jetson (/etc/nv_tegra_release missing); use --no-checks for a laptop dry run"
  L4T=$(head -n1 /etc/nv_tegra_release)
  [[ $L4T == "# R36"* ]] || die "expected JetPack 6 (L4T R36), found: $L4T"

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
  local gpu_devfreq gpu_min gpu_max cpu_min cpu_max
  gpu_devfreq=$(compgen -G "/sys/class/devfreq/17000000.g*" | head -n1 || true)
  [ -n "$gpu_devfreq" ] || die "GPU devfreq node not found under /sys/class/devfreq"
  gpu_min=$(cat "$gpu_devfreq/min_freq"); gpu_max=$(cat "$gpu_devfreq/max_freq")
  cpu_min=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)
  cpu_max=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq)
  if [ "$gpu_min" = "$gpu_max" ] || [ "$cpu_min" = "$cpu_max" ]; then
    die "clocks are locked (GPU $gpu_min-$gpu_max Hz, CPU $cpu_min-$cpu_max kHz); run 'sudo jetson_clocks --restore' or reboot"
  fi
  GPU_FREQ_RANGE="$((gpu_min / 1000000))-$((gpu_max / 1000000))MHz"
  log "Power mode 15W, GPU $GPU_FREQ_RANGE, CPU $((cpu_min / 1000))-$((cpu_max / 1000))MHz"
}

start_daemon() {
  local sudo_cmd=() extra=()
  [ "$CHECKS" = 1 ] && sudo_cmd=(sudo)
  [ -n "$HWM_RESET" ] && extra=(--hwm-reset)
  if [ -S "$SOCK" ] && "$BIN" mark --sock "$SOCK" mark probe_alive 2>/dev/null; then
    die "another pipemon daemon is already listening on $SOCK (stop it: bash run_eval.sh --stop)"
  fi
  # --detach returns once the socket is bound; the daemon runs in its own session (survives SSH drops).
  "${sudo_cmd[@]}" "$BIN" daemon --out "$RUN_DIR" --sock "$SOCK" --interval-ms "$INTERVAL_MS" \
    --nvmap-interval-ms "$NVMAP_MS" "${extra[@]}" --detach --pidfile "$RUN_DIR/daemon.pid" >/dev/null \
    || die "daemon failed to start; see $RUN_DIR/daemon.log"
  log "pipemon daemon started (socket $SOCK, $INTERVAL_MS ms sampling)"
}

wait_cool() {
  log "cooldown ${COOLDOWN_S} s"
  sleep "$COOLDOWN_S"
  local deadline=$((SECONDS + 300)) t
  while :; do
    t=$(gpu_temp)
    [ -z "$t" ] && return
    awk -v t="$t" -v m="$TEMP_START_MAX_C" 'BEGIN { exit !(t <= m) }' && return
    if [ $SECONDS -ge $deadline ]; then log "GPU still at ${t} C after 5 min; starting anyway"; return; fi
    log "GPU at ${t} C, waiting for <= ${TEMP_START_MAX_C} C"
    sleep 5
  done
}

worker() {
  status=1  # global: the EXIT trap reads it after this function returns
  trap 'echo "$status" > "$RUN_DIR/exit_code"' EXIT
  trap 'status=130; log "Stopped by signal"; exit' TERM INT
  echo $$ > "$RUN_DIR/worker.pid"
  export PIPEMON_SOCK=$SOCK
  log "Worker started (pid $$): $REPEATS x $(cat "$RUN_DIR/cmd.sh")"
  local i code failed=0 start
  for i in $(seq "$REPEATS"); do
    wait_cool
    echo
    log "========== [$i/$REPEATS] $LABEL | GPU $(t=$(gpu_temp); echo "${t:-n/a}") C =========="
    "$BIN" mark --sock "$SOCK" mark run_start "$i" "label=$LABEL" || true
    start=$SECONDS
    bash "$RUN_DIR/cmd.sh"
    code=$?
    "$BIN" mark --sock "$SOCK" mark run_end "$i" "exit=$code" || true
    log "run $i finished in $((SECONDS - start)) s with exit code $code"
    [ "$code" -eq 0 ] || failed=$((failed + 1))
  done

  local image_bytes=""
  if [ -n "$IMAGE" ]; then
    image_bytes=$(docker image inspect -f '{{.Size}}' "$IMAGE" 2>/dev/null || echo "")
    "$BIN" mark --sock "$SOCK" mark image_size "$IMAGE" "bytes=${image_bytes:-unknown}" || true
  fi
  "$BIN" mark --sock "$SOCK" shutdown || true
  for _ in $(seq 100); do [ -f "$RUN_DIR/daemon.pid" ] || break; sleep 0.1; done

  local mode_after git_sha
  mode_after=$( [ "$CHECKS" = 1 ] && power_mode || echo "unchecked")
  git_sha=$(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo unknown)
  git -C "$HERE" diff --quiet HEAD -- . 2>/dev/null || git_sha="$git_sha-dirty"
  cat > "$RUN_DIR/run_meta.json" <<EOF
{
  "stamp": "$STAMP", "hostname": "$(uname -n)", "label": "$LABEL", "repeats": $REPEATS,
  "failed_repeats": $failed, "l4t": "$L4T", "power_mode_before": "$MODE_BEFORE",
  "power_mode_after": "$mode_after", "gpu_freq_range": "$GPU_FREQ_RANGE",
  "image": "$IMAGE", "image_bytes": "$image_bytes", "interval_ms": $INTERVAL_MS,
  "nvmap_interval_ms": $NVMAP_MS, "hwm_reset": "${HWM_RESET:+1}", "git_sha": "$git_sha"
}
EOF
  [ "$CHECKS" = 0 ] || [ "$mode_after" = "15W" ] || log "WARNING: power mode changed during the run (now '$mode_after')"
  status=$(( failed > 0 ? 1 : 0 ))
  log "Done: $REPEATS repeats, $failed failed. Results: $RUN_DIR"
}

if [ "$MODE" = worker ]; then
  set +e
  worker
  exit
fi

# --- foreground part: checks, daemon, then hand over to the worker ----------------
L4T="laptop" GPU_FREQ_RANGE="" MODE_BEFORE="unchecked"
if [ "$CHECKS" = 1 ]; then
  checks
  MODE_BEFORE=15W
  SOCK=${PIPEMON_SOCK:-/run/pipemon/pipemon.sock}
  sudo -v || die "sudo is needed to run the daemon as root"
  if [[ " $* " == *" docker "* && "$*" == *"docker run"* && "$*" != *"/run/pipemon"* ]]; then
    log "WARNING: the docker run command does not mount /run/pipemon; the container cannot reach the daemon"
  fi
else
  SOCK=${PIPEMON_SOCK:-${XDG_RUNTIME_DIR:-/tmp}/pipemon/pipemon.sock}
fi
command -v make >/dev/null || die "make not found (sudo apt install build-essential)"
make -s -C "$HERE" >/dev/null || die "building pipemon failed (run: make -C $HERE)"

STAMP=$(date +%Y%m%d_%H%M%S)
RUN_DIR="$RESULTS_ROOT/$(uname -n)_$STAMP"
mkdir -p "$RUN_DIR"
ln -sfn "$RUN_DIR" "$LATEST"
printf '%q ' "$@" > "$RUN_DIR/cmd.sh"
echo >> "$RUN_DIR/cmd.sh"
start_daemon
export REPEATS LABEL IMAGE INTERVAL_MS NVMAP_MS HWM_RESET CHECKS SOCK STAMP RUN_DIR L4T GPU_FREQ_RANGE MODE_BEFORE

if [ "$MODE" = foreground ]; then
  set +e
  bash "$0" --worker 2>&1 | tee "$RUN_DIR/run.log"
  exit "${PIPESTATUS[0]}"
fi
setsid nohup bash "$0" --worker > "$RUN_DIR/run.log" 2>&1 < /dev/null &
for _ in $(seq 50); do [ -s "$RUN_DIR/worker.pid" ] && break; sleep 0.1; done
log "Running in the background; safe to disconnect. Reattach: bash run_eval.sh --attach"
follow "$RUN_DIR"
