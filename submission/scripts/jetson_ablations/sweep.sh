#!/usr/bin/env bash
# Profile the solution under pipemon for several settings variants (one pipemon run each), plus one
# torch.profiler run. Runs on the workstation (pipemon --no-checks) or the Jetson (15 W check, root daemon).
#
#   SD_MAP=<map dir> SD_MODELS=<models dir> SD_PREPROCESS=<preprocess dir> \
#   ./sweep.sh DATASET_DIR OUT_DIR [IMAGES_PER_VARIANT]
#
# Environment:
#   PY        python with the solution's dependencies (default: python3)
#   PIPEMON   pipemon folder (default: ./pipemon next to this script, else ../../../pipemon)
#   VARIANTS  "name:KEY=VAL,KEY=VAL name2:..." (default: the list below)
#   TORCH_PROFILE_IMAGES  images profiled with torch.profiler in the extra run (default 3; 0 = skip)
#   BASE_SETS "KEY=VAL,..." applied before every variant's own settings (a variant's value wins). Default: the
#             MID-TERM pipeline (no centring, fp32 XoFTR, K = 8), so the existing variant lists, which set only
#             what they test, keep measuring against the mid-term baseline after the 7 Nov freeze made centring,
#             fp16 and K = 16 the settings.py defaults. BASE_SETS= (empty) runs on the frozen defaults.
# Results: OUT/runs/<variant>/ (profile_run.py), OUT/pipemon/<variant>/<host>_<stamp>/ (pipemon).
# Then on the workstation: python3 4-2_figure_1_timing_report.py OUT
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
data="${1:?dataset dir}"; out="${2:?output dir}"; n="${3:-20}"
PY="${PY:-python3}"
if [ -z "${PIPEMON:-}" ]; then
  if [ -x "$here/pipemon/run_eval.sh" ] || [ -f "$here/pipemon/run_eval.sh" ]; then PIPEMON="$here/pipemon"; else PIPEMON="$here/../../../pipemon"; fi
fi
: "${SD_MAP:?set SD_MAP}" "${SD_MODELS:?set SD_MODELS}" "${SD_PREPROCESS:?set SD_PREPROCESS}"
export SD_MAP SD_MODELS SD_PREPROCESS PYTHONDONTWRITEBYTECODE=1
# fail fast on a wrong interpreter or path, instead of N failed pipemon runs
command -v "$PY" >/dev/null || { echo "ERROR: PY=$PY is not an executable" >&2; exit 1; }
"$PY" -c "import torch, transformers, rasterio, cv2" || { echo "ERROR: $PY lacks the solution's dependencies" >&2; exit 1; }
for d in "$SD_MAP" "$SD_MODELS" "$SD_PREPROCESS" "$data"; do [ -d "$d" ] || { echo "ERROR: no folder $d" >&2; exit 1; }; done
[ -f "$SD_PREPROCESS/index.json" ] || { echo "ERROR: $SD_PREPROCESS has no index.json (run code/preprocess)" >&2; exit 1; }
VARIANTS="${VARIANTS:-k1:TOP_K=1 k2:TOP_K=2 k4:TOP_K=4 k8:TOP_K=8 k12:TOP_K=12 k16:TOP_K=16 \
k8_strong60:TOP_K=8,STRONG_INLIERS=60 k8_up1.0:TOP_K=8,MATCH_UPSAMPLE=1.0 k8_long640:TOP_K=8,MATCH_LONG_SIDE=640}"
checks=()
[ -f /etc/nv_tegra_release ] || checks=(--no-checks)
if [ -f /etc/nv_tegra_release ] && [ -n "${PIPEMON_NOROOT:-}" ]; then
  # Jetson without sudo: pipemon's daemon runs unprivileged (everything but nvmap GPU memory), so do its
  # power/clock checks here: 15 W mode and no clock locking (jetson_clocks pins min = max).
  mode="$(nvpmodel -q 2>/dev/null | sed -nE 's/^NV Power Mode: *//p')"
  [ "$mode" = 15W ] || { echo "ERROR: power mode is '$mode', not 15W" >&2; exit 1; }
  g="$(compgen -G '/sys/class/devfreq/17000000.g*' | head -n1)"
  [ "$(cat "$g/min_freq")" != "$(cat "$g/max_freq")" ] && \
    [ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)" != "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq)" ] \
    || { echo "ERROR: clocks are locked (jetson_clocks); restore them first" >&2; exit 1; }
  checks=(--no-checks)
  echo "Jetson, unprivileged pipemon: 15W, clocks not locked (checked here); nvmap GPU memory unavailable"
fi
export COOLDOWN_S="${COOLDOWN_S:-5}"
BASE_SETS="${BASE_SETS-CENTRE_DESCRIPTORS=false,XOFTR_BACKEND=torch,TOP_K=8}"
mkdir -p "$out"
echo "dataset $data | $n images per variant | pipemon $PIPEMON | ${checks[*]:-Jetson checks on} | base: ${BASE_SETS:-frozen settings.py defaults}" | tee "$out/sweep.log"

run_variant() {  # name, comma-separated overrides, extra args...
  local name=$1 sets=$2; shift 2
  local args=()
  IFS=, read -ra kv <<< "${BASE_SETS:+$BASE_SETS,}$sets"
  for x in "${kv[@]}"; do [ -n "$x" ] && args+=(--set "$x"); done
  echo "=== $name ($sets)" | tee -a "$out/sweep.log"
  PIPEMON_RESULTS="$out/pipemon/$name" bash "$PIPEMON/run_eval.sh" -n 1 --label "$name" --foreground "${checks[@]}" -- \
    "$PY" "$here/profile_run.py" --dataset "$data" --out "$out/runs/$name" --variant "$name" --limit "$n" \
    "${args[@]}" "$@" 2>&1 | grep --line-buffered -vE "Warning|warn\(|meshgrid" | tee -a "$out/sweep.log" || true
  # run_eval.sh --foreground exits 0 even when its repeat failed: judge by the results file instead
  if [ ! -s "$out/runs/$name/per_image.csv" ]; then
    echo "!!! $name FAILED: no $out/runs/$name/per_image.csv" | tee -a "$out/sweep.log"
    return 1
  fi
}

failed=()
for v in $VARIANTS; do
  run_variant "${v%%:*}" "${v#*:}" || failed+=("${v%%:*}")
done
tp="${TORCH_PROFILE_IMAGES:-3}"
if [ "$tp" -gt 0 ]; then
  run_variant k8_torchprof "TOP_K=8" --torch-profile "$tp" --limit $((tp + 2)) || failed+=(k8_torchprof)
fi
if [ ${#failed[@]} -gt 0 ]; then
  echo "SWEEP_FAILED variants: ${failed[*]} (see their pipemon run.log)" | tee -a "$out/sweep.log"
  exit 1
fi
echo "SWEEP_DONE $out" | tee -a "$out/sweep.log"
