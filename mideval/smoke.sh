#!/usr/bin/env bash
# Quick check of ~/mideval on the Jetson Orin (about 10 minutes):   bash smoke.sh
#
#   1. unit tests
#   2. every model: sha256 + offline load (CPU)
#   3. the frozen submission in the real container (organisers' harness), 5 held-out frames
#   4. the threshold T inside the container: 6 frames at T = 40, then at T = 29 via code/overrides.json,
#      and the replay of the T = 40 run at T = 29 must give the same points
#   5. the native profiling chain (per-stage timing), 3 frames
#
# Needs: 15 W mode, clocks not locked, no other job on the GPU (it waits). Writes only to ~/mideval/runs/.
set -uo pipefail
M="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
S="$M/submission"; PY="$M/.venv/bin/python"; K="$M/team_kit"; IMAGE="${IMAGE:-team0000:mid1}"
MAP="$(readlink -f "$M/refdata/small_sat_area")"
O="$M/runs/smoke_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$O"
exec > >(tee -a "$O/smoke.log") 2>&1
pass=(); fail=(); warn=()
ok() { pass+=("$1"); echo "PASS  $1"; }
bad() { fail+=("$1"); echo "FAIL  $1"; }
note() { warn+=("$1"); echo "WARN  $1"; }
step() { echo; echo "[$(date +%T)] == $*"; }
points() { "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["total_points"])' "$1/score.json" 2>/dev/null || echo none; }

step "0. Jetson state"
busy() { ps -eo pid=,comm=,args= | awk '$2 ~ /^(python[0-9.]*|bash)$/' \
  | grep -E 'harness/evaluate\.py|code/run serve|profile_run\.py' | grep -v -e "$$" -e 'bash -c ' || true; }
while [ -n "$(busy)" ]; do echo "GPU busy, waiting: $(busy | head -n1 | cut -c1-120)"; sleep 60; done
mode="$(nvpmodel -q 2>/dev/null | sed -nE 's/^NV Power Mode: *//p')"
[ "$mode" = 15W ] || { echo "power mode is '$mode', not 15W: stop"; exit 1; }
g="$(compgen -G '/sys/class/devfreq/17000000.g*' | head -n1)"
[ "$(cat "$g/min_freq")" != "$(cat "$g/max_freq")" ] || { echo "GPU clocks are locked (jetson_clocks): stop"; exit 1; }
echo "15W, clocks not locked, GPU free; image $IMAGE; output $O"

step "1. unit tests"
( cd "$S" && PYTHONPATH="$M/pylib" SD_TEST_MAP="$MAP" SD_TEST_PRE="$S/preprocess" CUDA_VISIBLE_DEVICES= \
    "$PY" -m pytest -q -p no:cacheprovider tests ) && ok "unit tests" || bad "unit tests"

step "2. models: sha256 + offline load (CPU, a few minutes)"
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= "$PY" "$S/tools/check_models.py" "$S/models" && ok "models" || bad "models"

H() { "$PY" "$K/harness/evaluate.py" --image "$IMAGE" --models "$S/models" --map "$MAP" --preprocess "$S/preprocess" "$@"; }
step "3. container: frozen submission, 5 held-out frames (expected: 1 answered, 10 points)"
if H --code "$S/code" --dataset "$S/runs/smoke5" --out "$O/serve5"; then
  ok "container serve"; p="$(points "$O/serve5")"; [ "$p" = 10 ] || note "5-frame points $p (8 Nov: 10)"
else bad "container serve"; fi

step "4. container: threshold T on 6 chosen frames (expected: T = 40 -> 20 points, T = 29 -> 56 points)"
H --code "$S/code" --dataset "$S/runs/t_test" --out "$O/T40" && ok "container T = 40" || bad "container T = 40"
rm -rf "$O/code_T29"; cp -a "$S/code" "$O/code_T29"; echo '{"MIN_INLIERS": 29}' > "$O/code_T29/overrides.json"
H --code "$O/code_T29" --dataset "$S/runs/t_test" --out "$O/T29" && ok "container T = 29 (overrides.json)" || bad "container T = 29"
p40="$(points "$O/T40")"; p29="$(points "$O/T29")"
r29="$("$PY" "$S/scripts/4-4_table_9_threshold_repro.py" "$O/T40" --T 40,29 --out "$O/T40/replay" 2>/dev/null \
      | sed -nE 's/^\| 29 \|( [^|]*\|){6} ([-0-9]+) .*/\2/p')"
echo "T = 40: $p40 points | T = 29 live: $p29 | T = 29 replayed from the T = 40 run: $r29"
[ -n "$r29" ] && [ "$r29" = "$p29" ] && ok "threshold replay matches the live T = 29 run" || bad "threshold replay vs live T = 29"
[ "$p40" = 20 ] && [ "$p29" = 56 ] || note "T-test points $p40 / $p29 (8 Nov: 20 / 56)"
rm -rf "$O/code_T29"

step "5. native profiling chain, 3 frames"
( cd "$S/scripts/jetson_ablations" && SD_MAP="$MAP" SD_MODELS="$S/models" SD_PREPROCESS="$S/preprocess" PYTHONDONTWRITEBYTECODE=1 \
    "$PY" profile_run.py --dataset "$S/runs/smoke5" --out "$O/profile" --variant frozen --limit 3 --gpu-sampler off ) \
  2>&1 | grep -vE "Warning|warn\(|meshgrid" | tail -5
[ -s "$O/profile/per_image.csv" ] && ok "native profiling" || bad "native profiling"

echo; echo "================ SMOKE SUMMARY ($O) ================"
for x in "${pass[@]}"; do echo "PASS  $x"; done
for x in "${warn[@]}"; do echo "WARN  $x"; done
for x in "${fail[@]}"; do echo "FAIL  $x"; done
[ ${#fail[@]} -eq 0 ] && echo "SMOKE OK" || { echo "SMOKE FAILED (${#fail[@]})"; exit 1; }
