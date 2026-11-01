#!/usr/bin/env bash
# Runs inside the container: one process per (input size, model, precision),
# appending to /results/results.csv, with a cooldown before each run and a
# [k/N] progress line with ETA. Settings come from the environment that run.sh
# passes in (see config.env).
set -uo pipefail
cd "$(dirname "$0")" || exit 1

CSV=/results/results.csv
MODELS=${MODELS:?} PRECISIONS=${PRECISIONS:?}
WARMUP=${WARMUP:-10} ITERS=${ITERS:-0} MIN_SECONDS=${MIN_SECONDS:-5}
COOLDOWN_S=${COOLDOWN_S:-20} TEMP_START_MAX_C=${TEMP_START_MAX_C:-55}
INPUT_SIZES=${INPUT_SIZES:-native} NUM_IMAGES=${NUM_IMAGES:-100}

ts() { date +%H:%M:%S; }
hms() { printf '%02d:%02d:%02d' $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }

echo "== preflight =="
python3 - <<'EOF' || exit 1
import sys, torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit("CUDA is not available inside the container (was it started with --runtime nvidia?)")
print("device", torch.cuda.get_device_name())
EOF
[ "${POWER_MODE:-}" = "15W" ] || { echo "POWER_MODE is '${POWER_MODE:-}', expected 15W"; exit 1; }

wait_cool() {
  echo "[$(ts)] cooldown ${COOLDOWN_S} s"
  sleep "$COOLDOWN_S"
  local deadline=$((SECONDS + 300)) t
  while :; do
    t=$(python3 sysfs_sampler.py)
    [ -z "$t" ] && return
    awk -v t="$t" -v m="$TEMP_START_MAX_C" 'BEGIN { exit !(t <= m) }' && return
    if [ $SECONDS -ge $deadline ]; then
      echo "[$(ts)] GPU still at ${t} C after 5 min; starting anyway"; return
    fi
    echo "[$(ts)] GPU at ${t} C, waiting for <= ${TEMP_START_MAX_C} C"
    sleep 5
  done
}

read -ra SIZES <<< "$INPUT_SIZES"; read -ra MS <<< "$MODELS"; read -ra PS <<< "$PRECISIONS"
TOTAL=$(( ${#SIZES[@]} * ${#MS[@]} * ${#PS[@]} ))
K=0 FAILED=0 START=$SECONDS
echo "[$(ts)] $TOTAL runs: ${#SIZES[@]} sizes x ${#MS[@]} models x ${#PS[@]} precisions, $NUM_IMAGES images each"

for hw in "${SIZES[@]}"; do
  for m in "${MS[@]}"; do
    for p in "${PS[@]}"; do
      wait_cool
      K=$((K + 1))
      elapsed=$((SECONDS - START))
      eta=$( [ $K -gt 1 ] && hms $((elapsed * (TOTAL - K + 1) / (K - 1))) || echo "--:--:--" )
      echo
      echo "========== [$K/$TOTAL] $m $p $hw | elapsed $(hms $elapsed) | ETA $eta | failed $FAILED | GPU $(python3 sysfs_sampler.py) C =========="
      rows_before=$( [ -f "$CSV" ] && wc -l < "$CSV" || echo 0 )
      python3 bench_encoders.py --model "$m" --precision "$p" --hw "$hw" --csv "$CSV" \
        --num-images "$NUM_IMAGES" --warmup "$WARMUP" --iters "$ITERS" --min-seconds "$MIN_SECONDS"
      code=$?
      rows_after=$( [ -f "$CSV" ] && wc -l < "$CSV" || echo 0 )
      if [ "$code" -ne 0 ]; then
        FAILED=$((FAILED + 1))
        echo "[$(ts)] FAILED: $m $p $hw (exit $code)"
        # Killed processes (e.g. by the OOM killer) and argument errors write no row themselves.
        if [ "$rows_after" -eq "$rows_before" ]; then
          python3 bench_encoders.py --model "$m" --precision "$p" --hw "$hw" --csv "$CSV" \
            --mark-failed "process exited with code $code"
        fi
      fi
    done
  done
done

echo
echo "[$(ts)] all $TOTAL runs finished in $(hms $((SECONDS - START))), $FAILED failed"
echo "== summary =="
python3 - "$CSV" <<'EOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
cols = [("model", 15), ("precision", 9), ("input_hw", 8), ("status", 6), ("mean_ms", 8), ("std_ms", 7),
        ("median_ms", 9), ("p99_ms", 8),
        ("peak_alloc_MB", 13), ("gpu_util_mean", 13), ("power_in_mean_mW", 16), ("energy_per_inf_mJ", 17)]
print(" ".join(f"{c:>{w}}" for c, w in cols))
for r in rows:
    print(" ".join(f"{r.get(c, ''):>{w}}" for c, w in cols))
EOF
[ "$FAILED" -eq 0 ]
