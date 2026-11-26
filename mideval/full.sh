#!/usr/bin/env bash
# Full test of the frozen submission on the Jetson Orin (about 3 hours):   bash full.sh
#
#   1. code/preprocess in the real container into a fresh folder (about 14 min); its tiles, tokens and
#      satellite means must be bit-identical to the shipped submission/preprocess
#   2. the organisers' harness on the 440 held-out frames (offset priors), frozen settings (T = 40; about 2.3 h)
#   3. the harness on the 60 tuning frames (about 20 min)
#   4. the threshold analysis from those runs: points at T = 40 / 30 / 29, 2-fold CV over 20 splits, and T chosen
#      on the 60 tuning frames, scored on the 440 (scripts/4-4_table_9_threshold_repro.py)
#
# Needs: 15 W mode, clocks not locked, no other job on the GPU (it waits). Writes only to ~/mideval/runs/.
# The report's numbers to compare with: see README.md, "The threshold T".
set -uo pipefail
M="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
S="$M/submission"; PY="$M/.venv/bin/python"; K="$M/team_kit"; IMAGE="${IMAGE:-team0000:mid1}"
MAP="$(readlink -f "$M/refdata/small_sat_area")"
O="$M/runs/full_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$O"
exec > >(tee -a "$O/full.log") 2>&1
fail=()
step() { echo; echo "[$(date +%T)] == $*"; }

step "0. Jetson state"
busy() { ps -eo pid=,comm=,args= | awk '$2 ~ /^(python[0-9.]*|bash)$/' \
  | grep -E 'harness/evaluate\.py|code/run serve|profile_run\.py' | grep -v -e "$$" -e 'bash -c ' || true; }
while [ -n "$(busy)" ]; do echo "GPU busy, waiting: $(busy | head -n1 | cut -c1-120)"; sleep 60; done
mode="$(nvpmodel -q 2>/dev/null | sed -nE 's/^NV Power Mode: *//p')"
[ "$mode" = 15W ] || { echo "power mode is '$mode', not 15W: stop"; exit 1; }
g="$(compgen -G '/sys/class/devfreq/17000000.g*' | head -n1)"
[ "$(cat "$g/min_freq")" != "$(cat "$g/max_freq")" ] || { echo "GPU clocks are locked (jetson_clocks): stop"; exit 1; }
[ -e "$S/code/overrides.json" ] && echo "NOTE: submission/code/overrides.json is present (T is not the frozen 40)"
echo "15W, clocks not locked, GPU free; image $IMAGE; output $O"
H() { "$PY" "$K/harness/evaluate.py" --image "$IMAGE" --code "$S/code" --models "$S/models" --map "$MAP" "$@"; }

step "1. preprocessing in the container (about 14 min)"
mkdir -p "$O/preprocess_check"
if H --preprocess "$O/preprocess_check" --run-preprocess --dataset "$S/runs/smoke5" --limit 1 --out "$O/preprocess_run"; then
  "$PY" - "$O/preprocess_check" "$S/preprocess" <<'PYEOF' || fail+=("preprocess differs from the shipped one")
import sys, numpy as np
a, b = sys.argv[1], sys.argv[2]
same = {f: np.array_equal(np.load(f"{a}/{f}"), np.load(f"{b}/{f}")) for f in ("tiles.npy", "tokens.npy")}
sa, sb = np.load(f"{a}/sat_means.npz"), np.load(f"{b}/sat_means.npz")
same["sat_means.npz"] = np.array_equal(sa["levels"], sb["levels"]) and np.array_equal(sa["means"], sb["means"])
print("bit-identical to the shipped preprocess/:", same)
sys.exit(0 if all(same.values()) else 1)
PYEOF
else fail+=("preprocessing run"); fi
# the container wrote these files as root: remove them through the same image
docker run --rm --network none -v "$O/preprocess_check:/p" --entrypoint sh "$IMAGE" -c 'rm -rf /p/* /p/.[!.]*' 2>/dev/null
rmdir "$O/preprocess_check" 2>/dev/null

step "2. harness: 440 held-out frames (about 2.3 h)"
H --preprocess "$S/preprocess" --dataset "$S/runs/devset_heldout" --out "$O/heldout440" || fail+=("held-out run")

step "3. harness: 60 tuning frames (about 20 min)"
H --preprocess "$S/preprocess" --dataset "$S/runs/devset_tune60" --out "$O/tune60" || fail+=("tuning run")

step "4. threshold analysis"
"$PY" "$S/scripts/4-4_table_9_threshold_repro.py" "$O/heldout440" --T 40,30,29 --tune "$O/tune60" --out "$O/threshold" \
  || fail+=("threshold analysis")

echo; echo "================ FULL TEST SUMMARY ($O) ================"
[ -f "$O/heldout440/score.json" ] && "$PY" -c 'import json,sys; s=json.load(open(sys.argv[1])); print("440 held-out, T = 40:", s["total_points"], "points, accuracy", s["accuracy"], "final", s.get("final_score_60"), "/ 60")' "$O/heldout440/score.json"
[ -f "$O/threshold/threshold.md" ] && sed -n '1,40p' "$O/threshold/threshold.md"
[ ${#fail[@]} -eq 0 ] && echo "FULL TEST OK" || { printf 'FAIL  %s\n' "${fail[@]}"; exit 1; }
