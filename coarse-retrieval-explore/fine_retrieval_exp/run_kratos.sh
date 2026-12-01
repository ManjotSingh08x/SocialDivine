#!/usr/bin/env bash
# Whole fine_retrieval_exp pipeline on kratos, as resumable steps (rerun a step after a kill: training resumes from
# last.pt, matching from the per-frame caches, select/test refuse to redo frozen work).
#
#   bash coarse-retrieval-explore/fine_retrieval_exp/run_kratos.sh setup sites gate0 train gate1 tune select test
#   tmux new-session -d -s fre "bash coarse-retrieval-explore/fine_retrieval_exp/run_kratos.sh all; exec bash"
#
# Env: PY (default <repo>/.venv/bin/python), GPU (CUDA_VISIBLE_DEVICES, default 0), DESC_STEPS / LG_STEPS,
#      MARGINS (default m0.20_g0.50,m0.10_g0.50: the DISK / ALIKED regrid winners), MODES (default "adapter";
#      add "full" for the full-network stage-1 variant), BUFFER_M (min distance between any training render and any
#      query footprint, default 1000).
# Frames: 100 val (all tuning / selection; ablate's "tune") / 400 test (scored once; ablate's "test"), splits/*.txt.
set -euo pipefail
FRE=$(cd "$(dirname "$0")" && pwd)
CRE=$(dirname "$FRE")
ROOT=$(dirname "$CRE")
PY=${PY:-$ROOT/.venv/bin/python}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
DESC_STEPS=${DESC_STEPS:-20000}
LG_STEPS=${LG_STEPS:-20000}
MARGINS=${MARGINS:-m0.20_g0.50,m0.10_g0.50}
MODES=${MODES:-adapter}
BUFFER_M=${BUFFER_M:-1000}
LOGS=$FRE/results/logs
mkdir -p "$LOGS"
cd "$FRE"

say() { echo "$(date '+%F %T') [fre] $*" | tee -a "$LOGS/run_kratos.log"; }
step_done() { [ -f "$LOGS/$1.done" ]; }
mark() { touch "$LOGS/$1.done"; say "step $1 done"; }

arms_trained() {
  local a="M_sift_lg M_disk_lg M_aliked_lg"
  for m in $MODES; do
    local suf=""; [ "$m" = full ] && suf="_full"
    a+=" M_disk$suf M_aliked$suf"
  done
  echo $a
}

for STEP in "$@"; do
  [ "$STEP" = all ] && set -- setup sites gate0 train gate1 tune select test && break
done

for STEP in "$@"; do
  case $STEP in
  setup)
    say "setup: lightglue + weights into the torch hub cache"
    "$PY" -m pip install -q "lightglue @ git+https://github.com/cvg/LightGlue.git" kornia pytest
    "$PY" - <<'EOF'
import lightglue as L
for f, E in (("disk", L.DISK), ("aliked", L.ALIKED), ("sift", L.SIFT)):
    E(max_num_keypoints=16); L.LightGlue(features=f)
print("weights cached")
EOF
    "$PY" -m pytest "$FRE/tests" -q -p no:cacheprovider
    mark setup ;;
  sites)   # 100/400 split (once, tracked), exclusion zone, camera model from val metadata, verification draw
    step_done sites && { say "sites: done"; continue; }
    "$PY" train.py sites --buffer-m "$BUFFER_M" --check 300 2>&1 | tee -a "$LOGS/sites.log"
    mark sites ;;
  gate0)   # baselines before any training: official extractors, true-tile funnel + synthetic gate
    for f in disk aliked; do
      "$PY" train.py valdesc --extractor $f 2>&1 | tail -1 | tee -a "$LOGS/gate0_synthetic.jsonl"
    done
    "$PY" exp.py gate --arms F_disk,F_aliked,F_sift --margin "${MARGINS%%,*}" 2>&1 | tee -a "$LOGS/gate0.log"
    mark gate0 ;;
  train)
    for m in $MODES; do
      for f in disk aliked; do
        say "stage 1: $f $m"
        "$PY" train.py desc --feature $f --mode $m --steps "$DESC_STEPS" 2>&1 | tee -a "$LOGS/desc_${f}_${m}.log"
      done
    done
    for f in sift disk aliked; do     # stage 2 on the official descriptors (= the MINIMA recipe; SIFT's only stage)
      say "stage 2: $f official descriptors"
      "$PY" train.py lg --feature $f --extractor official --steps "$LG_STEPS" 2>&1 | tee -a "$LOGS/lg_${f}_official.log"
    done
    for m in $MODES; do
      for f in disk aliked; do
        say "stage 2: $f on desc_${f}_${m}"
        "$PY" train.py lg --feature $f --extractor "runs/desc_${f}_${m}/best.pt" --steps "$LG_STEPS" \
          2>&1 | tee -a "$LOGS/lg_${f}_desc_${f}_${m}.log"
      done
    done
    mark train ;;
  gate1)   # FIXES.md 9.2 step 4: trained descriptors must beat the official ones on the true tile before full runs
    arms=$(arms_trained | tr ' ' ',')
    "$PY" exp.py gate --arms "F_disk,F_aliked,F_sift,$arms" --margin "${MARGINS%%,*}" 2>&1 | tee -a "$LOGS/gate1.log"
    mark gate1 ;;
  tune)
    "$PY" exp.py run --split tune --arms A0 --margins "$MARGINS,m0.05_g0.50" 2>&1 | tee -a "$LOGS/tune.log"
    for a in F_disk F_aliked F_sift $(arms_trained); do
      "$PY" exp.py run --split tune --arms $a --margins "$MARGINS" 2>&1 | tee -a "$LOGS/tune.log"
    done
    "$PY" exp.py report --split tune 2>&1 | tee -a "$LOGS/tune.log"
    mark tune ;;
  select)
    for mg in ${MARGINS//,/ } m0.05_g0.50; do
      [ -f "$FRE/frozen/ablate_A0_${mg}.json" ] || "$PY" exp.py select --arm A0 --margin $mg
    done
    for a in F_disk F_aliked F_sift $(arms_trained); do
      for mg in ${MARGINS//,/ }; do
        [ -f "$FRE/frozen/ablate_${a}_${mg}.json" ] || "$PY" exp.py select --arm $a --margin $mg 2>&1 | tee -a "$LOGS/select.log"
      done
    done
    mark select ;;
  test)    # once per frozen (arm, margin); test refuses to overwrite
    for a in F_disk F_aliked F_sift $(arms_trained); do
      for mg in ${MARGINS//,/ }; do
        [ -f "$FRE/results/test_${a}_${mg}.csv" ] || "$PY" exp.py test --arm $a --margin $mg 2>&1 | tee -a "$LOGS/test.log"
      done
    done
    mark test ;;
  *) echo "unknown step $STEP" >&2; exit 2 ;;
  esac
done
