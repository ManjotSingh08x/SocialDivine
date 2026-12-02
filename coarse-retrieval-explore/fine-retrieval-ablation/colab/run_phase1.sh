#!/usr/bin/env bash
# Colab side, GPU runtime. Phase 1 of the ablation, in order, every step resumable (rerun the script after a runtime
# death; finished frames are skipped). Logs: results/logs/ (on Drive). Tune split only: nothing here touches test.
#   nohup bash colab/run_phase1.sh > /content/drive/MyDrive/socialdivine/logs/phase1.log 2>&1 &
#
#   1. A0 parity vs the laptop margin caches (5 tune frames, m0.50)             ~1 min
#   2. T3 easy pairs, 50 each: selfwarp (+ degraded), drone<->drone, satsat      ~10 min
#   3. A0 on all 180 tune frames at m0.50 and the frozen margin (the reference)  ~10 min
#   4. T1 (SP + MNN), T2 (SP + SuperGlue), T2b_* (LightGlue weights / config)    ~1-1.5 h
set -uo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
abl="$(dirname "$here")"
source "$here/env.sh"
cd "$abl"
step() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }

step "1. parity"
python3 ablate.py parity --frames 5

step "2. easy pairs"
INNERS=minimalg2048,splg2048,sp_mnn,sp_superglue
for kind in selfwarp drone satsat; do       # each set is written whole at the end; skip sets already on Drive
  [ -f "results/easy_pairs/$kind.csv" ] || python3 easy_pairs.py --pairs "$kind" --n 50 --inners "$INNERS"
done

step "3. A0 reference, all tune frames"
python3 ablate.py run --split tune --arms A0 --margins m0.50,frozen

step "4. core arms"
python3 ablate.py run --split tune --arms T1,T2,T2b_official,T2b_noadapt,T2b_filter,T2b_fp32 --margins m0.50,frozen

step "5. tune report"
python3 ablate.py report --split tune
step "phase 1 done"
