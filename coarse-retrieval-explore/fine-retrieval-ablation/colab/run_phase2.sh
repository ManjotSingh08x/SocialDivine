#!/usr/bin/env bash
# Colab side, GPU runtime, after run_phase1.sh. Every step resumable: rerun after a runtime death (finished frames,
# frozen choices and written test files are skipped). Logs: results/logs/ and logs/phase2.log on Drive.
#   nohup bash colab/run_phase2.sh > /content/drive/MyDrive/socialdivine/logs/phase2.log 2>&1 &
#
#   1. remaining arms on the 180 tune frames, 3 lanes in parallel (rendering is CPU-bound; the GPU has room):
#        lane A  T7_disk, T7_aliked, T7_sift        lane B  T5_px, T5_method, T9_pre        lane C  T6_up, T8_xoftr
#   2. selection on tune: A0 first (its threshold is the 'production_tuned' reference), then every arm,
#      at m0.50 and at the frozen margin -> frozen/ablate_<arm>_<margin>.json (arm_default / safe / best)
#   3. margin regrid: the margin grid (11 crops) on tune for the 2 arms with the best frozen tune points
#   4. test, once per (arm, margin): A0 first (shared production reference caches), then all arms in 3 lanes
#   5. reports: tune protocol + funnel, test summary (results/test_summary.csv)
set -uo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
abl="$(dirname "$here")"
source "$here/env.sh"
cd "$abl"
step() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }
pip install -q -r "$here/requirements-colab.txt"          # lightglue (T7), loguru (XoFTR): idempotent
export TORCH_HOME="$abl/weights/torch"                   # lightglue weights cached on Drive (also set by bootstrap)
DRIVE="${DRIVE_ROOT:-/content/drive/MyDrive/socialdivine}"
REPO="$(cd "$abl/../.." && pwd)"
CKPT="$REPO/refdata/jetson_models/xoftr/weights_xoftr_640.ckpt"
[ -f "$CKPT" ] || tar -C "$REPO" -xf "$DRIVE/data/xoftr.tar"          # T8 (also done by bootstrap)
echo "6e7f24e553f76746ef49061bf44c7d11252e56057470d1421bcd4e6506af3a67  $CKPT" | sha256sum -c - || exit 1
FROZEN_M=$(python3 -c "import ablate as A; print(next(iter(A.margins(['frozen']))))")
MARGINS="m0.50 $FROZEN_M"
echo "margins: $MARGINS"

step "1. remaining arms on tune (3 lanes)"
python3 ablate.py run --split tune --arms T7_disk,T7_aliked,T7_sift --margins m0.50,frozen > /dev/null 2>&1 &
python3 ablate.py run --split tune --arms T5_px,T5_method,T9_pre --margins m0.50,frozen > /dev/null 2>&1 &
python3 ablate.py run --split tune --arms T6_up,T8_xoftr --margins m0.50,frozen > /dev/null 2>&1 &
wait
echo "lanes done (per-lane logs in results/logs/run_tune_*.log)"
# a second pass picks up any frame a lane logged as FAILED (e.g. a transient CUDA error)
python3 ablate.py run --split tune --arms A0,T1,T2,T2b_official,T2b_noadapt,T2b_filter,T2b_fp32 --margins m0.50,frozen
python3 ablate.py run --split tune --arms T5_px,T5_method,T6_up,T9_pre,T7_disk,T7_aliked,T7_sift,T8_xoftr --margins m0.50,frozen

step "2. selection on tune"
ARMS=$(python3 -c "import ablate as A; print(' '.join(a for a in A.ARMS if a != 'A0'))")
for m in $MARGINS; do
  [ -f "frozen/ablate_A0_$m.json" ] || python3 ablate.py select --arm A0 --margin "$m"
  for a in $ARMS; do [ -f "frozen/ablate_${a}_$m.json" ] || python3 ablate.py select --arm "$a" --margin "$m"; done
done

step "3. margin regrid for the top 2 arms (tune)"
python3 ablate.py regrid --top 2 --margin m0.50

step "4. test once per arm and margin"
for m in $MARGINS; do [ -f "results/test_A0_$m.csv" ] || python3 ablate.py test --arm A0 --margin "$m"; done
lane() {   # <arms...>: each arm at each margin, skipping written results
  for a in "$@"; do for m in $MARGINS; do
    [ -f "results/test_${a}_$m.csv" ] || [ ! -f "frozen/ablate_${a}_$m.json" ] || python3 ablate.py test --arm "$a" --margin "$m"
  done; done
}
lane T1 T2b_official T2b_fp32 T5_px T6_up T7_sift > /dev/null 2>&1 &
lane T2 T2b_noadapt T5_method T9_pre T7_disk > /dev/null 2>&1 &
lane T2b_filter T7_aliked T8_xoftr > /dev/null 2>&1 &
wait

step "5. reports"
python3 ablate.py report --split tune
python3 - <<'EOF'
import glob, os, pandas as pd
rows = []
for p in sorted(glob.glob("results/test_*_m*.csv")):
    if p.endswith("_frames.csv"):
        continue
    arm, margin = os.path.basename(p)[5:-4].rsplit("_m", 1)
    d = pd.read_csv(p)
    d = d[(d.rule == "first_accepted") & (d.k == 32)].groupby("variant").mean_points.mean()
    rows.append({"arm": arm, "margin": "m" + margin, **d.round(3).to_dict()})
t = pd.DataFrame(rows)
if len(t) and {"best", "production_tuned"} <= set(t.columns):
    t["swap_effect"] = (t["best"] - t["production_tuned"]).round(3)
t.to_csv("results/test_summary.csv", index=False)
print(t.to_string(index=False))
EOF
step "phase 2 done"
