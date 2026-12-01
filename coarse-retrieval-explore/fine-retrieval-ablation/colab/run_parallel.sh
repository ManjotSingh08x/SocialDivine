#!/usr/bin/env bash
# Colab side, GPU runtime. The whole ablation (phase 1 + phase 2) as a pool of small, independent jobs run WORKERS at a
# time, each capped at THREADS CPU threads. One uncapped process spins on all cores (measured on the L4: 1150 % CPU at
# 3.3 s/frame; capped at 3 threads, 250 % at 3.8 s/frame), so many capped jobs beat one big one by ~4x.
# Every job resumes (finished frames, frozen choices and test files are skipped), so this script can be rerun at any
# time, also after a runtime death (resume.sh calls it). Overview log: logs/parallel.log; per job: results/logs/.
#   WORKERS=5 THREADS=2 nohup bash colab/run_parallel.sh > /content/drive/MyDrive/socialdivine/logs/parallel.log 2>&1 &
#
#   1. parity + easy pairs (missing sets) + every (arm, margin, setting) on the 180 tune frames, biggest jobs first
#   2. sweep: the same jobs again once every tune process (also ones started outside this script) has finished;
#      only frames still missing run (e.g. a frame a job logged as FAILED)
#   3. selection on tune for every (arm, margin)
#   4. margin regrid: the 11 crops on tune for the 2 arms with the best frozen tune points, one job per (arm, crop)
#   5. test, once: A0 at both margins first (shared production reference), then every (arm, margin)
#   6. reports: tune protocol + funnel, results/test_summary.csv
set -uo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
abl="$(dirname "$here")"
source "$here/env.sh"
cd "$abl"
WORKERS="${WORKERS:-5}"
THREADS="${THREADS:-2}"
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS NUMEXPR_NUM_THREADS=$THREADS
export TORCH_HOME="$abl/weights/torch"
DRIVE="${DRIVE_ROOT:-/content/drive/MyDrive/socialdivine}"
REPO="$(cd "$abl/../.." && pwd)"
step() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }
pool() {   # run the job lines on stdin, WORKERS at a time; each line is one shell command
  xargs -P "$WORKERS" -I{} bash -c '{} > /dev/null 2>&1 || echo "job failed (exit $?): {}"'
}
wait_tune() {   # until no tune run of ablate.py is alive on this VM (including ones started by hand / phase scripts)
  while pgrep -f "ablate.py run --split tune" > /dev/null; do sleep 30; done
}

pip install -q -r "$here/requirements-colab.txt"
CKPT="$REPO/refdata/jetson_models/xoftr/weights_xoftr_640.ckpt"
[ -f "$CKPT" ] || tar -C "$REPO" -xf "$DRIVE/data/xoftr.tar"
echo "6e7f24e553f76746ef49061bf44c7d11252e56057470d1421bcd4e6506af3a67  $CKPT" | sha256sum -c - || exit 1
FROZEN_M=$(python3 -c "import ablate as A; print(next(iter(A.margins(['frozen']))))")
MARGINS="m0.50 $FROZEN_M"
echo "workers $WORKERS x $THREADS threads; margins: $MARGINS"

# job list: one line per (arm, margin, setting), heavy arms first so the pool ends evenly
tune_jobs() {
  python3 - "$MARGINS" <<'EOF'
import sys, ablate as A
margins = sys.argv[1].split()
heavy = {"T2": 0, "T8_xoftr": 1, "T6_up": 2, "T7_aliked": 3, "T7_disk": 4}
arms = sorted(A.ARMS, key=lambda a: heavy.get(a, 99))
for a in arms:
    for m in margins:
        for s in range(len(A.ARMS[a][1])):
            print(f"python3 ablate.py run --split tune --arms {a} --margins {m} --settings {s}")
EOF
}

step "1. parity, easy pairs, all tune jobs ($WORKERS in parallel)"
{
  echo "python3 ablate.py parity --frames 5"
  for kind in selfwarp drone satsat; do
    [ -f "results/easy_pairs/$kind.csv" ] || echo "python3 easy_pairs.py --pairs $kind --n 50 --inners minimalg2048,splg2048,sp_mnn,sp_superglue"
  done
  tune_jobs
} | pool

step "2. sweep (after every tune process has finished)"
wait_tune
tune_jobs | pool

step "3. selection on tune"
{
  for m in $MARGINS; do
    for a in $(python3 -c "import ablate as A; print(' '.join(A.ARMS))"); do
      [ -f "frozen/ablate_${a}_$m.json" ] || echo "python3 ablate.py select --arm $a --margin $m"
    done
  done
} | pool
ls frozen | sed 's/^/   /'

step "4. margin regrid for the top 2 arms"
python3 - <<'EOF' | pool
import ablate as A, margin_sweep as MS, os
scored = []
for arm in A.ARMS:
    if arm != "A0" and os.path.exists(A.frozen_path(arm, "m0.50")):
        fz, _ = A.load_frozen(arm, "m0.50")
        b = fz["variants"]["best"]
        scored.append((fz["tune_points"][b["cfg"]], arm, b["setting"]))
for _, arm, s in sorted(scored, reverse=True)[:2]:
    for cfg in MS.CONFIGS:
        print(f"python3 ablate.py run --split tune --arms {arm} --margins {cfg} --settings {s}")
EOF

step "5. test, once per (arm, margin)"
for m in $MARGINS; do [ -f "results/test_A0_$m.csv" ] || echo "python3 ablate.py test --arm A0 --margin $m"; done | pool
{
  for m in $MARGINS; do
    for a in $(python3 -c "import ablate as A; print(' '.join(a for a in A.ARMS if a != 'A0'))"); do
      [ -f "results/test_${a}_$m.csv" ] || [ ! -f "frozen/ablate_${a}_$m.json" ] || echo "python3 ablate.py test --arm $a --margin $m"
    done
  done
} | pool

step "6. reports"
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
step "all done"
