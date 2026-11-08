#!/bin/bash
# E10 oracle sweep (jetson:~/sd_test/sweep.sh, first run on 20 frames) repeated on the 440 held-out frames, workstation.
# Crop at the true position (60 m margin), so retrieval cannot fail. Same variants and summary as sweep.sh, plus the
# submitted grid with the lower coarse threshold, and the summary at the submitted MIN_INLIERS = 40.
# Resumable: a variant with results/oracle440/<v>/oracle.csv is skipped. Summary: results/oracle440.md.
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$here/../../.." && pwd)"
WORK="${FI_WORK:-$root/refdata/final_ironing}"  # data + results (git-ignored)
cd "$WORK"
export SD_MAP="$root/refdata/small_sat_area" SD_MODELS="$root/submission/models" SD_PREPROCESS="$root/submission/preprocess"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py="$root/.venv/bin/python"; O="$root/submission/tools/oracle_fine.py"; W840="$root/submission/models/xoftr/weights_xoftr_840.ckpt"  # ships with the package
mkdir -p results/oracle440
run() { n=$1; shift; [ -s "results/oracle440/$n/oracle.csv" ] && return
  pgrep -f "results/oracle440/$n " >/dev/null && { echo "[$(date +%H:%M)] oracle440 $n still running elsewhere"; failed=1; return; }
  echo "[$(date +%H:%M)] oracle440 $n"
  $py "$O" ds_heldout "results/oracle440/$n" --n 100000 --variants as_is "$@" > "results/oracle440/$n.log" 2>&1 \
    || { echo "[$(date +%H:%M)] oracle440 $n FAILED"; failed=1; }; }
failed=0
run base
run up15 --upsample 1.5 --long-side 960
run c840 --ckpt "$W840" --long-side 840
run thr02 --coarse-thr 0.2
run up15_840 --upsample 1.5 --long-side 960 --ckpt "$W840"
run up15_thr02 --upsample 1.5 --long-side 960 --coarse-thr 0.2
[ "$failed" = 0 ] || exit 1   # summary only when every variant has run; the scheduler retries
$py - <<'PY' > results/oracle440.md.tmp
import csv, glob, math, os, random, statistics
f = lambda v, d=0.0: float(v) if v not in ("", None) else d
V = {"base": "camera resolution, 640 checkpoint", "up15": "camera GSD / 1.5 (submitted)",
     "c840": "840 checkpoint, crop <= 840 px", "thr02": "coarse threshold 0.3 -> 0.2",
     "up15_840": "GSD / 1.5 + 840 checkpoint", "up15_thr02": "GSD / 1.5 + coarse threshold 0.2"}
res = {}
for v in V:
    p = f"results/oracle440/{v}/oracle.csv"
    if not os.path.exists(p):
        continue
    r = {x["filename"]: x for x in csv.DictReader(open(p))}
    def ok(x, T):
        return f(x["as_is_inliers"]) >= T and 0.7 <= f(x.get("scale")) <= 1.4 and abs(f(x.get("rot"), 999)) <= 30
    res[v] = {k: {"good": f(x.get("err_m"), 1e9) <= 35, "s25": ok(x, 25) and f(x.get("err_m"), 1e9) <= 35,
                  "s40": ok(x, 40) and f(x.get("err_m"), 1e9) <= 35, "inl": f(x["as_is_inliers"])} for k, x in r.items()}
print("# E10 oracle sweep on the 440 held-out frames (crop at the true position, 60 m margin; RTX 3050 GPU)\n")
print("Success = passes the checks (inliers >= T, scale 0.7-1.4, |rot| <= 30) and error <= 35 m. "
      "Sign test on success at T = 40 against 'up15' (submitted).\n")
print("| variant | setting | frames | error <= 35 m | success T=25 | success T=40 | median inliers | vs submitted (better/worse, p) |")
print("|---|---|---|---|---|---|---|---|")
ref = res.get("up15", {})
for v, d in res.items():
    common = [k for k in d if k in ref]
    b = sum(d[k]["s40"] and not ref[k]["s40"] for k in common); w = sum(ref[k]["s40"] and not d[k]["s40"] for k in common)
    n = b + w; p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, w) + 1)) / 2 ** n) if n else 1.0
    print(f"| {v} | {V[v]} | {len(d)} | {sum(x['good'] for x in d.values())} | {sum(x['s25'] for x in d.values())} | "
          f"{sum(x['s40'] for x in d.values())} | {statistics.median(x['inl'] for x in d.values()):g} | "
          f"{'-' if v == 'up15' else f'{b}/{w}, p={p:.2g}'} |")
PY
mv results/oracle440.md.tmp results/oracle440.md
echo "[$(date +%H:%M)] oracle440 done"
