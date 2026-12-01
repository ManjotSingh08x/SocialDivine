#!/usr/bin/env bash
# Progress of the ablation, read from Drive (works on any runtime with Drive mounted, even before bootstrap):
# frames cached per split / arm / margin / setting, frozen choices, test files, what is running, last log lines.
#   bash /content/drive/MyDrive/socialdivine/code/status.sh
DRIVE="${DRIVE_ROOT:-/content/drive/MyDrive/socialdivine}"
R="$DRIVE/results/ablation"
echo "== $(date -u +%FT%TZ)  running on this VM:"
ps -eo args | grep -E "run_phase|run_parallel|ablate.py|easy_pairs.py|bootstrap.sh" | grep -v grep | cut -c1-110 | sed 's/^/   /'
echo "== cached frames (tune of 180, test of 320)"
for split in tune test; do
  [ -d "$R/$split" ] || continue
  for d in "$R/$split"/*/*/s*; do
    [ -d "$d" ] || continue
    n=$(find "$d" -maxdepth 1 -name "*.npz" ! -name "*.tmp" | wc -l)
    printf "   %-5s %-14s %-12s %-3s %4d\n" "$split" "$(basename "$(dirname "$(dirname "$d")")")" "$(basename "$(dirname "$d")")" "$(basename "$d")" "$n"
  done
done
echo "== easy pairs: $(ls "$R/easy_pairs" 2>/dev/null | tr '\n' ' ')"
echo "== frozen choices: $(ls "$DRIVE/frozen" 2>/dev/null | wc -l) files;  test results: $(ls "$R"/test_*_m*.csv 2>/dev/null | grep -vc _frames)"
for f in parallel phase1 phase2; do
  [ -f "$DRIVE/logs/$f.log" ] && { echo "== $f.log (last 4)"; grep -v "^ *$" "$DRIVE/logs/$f.log" | tail -4 | sed 's/^/   /'; }
done

# ---- fine_retrieval_exp (DISK training + 9.1 sweep) -------------------------------------------------------------
F="$DRIVE/fre"
if [ -d "$F" ]; then
  echo "== fre: phases $( [ -f "$F/runs/CPU_DONE" ] && echo "cpu DONE" || echo "cpu running/pending" ), $( [ -f "$F/runs/GPU_DONE" ] && echo "gpu DONE" || echo "gpu pending" )"
  echo "   steps done: $(ls "$F/runs" 2>/dev/null | grep '\.done$' | sed 's/\.done$//' | tr '\n' ' ')"
  echo "   bank shards on Drive: $(ls "$F/bank" 2>/dev/null | grep -c '^shard_.*\.npz$')"
  for r in "$F"/runs/desc_* "$F"/runs/lg_*; do
    [ -f "$r/log.jsonl" ] || continue
    python3 - "$r/log.jsonl" <<'PY'
import json, os, sys
ev = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
st = next((e for e in ev if e["event"] == "start"), {})
tr = [e for e in ev if e["event"] in ("train", "probe")]
va = [e for e in ev if e["event"] == "val"]
sch = st.get("schedule", {})
t = tr[-1] if tr else {}
v = {k: round(x, 3) for k, x in (va[-1] if va else {}).items() if isinstance(x, float)}
print(f"   {os.path.basename(os.path.dirname(sys.argv[1]))}: {t.get('seen', 0)}/{sch.get('samples', '?')} pairs, "
      f"batch {sch.get('batch', '?')}, {t.get('samples_per_s', 0):.0f} pairs/s, gpu {t.get('gpu_util', float('nan')):.0f} %, "
      f"eta {t.get('eta_h', float('nan')):.1f} h; last val {v}")
PY
  done
  for f in fre_cpu fre_bank fre_gpu fre_sweep; do
    [ -f "$DRIVE/logs/$f.log" ] && { echo "== $f.log (last 3)"; grep -v "^ *$" "$DRIVE/logs/$f.log" | tail -3 | sed 's/^/   /'; }
  done
fi
