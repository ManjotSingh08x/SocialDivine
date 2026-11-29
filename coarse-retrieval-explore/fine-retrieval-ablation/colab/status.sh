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
