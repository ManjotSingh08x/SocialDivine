#!/bin/bash
# Grid over a constant thermal PSF; prints twin vs real stats per altitude band for each value.
cd "$(dirname "$0")/.."
PY=~/SocialDivine/.venv/bin/python
export ST_OVERVIEWS=$PWD/work/overviews
for s in 0.6 1.0 1.4 1.8 2.4; do
  export ST_PSF="100:$s,3000:$s"
  rm -rf work/tune/t$s; $PY scripts/generate.py --twin --twin-n 120 --calib work/calib --out work/tune/t$s --workers 12 >/dev/null 2>&1
  $PY scripts/report.py --twin work/tune/t$s --syn work/tune/t$s --out work/tune/r$s --per-band 1 | grep -v synthetic | sed "s/^/psf=$s,/"
done
