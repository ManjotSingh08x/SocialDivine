#!/usr/bin/env bash
# Mirror this repo's submission/ (code + scripts) and pipemon/ to the Jetson, or pull run outputs back.
# Run on the workstation.
#
#   ./jetson_sync.sh push [HOST]   -> HOST:~/socialdivine_mirror/{submission,pipemon}  (same layout as the repo)
#   ./jetson_sync.sh pull [HOST]   <- HOST:~/socialdivine_mirror/submission/runs/*     into refdata/profiling/
#
# On the Jetson the mirror links models/ and preprocess/ to ~/sd_submission/ (weights and the preprocess output
# made by the same code), and gets pipemon built for arm64. Nothing outside ~/socialdivine_mirror is changed.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$here/../../.." && pwd)"
host="${2:-box@white.goose-salary.ts.net}"
remote="${REMOTE_DIR:-socialdivine_mirror}"  # REMOTE_DIR: a second mirror for queued work (never touch a running one)
case "${1:-}" in
  push)
    # tracked code + scripts (+ the git-ignored code/XoFTR and trt_models/xoftr_static.onnx); no weights, no outputs
    tar -C "$repo" --exclude='__pycache__' --exclude='*.pyc' --exclude='*.engine' --exclude='*.engine.json' -czf - \
        submission/code submission/scripts submission/tests submission/Dockerfile submission/requirements.txt \
        submission/gpu_check.py submission/README.md submission/.gitignore \
        $( [ -f "$repo/submission/trt_models/xoftr_static.onnx" ] && echo submission/trt_models/xoftr_static.onnx ) \
        pipemon/Makefile pipemon/run_eval.sh pipemon/src pipemon/python pipemon/analysis/analyze.py pipemon/analysis/plots.py \
      | ssh "$host" "mkdir -p ~/$remote && tar -C ~/$remote -xzf -"
    ssh "$host" "set -e; cd ~/$remote
      [ -e submission/models ] || ln -s ~/sd_submission/models submission/models
      [ -e submission/preprocess ] || ln -s ~/sd_submission/preprocess submission/preprocess
      [ -d submission/code/XoFTR ] || cp -r ~/sd_submission/code/XoFTR submission/code/
      make -s -C pipemon && file pipemon/bin/pipemon | cut -d, -f1-2
      ls submission submission/scripts"
    ;;
  pull)
    # runs/profiling -> jetson, runs/profiling_trt -> jetson_trt, runs/trt -> trt (whichever exist)
    for pair in profiling:jetson profiling_trt:jetson_trt profiling_compile:jetson_compile trt:trt; do
      src="${pair%%:*}"; dst="$repo/refdata/profiling/${pair#*:}"
      if ssh "$host" "[ -d ~/$remote/submission/runs/$src ]"; then
        mkdir -p "$dst"
        ssh "$host" "tar -C ~/$remote/submission/runs/$src -czf - ." | tar -C "$dst" -xzf -
        echo "pulled runs/$src -> $dst"
      fi
    done
    echo "report: python3 $here/4-2_figure_1_timing_report.py $repo/refdata/profiling/jetson   (and .../jetson_trt)"
    ;;
  *) echo "usage: $0 push|pull [HOST]" >&2; exit 2 ;;
esac
