#!/usr/bin/env bash
# Kernel development mirror on the Orin, separate from ~/code/SocialDivine (which only ever gets `git pull`):
#
#   scripts/kernels/sync.sh push            this worktree's submission/{code,scripts,tests} -> HOST:~/kernels_dev/submission
#   scripts/kernels/sync.sh lib             HOST's built code/sd/kernels/lib/* -> this worktree (to commit the .so)
#
# The mirror gets code/XoFTR from ~/code/vendor (git-ignored) and never touches the data or the repo clone.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
sub="$(cd -- "$here/../.." && pwd)"
host="${HOST:-box@white.goose-salary.ts.net}"
remote="${REMOTE_DIR:-kernels_dev}"
case "${1:-}" in
  push)
    tar -C "$sub/.." --exclude='__pycache__' --exclude='*.pyc' --exclude='submission/code/sd/kernels/lib' -czf - \
        submission/code submission/scripts submission/tests \
      | ssh "$host" "mkdir -p ~/$remote && tar -C ~/$remote -xzf - && cp -rn ~/code/vendor/. ~/$remote/submission/code/"
    ;;
  lib)
    mkdir -p "$sub/code/sd/kernels/lib"
    ssh "$host" "tar -C ~/$remote/submission/code/sd/kernels/lib -czf - ." | tar -C "$sub/code/sd/kernels/lib" -xzf -
    ls -la "$sub/code/sd/kernels/lib"
    ;;
  *) echo "usage: $0 push|lib" >&2; exit 2 ;;
esac
