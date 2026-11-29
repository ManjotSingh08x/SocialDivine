#!/usr/bin/env bash
# Laptop side. Brings Colab outputs from Google Drive (through the VM) back into this folder:
#   MyDrive/socialdivine/frozen/            -> frozen/            (tracked: commit these)
#   MyDrive/socialdivine/results/ablation/  -> results/           (git-ignored; caches are small .npz / .csv)
# Never deletes anything locally. Usage: colab/pull.sh [frozen|results|all]   (default all)
# Env: COLAB_SESSION (a `colab` CLI session name; overrides COLAB_HOST), COLAB_HOST (default root@colab-gpu), DRIVE_ROOT (default /content/drive/MyDrive/socialdivine).
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
abl="$(dirname "$here")"
HOST="${COLAB_HOST:-root@colab-gpu}"
DRIVE="${DRIVE_ROOT:-/content/drive/MyDrive/socialdivine}"
SSHOPT="-o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"
if [ -n "${COLAB_SESSION:-}" ]; then   # a `colab` CLI session (colab new -s NAME): ssh / rsync through its proxy
  mkdir -p "$HOME/.cache/socialdivine_colab_pack"
  CFG="$HOME/.cache/socialdivine_colab_pack/ssh_config_$COLAB_SESSION"
  # the runtime accepts one SSH connection at a time: every ssh / rsync call multiplexes over one master connection
  printf 'Host colab-%s\n  User root\n  ProxyCommand colab ssh --proxy-mode -s %s\n  StrictHostKeyChecking no\n  UserKnownHostsFile /dev/null\n  ControlMaster auto\n  ControlPath ~/.cache/socialdivine_colab_pack/cm-%%h\n  ControlPersist 30m\n  ServerAliveInterval 30\n' \
    "$COLAB_SESSION" "$COLAB_SESSION" > "$CFG"
  HOST="colab-$COLAB_SESSION"
  SSHOPT="-F $CFG -o BatchMode=yes -o ConnectTimeout=60 -o LogLevel=ERROR"
fi
pull() { mkdir -p "$2"; rsync -a --info=stats1 -e "ssh $SSHOPT" "$HOST:$1/" "$2/"; echo "pulled $1 -> $2"; }
case "${1:-all}" in
  frozen) pull "$DRIVE/frozen" "$abl/frozen" ;;
  results) pull "$DRIVE/results/ablation" "$abl/results" ;;
  all) pull "$DRIVE/frozen" "$abl/frozen"; pull "$DRIVE/results/ablation" "$abl/results" ;;
  *) sed -n '2,7p' "$0"; exit 2 ;;
esac
