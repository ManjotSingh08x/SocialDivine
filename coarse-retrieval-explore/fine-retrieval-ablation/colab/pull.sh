#!/usr/bin/env bash
# Laptop side. Brings Colab outputs from Google Drive (through the VM) back into this folder:
#   MyDrive/socialdivine/frozen/            -> frozen/            (tracked: commit these)
#   MyDrive/socialdivine/results/ablation/  -> results/           (git-ignored; caches are small .npz / .csv)
# Never deletes anything locally. Usage: colab/pull.sh [frozen|results|all]   (default all)
# Env: COLAB_HOST (default root@colab-gpu), DRIVE_ROOT (default /content/drive/MyDrive/socialdivine).
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
abl="$(dirname "$here")"
HOST="${COLAB_HOST:-root@colab-gpu}"
DRIVE="${DRIVE_ROOT:-/content/drive/MyDrive/socialdivine}"
SSHOPT="-o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"
pull() { mkdir -p "$2"; rsync -a --info=stats1 -e "ssh $SSHOPT" "$HOST:$1/" "$2/"; echo "pulled $1 -> $2"; }
case "${1:-all}" in
  frozen) pull "$DRIVE/frozen" "$abl/frozen" ;;
  results) pull "$DRIVE/results/ablation" "$abl/results" ;;
  all) pull "$DRIVE/frozen" "$abl/frozen"; pull "$DRIVE/results/ablation" "$abl/results" ;;
  *) sed -n '2,7p' "$0"; exit 2 ;;
esac
