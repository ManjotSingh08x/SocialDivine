#!/usr/bin/env bash
# Laptop side. Retry until Colab grants a GPU, then mount Drive and launch the GPU phase from the kernel (with the
# in-VM self-stop). Colab capacity comes and goes ("Service Unavailable"), so this loops instead of failing.
#   setsid nohup bash colab/gpu_acquire.sh fre-gpu2 > ~/.cache/socialdivine_colab_pack/gpu_acquire.log 2>&1 &
# Env: GPUS (order tried each round; default "H100 A100:hm A100 L4"), EVERY_S (600), MAX_H (8).
set -uo pipefail
S="${1:-fre-gpu2}"
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
GPUS="${GPUS:-H100 A100:hm A100 L4}"
EVERY_S="${EVERY_S:-600}"
MAX_H="${MAX_H:-8}"
t0=$(date +%s)
say() { echo "$(date '+%F %T') gpu_acquire[$S]: $*"; }
have() { colab sessions </dev/null 2>/dev/null | grep -q "^\[$S\]"; }

until have; do
  for g in $GPUS; do
    acc="${g%%:*}"; extra=""; [ "${g#*:}" = hm ] && extra="--high-mem"
    out=$(timeout 400 colab new -s "$S" --gpu "$acc" $extra </dev/null 2>&1 | tail -1)
    if have; then say "granted $g"; break 2; fi
    say "$g: ${out:0:100}"
  done
  [ $(( $(date +%s) - t0 )) -ge $(( MAX_H * 3600 )) ] && { say "no GPU after $MAX_H h; giving up"; exit 1; }
  sleep "$EVERY_S"
done
colab sessions </dev/null 2>/dev/null | grep "^\[$S\]"
bash "$here/drive_mount.sh" "$S" || { say "drive mount failed"; exit 1; }
bash "$here/selfstop_install.sh" "$S" GPU_DONE 30 36 "bash /content/drive/MyDrive/socialdivine/code/resume.sh fre-gpu"
rc=$?
say "selfstop_install exit $rc (3 = never reported BUSY; check logs/selfstop_<host>.log on Drive)"
