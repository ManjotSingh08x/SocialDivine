#!/usr/bin/env bash
# Run an exported Docker image like `docker run --rm --gpus all --network none`, without Docker or root: for a GPU
# host where the account is not in the docker group. Uses bubblewrap (an unprivileged user namespace), and injects the
# host's NVIDIA driver files into the image the way nvidia-container-toolkit does.
#
#   rootless_run.sh <rootfs_dir> <image_inspect.json> [-v host:ctr[:ro]]... [--entrypoint path] [--] [args...]
#
# <rootfs_dir>: `docker export` of a container made from the image, unpacked (tar -x --exclude=dev).
# <image_inspect.json>: `docker image inspect <image>` (Env, WorkingDir, Entrypoint, Cmd are taken from it).
# What differs from Docker: one uid (the caller, seen as root inside), no cgroup limits, /dev shared with the host.
# What is the same: the image's files, environment and entry point; no network (loopback only); /tmp and /dev/shm
# private; only the listed folders mounted.
set -euo pipefail
rootfs="$(cd -- "$1" && pwd)"; inspect="$2"; shift 2
binds=(); entry=""
while [ $# -gt 0 ]; do
  case "$1" in
    -v) IFS=: read -r h c mode <<< "$2"; h="$(cd -- "$h" && pwd)"
        if [ "${mode:-}" = ro ]; then binds+=(--ro-bind "$h" "$c"); else binds+=(--bind "$h" "$c"); fi; shift 2 ;;
    --entrypoint) entry="$2"; shift 2 ;;
    --) shift; break ;;
    *) break ;;
  esac
done

# image config -> env, workdir, argv (python3 is only used to read the JSON)
mapfile -t cfg < <(python3 - "$inspect" "$entry" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))[0]["Config"]
print(c.get("WorkingDir") or "/")
ep = [sys.argv[2]] if sys.argv[2] else (c.get("Entrypoint") or [])
print(json.dumps(ep))
for e in c.get("Env") or []:
    print(e)
EOF
)
workdir="${cfg[0]}"; mapfile -t argv0 < <(python3 -c 'import json,sys; print(*json.loads(sys.argv[1]), sep="\n")' "${cfg[1]}")
envs=(--clearenv)
for e in "${cfg[@]:2}"; do envs+=(--setenv "${e%%=*}" "${e#*=}"); done

# NVIDIA driver: copy the host's user-space driver files in (as the toolkit mounts them), once per driver version
drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
if [ ! -f "$rootfs/.nvidia-$drv" ]; then
  libdir="$rootfs/usr/lib/x86_64-linux-gnu"; mkdir -p "$libdir"
  rm -f "$rootfs"/.nvidia-* "$libdir"/libcuda.so* "$libdir"/libnvidia-*.so*
  for f in $(nvidia-container-cli list --libraries); do cp -f "$f" "$libdir/"; done
  for f in $(nvidia-container-cli list --binaries); do cp -f "$f" "$rootfs/usr/bin/"; done
  bwrap --unshare-user --uid 0 --gid 0 --bind "$rootfs" / --proc /proc --dev /dev ldconfig
  touch "$rootfs/.nvidia-$drv"
fi

exec bwrap --unshare-user --uid 0 --gid 0 --unshare-net --unshare-ipc --unshare-pid --unshare-uts --die-with-parent \
  --bind "$rootfs" / --proc /proc --dev-bind /dev /dev --tmpfs /tmp --tmpfs /dev/shm \
  "${binds[@]}" "${envs[@]}" --chdir "$workdir" -- "${argv0[@]}" "$@"
