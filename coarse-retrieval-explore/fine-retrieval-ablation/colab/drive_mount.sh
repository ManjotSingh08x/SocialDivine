#!/usr/bin/env bash
# Laptop side. Mount Google Drive on a `colab` CLI session with no interaction, via rclone, at the same path the
# notebook's drive.mount uses (/content/drive/MyDrive), so bootstrap / resume / run scripts work unchanged.
#
# One-time set-up on the laptop (browser consent once; the token is stored in ~/.config/rclone/rclone.conf):
#   rclone config create gdrive drive scope=drive
# Then, for every new session:
#   colab new -s fre-gpu --gpu A100 [--high-mem]
#   colab/drive_mount.sh fre-gpu
#
# What it does: ssh (multiplexed over one connection, see upload.sh) -> install rclone on the VM if missing -> copy the
# laptop's rclone.conf (only the [gdrive] section) to the VM -> rclone mount gdrive: /content/drive/MyDrive as a
# daemon with a write-back cache -> verify that MyDrive/socialdivine is visible. Skips if Drive is already mounted.
# The copied token gives full Drive access to that VM for its lifetime (the VM is yours and is deleted on `colab stop`).
set -euo pipefail
SESSION="${1:?usage: drive_mount.sh <colab session name>}"
REMOTE="${RCLONE_REMOTE:-gdrive}"
CONF="${RCLONE_CONFIG:-$HOME/.config/rclone/rclone.conf}"
PACK="$HOME/.cache/socialdivine_colab_pack"
mkdir -p "$PACK"
grep -q "^\[$REMOTE\]" "$CONF" 2>/dev/null || {
  echo "no [$REMOTE] remote in $CONF: run once on the laptop: rclone config create $REMOTE drive scope=drive" >&2; exit 1; }

CFG="$PACK/ssh_config_$SESSION"
printf 'Host colab-%s\n  User root\n  ProxyCommand colab ssh --proxy-mode -s %s\n  StrictHostKeyChecking no\n  UserKnownHostsFile /dev/null\n  ControlMaster auto\n  ControlPath ~/.cache/socialdivine_colab_pack/cm-%%h\n  ControlPersist 30m\n  ServerAliveInterval 30\n' \
  "$SESSION" "$SESSION" > "$CFG"
SSH=(ssh -F "$CFG" -o BatchMode=yes -o ConnectTimeout=90 -o LogLevel=ERROR "colab-$SESSION")

if "${SSH[@]}" 'test -d /content/drive/MyDrive/socialdivine' </dev/null; then
  echo "Drive already mounted on $SESSION"; exit 0
fi
# only the remote's own section goes to the VM
awk -v r="[$REMOTE]" '$0 == r {p = 1; print; next} /^\[/ {p = 0} p' "$CONF" > "$PACK/rclone_$SESSION.conf"
"${SSH[@]}" 'mkdir -p /root/.config/rclone && cat > /root/.config/rclone/rclone.conf && chmod 600 /root/.config/rclone/rclone.conf' \
  < "$PACK/rclone_$SESSION.conf"
rm -f "$PACK/rclone_$SESSION.conf"
"${SSH[@]}" bash -s "$REMOTE" <<'EOF'
set -euo pipefail
REMOTE="$1"
command -v rclone >/dev/null || { curl -fsSL https://rclone.org/install.sh | bash >/dev/null 2>&1 || apt-get install -y -qq rclone >/dev/null; }
if ! command -v fusermount3 >/dev/null; then          # rclone calls fusermount3; Colab images ship fusermount (fuse 2)
  if command -v fusermount >/dev/null; then ln -sf "$(command -v fusermount)" /usr/local/bin/fusermount3
  else apt-get install -y -qq fuse3 >/dev/null; fi
fi
mkdir -p /content/drive/MyDrive /content/rclone_cache
mountpoint -q /content/drive/MyDrive || rclone mount "$REMOTE": /content/drive/MyDrive --daemon \
  --vfs-cache-mode writes --cache-dir /content/rclone_cache --vfs-cache-max-size 50G \
  --dir-cache-time 30s --poll-interval 15s --vfs-write-back 2s --log-file /content/rclone_mount.log --log-level NOTICE \
  </dev/null >/dev/null 2>&1          # the daemon must not hold the ssh channel open
mountpoint -q /content/drive/MyDrive || { tail -5 /content/rclone_mount.log >&2; exit 1; }
for i in $(seq 30); do [ -d /content/drive/MyDrive/socialdivine ] && break; sleep 1; done
[ -d /content/drive/MyDrive/socialdivine ] || { echo "mount up but MyDrive/socialdivine not visible; see /content/rclone_mount.log" >&2; exit 1; }
echo "Drive mounted at /content/drive/MyDrive via rclone ($(rclone version | head -1))"
EOF
