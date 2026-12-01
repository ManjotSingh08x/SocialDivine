#!/usr/bin/env bash
# Laptop side. Packs code + data and puts them on Google Drive through the Colab VM (Drive is mounted there by the
# notebook; it cannot be mounted over ssh). Idempotent: every item is skipped if Drive already has it with the same
# sha256. Usage:
#   colab/upload.sh code      # git bundle of the branch + overlay of uncommitted files (~10 MB; rerun after code edits)
#   colab/upload.sh derived   # coarse.tar: coarse-retrieval output, standard lists, map_index.json (~110 MB)
#   colab/upload.sh all       # both. Maps and drone frames are not uploaded: colab/fetch_gdrive.py copies them
#                             # from the shared Drive folder; the pyramid and weights are rebuilt / downloaded on Colab.
# Env: COLAB_SESSION (a `colab` CLI session name; overrides COLAB_HOST), COLAB_HOST (default root@colab-gpu; a new runtime may register as colab-gpu-1, see `tailscale status`), DRIVE_ROOT (default /content/drive/MyDrive/socialdivine).
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
abl="$(dirname "$here")"; cre="$(dirname "$abl")"; repo="$(dirname "$cre")"
HOST="${COLAB_HOST:-root@colab-gpu}"
DRIVE="${DRIVE_ROOT:-/content/drive/MyDrive/socialdivine}"
BRANCH="${BRANCH:-coarse-retreival-explore}"
PACK="${PACK_DIR:-$HOME/.cache/socialdivine_colab_pack}"   # local staging outside the repo; safe to delete
STAGE=/content/stage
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
SSH=(ssh $SSHOPT "$HOST")          # Colab host keys change with every runtime
mkdir -p "$PACK/code" "$PACK/data" "$PACK/maps"

"${SSH[@]}" "test -d '$(dirname "$DRIVE")'" || { echo "Drive is not mounted on $HOST (run drive.mount in the notebook)" >&2; exit 1; }
"${SSH[@]}" "mkdir -p '$DRIVE'/{code,data,maps,weights,results} $STAGE"

# put <local file> <drive subdir>: rsync to the VM disk, then copy into Drive, verified by sha256
put() {
  local f="$1" sub="$2" name; name="$(basename "$f")"
  local sha; sha="$(sha256sum "$f" | cut -d' ' -f1)"
  if [ "$("${SSH[@]}" "cat '$DRIVE/$sub/$name.sha256' 2>/dev/null || true")" = "$sha" ]; then echo "drive has $sub/$name"; return; fi
  rsync -a --partial --append-verify --info=progress2 -e "ssh $SSHOPT" "$f" "$HOST:$STAGE/$name"
  "${SSH[@]}" "set -e; [ \"\$(sha256sum '$STAGE/$name' | cut -d' ' -f1)\" = '$sha' ]; cp '$STAGE/$name' '$DRIVE/$sub/$name.part'; \
    mv '$DRIVE/$sub/$name.part' '$DRIVE/$sub/$name'; echo '$sha' > '$DRIVE/$sub/$name.sha256'; rm -f '$STAGE/$name'"
  echo "uploaded $sub/$name"
}

do_code() {
  git -C "$repo" bundle create "$PACK/code/SocialDivine.bundle" "$BRANCH"          # read-only for the repo
  # uncommitted work on top of the bundle: modified tracked files + untracked, non-ignored files (code only)
  ( cd "$repo" && { { git diff --name-only HEAD; git ls-files -o --exclude-standard; } | sort -u \
      | { grep -v '\.ipynb$' || true; } | while IFS= read -r p; do if [ -f "$p" ]; then echo "$p"; fi; done; } > "$PACK/code/overlay.list" || true )
  # (notebooks are left out: saved outputs can hold imagery, and Colab only runs scripts)
  tar -C "$repo" -cf "$PACK/code/overlay.tar" -T "$PACK/code/overlay.list"
  git -C "$repo" rev-parse "$BRANCH" > "$PACK/code/HEAD"
  put "$PACK/code/SocialDivine.bundle" code; put "$PACK/code/overlay.tar" code; put "$PACK/code/HEAD" code
  put "$here/bootstrap.sh" code                     # runnable before the repo exists on the VM
  put "$here/resume.sh" code                        # one-cell recovery: setup + phase 1 + phase 2, skipping done work
  put "$here/status.sh" code                        # progress read from Drive
}

do_derived() {   # only what exists nowhere but the laptop (~110 MB); originals come from the shared Drive folder
  tar -C "$cre" -cf "$PACK/data/coarse.tar" \
    processed_data/map_index.json \
    fusion_sweep/results/tune fusion_sweep/results/test \
    fine_sweep/results/tune/contexts.json fine_sweep/results/tune/lists \
    fine_sweep/results/test/contexts.json fine_sweep/results/test/lists \
    fine_sweep/results/margin
  put "$PACK/data/coarse.tar" data
  # XoFTR (T8): the submission's code copy (git-ignored) + the shipped 640 checkpoint (sha256 checked in bootstrap)
  tar -C "$repo" -cf "$PACK/data/xoftr.tar" submission/code/XoFTR refdata/jetson_models/xoftr/weights_xoftr_640.ckpt
  put "$PACK/data/xoftr.tar" data
}

case "${1:-}" in
  code) do_code ;; derived) do_derived ;;
  all) do_code; do_derived ;;
  *) sed -n '2,10p' "$0"; exit 2 ;;
esac
