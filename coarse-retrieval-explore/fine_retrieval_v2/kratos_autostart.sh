#!/usr/bin/env bash
# Idempotent Kratos reboot-recovery helper (invoked manually or via `@reboot` crontab).
# Ensures pilot_keeper_v2, pilot_monitor, and pilot_post tmux sessions are running unless POST_PILOT_DONE exists.
set -uo pipefail

export PATH="$HOME/bin:$HOME/.local/bin:$HOME/social/SocialDivine/.venv/bin:$PATH"
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DONE_STAMP="$HERE/results/POST_PILOT_DONE"

if [ -f "$DONE_STAMP" ]; then
  exit 0
fi

# Brief wait on @reboot for networking to stabilize
sleep "${AUTOSTART_DELAY_S:-15}"

if ! tmux has-session -t pilot_keeper_v2 2>/dev/null; then
  tmux new -d -s pilot_keeper_v2 "bash '$HERE/kratos_keeper_v2.sh'"
fi

if ! tmux has-session -t pilot_monitor 2>/dev/null; then
  tmux new -d -s pilot_monitor "bash '$HERE/run_kratos_monitor.sh'"
fi

if ! tmux has-session -t pilot_post 2>/dev/null; then
  tmux new -d -s pilot_post "bash '$HERE/kratos_post_pilot.sh'"
fi

# Resume Kratos interim training for lg_disk_official_v2 unless already handed off to Colab
PACK="$HOME/.cache/socialdivine_colab_pack"
if [ ! -f "$PACK/handed_off_lg_disk_official_v2" ] && ! tmux has-session -t lg_v2_kratos 2>/dev/null; then
  tmux new -d -s lg_v2_kratos "bash '$HERE/kratos_train_official_v2.sh'"
fi
