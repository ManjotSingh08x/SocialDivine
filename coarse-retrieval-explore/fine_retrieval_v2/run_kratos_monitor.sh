#!/usr/bin/env bash
# Tmux launcher wrapper for the Kratos live monitor (polls every 10 minutes directly on Kratos).
#
# Launch on Kratos:
#   tmux new -d -s pilot_monitor 'bash ~/social/SocialDivine/coarse-retrieval-explore/fine_retrieval_v2/run_kratos_monitor.sh'
set -uo pipefail

export PATH="$HOME/bin:$HOME/.local/bin:$HOME/social/SocialDivine/.venv/bin:$PATH"
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PACK="$HOME/.cache/socialdivine_colab_pack"
mkdir -p "$PACK"
LOG_FILE="$PACK/pilot_monitor.log"
INTERVAL="${MONITOR_INTERVAL:-600}"

exec > >(tee -a "$LOG_FILE") 2>&1
exec python3 -u "$HERE/kratos_monitor.py" --watch "$INTERVAL" "$@"
