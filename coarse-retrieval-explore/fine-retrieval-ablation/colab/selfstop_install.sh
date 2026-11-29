#!/usr/bin/env bash
# Laptop side. Arm the in-VM auto-stop (colab/selfstop.py) in a `colab` CLI session's kernel. After this the session
# ends itself (google.colab.runtime.unassign) on its done marker, after IDLE_MIN idle minutes, or at the MAX_HOURS cap,
# with a Drive flush first; the laptop can be switched off. Re-running is harmless (one thread per kernel).
#   colab/selfstop_install.sh fre-gpu GPU_DONE 30 36
#   colab/selfstop_install.sh fre-cpu CPU_DONE 10 12
# Note: `colab restart-kernel` (or a kernel crash) removes the thread; re-run this script afterwards.
set -euo pipefail
SESSION="${1:?usage: selfstop_install.sh <session> <marker> [idle_min] [max_hours]}"
MARKER="${2:?marker, e.g. GPU_DONE}"
IDLE="${3:-30}"
CAP="${4:-36}"
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
colab sessions </dev/null 2>/dev/null | grep -q "^\[$SESSION\]" || { echo "no session $SESSION (not creating one)" >&2; exit 1; }
tmp="$(mktemp --suffix=.py)"
sed -e "s/SELFSTOP_MARKER/$MARKER/" -e "s/SELFSTOP_IDLE_MIN/$IDLE/" -e "s/SELFSTOP_MAX_HOURS/$CAP/" "$here/selfstop.py" > "$tmp"
colab exec -s "$SESSION" -f "$tmp" </dev/null
rm -f "$tmp"
