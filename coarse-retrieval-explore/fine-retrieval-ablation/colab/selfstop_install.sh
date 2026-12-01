#!/usr/bin/env bash
# Laptop side. Arm the in-VM auto-stop (colab/selfstop.py) in a `colab` CLI session's kernel. After this the session
# ends itself (google.colab.runtime.unassign) on its done marker, after IDLE_MIN idle minutes, or at the MAX_HOURS cap,
# with a Drive flush first; the laptop can be switched off. Re-running is harmless (one thread per kernel).
#   colab/selfstop_install.sh fre-gpu GPU_DONE 30 36
#   colab/selfstop_install.sh fre-cpu CPU_DONE 10 12 "bash /content/run_cpu.sh"   (launch the pipeline from the kernel)
# Note: `colab restart-kernel` (or a kernel crash) ends the watcher (and the keep-alive); re-run this script.
# The kernel is busy with the watcher, so `colab exec` cannot be used on this session while it runs.
set -euo pipefail
SESSION="${1:?usage: selfstop_install.sh <session> <marker> [idle_min] [max_hours]}"
MARKER="${2:?marker, e.g. GPU_DONE}"
IDLE="${3:-30}"
CAP="${4:-36}"
LAUNCH="${5:-}"            # optional: shell command the kernel starts (detached) before watching, e.g. "bash /content/run_gpu.sh"
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
colab sessions </dev/null 2>/dev/null | grep -q "^\[$SESSION\]" || { echo "no session $SESSION (not creating one)" >&2; exit 1; }
tmp="$(mktemp --suffix=.py)"
# fill the placeholders safely: each quoted token "SELFSTOP_X" is replaced by a Python string literal (repr)
SS_MARKER="$MARKER" SS_IDLE="$IDLE" SS_CAP="$CAP" SS_LAUNCH="$LAUNCH" python3 - "$here/selfstop.py" > "$tmp" <<'PYEOF'
import os, sys
t = open(sys.argv[1]).read()
for tok, env in (("SELFSTOP_MARKER", "SS_MARKER"), ("SELFSTOP_IDLE_MIN", "SS_IDLE"),
                 ("SELFSTOP_MAX_HOURS", "SS_CAP"), ("SELFSTOP_LAUNCH", "SS_LAUNCH")):
    t = t.replace('"%s"' % tok, repr(os.environ[env]))
sys.stdout.write(t)
PYEOF
if colab status -s "$SESSION" </dev/null 2>/dev/null | grep -q "Status: BUSY" || [ -n "${FORCE_RESTART:-}" ]; then
  echo "$SESSION: restarting the kernel (replaces a running watcher)"
  colab restart-kernel -s "$SESSION" </dev/null >/dev/null 2>&1 || true
  sleep 10
fi
# start the blocking cell, wait until the kernel reports BUSY, then detach this client (the cell keeps running)
log="$HOME/.cache/socialdivine_colab_pack/selfstop_exec_$SESSION.log"
setsid nohup colab exec -s "$SESSION" --timeout 259200 -f "$tmp" </dev/null > "$log" 2>&1 &
pid=$!
# started = the cell's own first output ("selfstop: blocking watcher started"), streamed into $log. `colab status`
# BUSY is only the CLI's local record and can be stale (it was, and the client was cut off before the cell ran).
busy=""
for i in $(seq 60); do
  if grep -q "blocking watcher started" "$log" 2>/dev/null; then busy=1; break; fi
  sleep 3
done
sleep 5
kill -9 "$pid" 2>/dev/null || true
colab status -s "$SESSION" </dev/null 2>&1 | grep -o "Status: [A-Z]*" || true
rm -f "$tmp"
if [ -z "$busy" ]; then
  echo "WARNING: $SESSION: the cell never printed 'blocking watcher started': the watcher is probably NOT running (see $log)" >&2
  exit 3
fi
