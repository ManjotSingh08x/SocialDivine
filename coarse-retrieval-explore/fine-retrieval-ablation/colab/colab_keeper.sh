#!/usr/bin/env bash
# Laptop side. Colab is the FALLBACK trainer: the shared H100 server (${H100_HOST}) keeps the training while
# it is healthy; only if it fails does this poll Colab (H100 > A100 > G4, every 15 min, colab_takeover.sh) and resume
# from the latest 5 % checkpoint on Drive. Also survives Colab's per-session lifetime limit: if the Colab session
# disappears before CHAIN_DONE, the H100 check runs again and, if needed, a new Colab GPU takes over.
#   H100 healthy = its training chain process is alive, or (when unreachable) a run log on Drive changed < 60 min ago.
#   setsid nohup bash colab/colab_keeper.sh > ~/.cache/socialdivine_colab_pack/colab_keeper.log 2>&1 &
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
S=fre-colab-gpu
H100="${H100_HOST:?set H100_HOST=user@host}"
STALE_MIN="${STALE_MIN:-60}"
say() { echo "$(date '+%F %T') keeper: $*"; }
h100_healthy() {
  local out
  out=$(timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=20 "$H100" \
        'pgrep -f "[f]re_h100_chain.sh|[t]rain_chain.sh" >/dev/null && echo ALIVE || echo DEAD' </dev/null 2>/dev/null)
  case "$out" in
    ALIVE) return 0 ;;
    DEAD) say "H100 chain is not running"; return 1 ;;
  esac
  # unreachable: judge by the newest training log on Drive
  local newest
  newest=$(rclone lsjson -R gdrive:socialdivine/fre/live --include "*/log.jsonl" 2>/dev/null | python3 -c "
import json, sys
from datetime import datetime, timezone
t = [datetime.fromisoformat(x['ModTime'].replace('Z', '+00:00')) for x in json.load(sys.stdin)]
print(int((datetime.now(timezone.utc) - max(t)).total_seconds() / 60) if t else 99999)")
  say "H100 unreachable; newest training log on Drive is ${newest} min old"
  [ "${newest:-99999}" -lt "$STALE_MIN" ]
}
while true; do
  if rclone lsf gdrive:socialdivine/fre/live/CHAIN_DONE >/dev/null 2>&1; then say "CHAIN_DONE on Drive: finished"; exit 0; fi
  if colab sessions </dev/null 2>/dev/null | grep -q "^\[$S\]"; then sleep 600; continue; fi
  if h100_healthy; then sleep 900; continue; fi
  say "H100 failed: polling Colab (H100 > A100 > G4) and taking over from the latest checkpoint"
  bash "$here/colab_takeover.sh"
  say "colab_takeover.sh returned $?"
  sleep 60
done
