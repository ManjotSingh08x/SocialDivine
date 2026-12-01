#!/usr/bin/env bash
# Keeper for the Colab LightGlue pilots. Runs on kratos (or the laptop), so the jobs survive the laptop being off.
# Every 10 min, per job in JOBS:
#   done   = Drive has fre/runs/PILOT_DONE_<name>, or the run's log.jsonl on Drive has the "done" event -> skip
#   alive  = the job's Colab endpoint ($P/endpoint_<name>) is still in `colab sessions`
#            (endpoints, not names: a session started by another machine's CLI shows as "[?] <endpoint>")
#   else   -> pilot_launch.sh with a fresh session name <session>-r<k>: next GPU (H100 > A100 > G4), Drive mount,
#             kernel launch with self-stop; train.py resumes from the newest 5 % checkpoint on Drive (the dead VM's
#             owner lock counts as stale after FRE_OWNER_STALE_MIN=45 min).
# At most MAX_RELAUNCH (5) relaunches per job, so a job that keeps failing cannot burn credits. Exits when all are done.
# On kratos:  tmux new -d -s pilot_keeper 'bash ~/social/colab/kratos_keeper.sh'
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
P=~/.cache/socialdivine_colab_pack; mkdir -p "$P"
MAX_RELAUNCH="${MAX_RELAUNCH:-5}"
# session | descriptor ckpt (or official) | run name | samples
JOBS=(
  "fre-colab-pilot|desc_disk_adapter/ckpt_p67.pt|lg_disk_pilot_p67|300000"
  "fre-colab-2b|official|lg_disk_official|800000"
  "fre-colab-p33|desc_disk_adapter/ckpt_p33.pt|lg_disk_pilot_p33|300000"
)
say() { echo "$(date '+%F %T') pilot_keeper: $*"; }
is_done() {
  rclone lsf "gdrive:socialdivine/fre/runs/PILOT_DONE_$1" 2>/dev/null | grep -q . && return 0
  rclone cat "gdrive:socialdivine/fre/live/$1/log.jsonl" --tail 20000 2>/dev/null | grep -q '"event": "done"'
}
while true; do
  sess=$(colab sessions </dev/null 2>&1)
  if ! printf '%s\n' "$sess" | grep -q -E "Hardware:|No active sessions"; then
    say "colab sessions failed (auth / network?): ${sess:0:200}; skipping this round"; sleep 600; continue
  fi
  left=0
  for j in "${JOBS[@]}"; do
    IFS='|' read -r S CK NAME N <<<"$j"
    is_done "$NAME" && continue
    left=$((left + 1))
    ep=$(cat "$P/endpoint_$NAME" 2>/dev/null)
    [ -n "$ep" ] && printf '%s\n' "$sess" | grep -q -F " $ep " && continue
    if [ -f "$P/launching_$NAME" ] && kill -0 "$(cat "$P/launching_$NAME")" 2>/dev/null; then continue; fi
    k=$(( $(cat "$P/relaunches_$NAME" 2>/dev/null || echo 0) + 1 ))
    if [ "$k" -gt "$MAX_RELAUNCH" ]; then say "$NAME: $MAX_RELAUNCH relaunches used; leaving it (check the logs)"; continue; fi
    echo "$k" > "$P/relaunches_$NAME"
    say "$NAME: VM ${ep:-?} gone and not done -> relaunch $k as $S-r$k (resumes from its latest Drive checkpoint)"
    rm -f "$P/endpoint_$NAME"
    PILOT_SESSION="$S-r$k" PILOT_CKPT=$CK PILOT_NAME=$NAME PILOT_SAMPLES=$N PILOT_GPUS='H100 A100 G4' \
      PILOT_UPLOAD="${PILOT_UPLOAD:-0}" MAX_H="${MAX_H:-12}" \
      setsid nohup bash "$here/pilot_launch.sh" >> "$P/pilot_$NAME.log" 2>&1 < /dev/null &
    echo $! > "$P/launching_$NAME"
  done
  [ "$left" -eq 0 ] && { say "all jobs done"; exit 0; }
  sleep 600
done
