#!/usr/bin/env bash
# Kratos keeper for Option A (LightGlue v1 control + LightGlue v2 runs on Colab).
# Headless environment: uses ~/bin/rclone, ~/.local/bin/colab, and PlaintextKeyring.
# Logs heartbeats AND relaunches to ~/.cache/socialdivine_colab_pack/pilot_keeper_v2.log.
#
# Launch on Kratos:
#   tmux new -d -s pilot_keeper_v2 'bash ~/social/SocialDivine/coarse-retrieval-explore/fine_retrieval_v2/kratos_keeper_v2.sh'
set -uo pipefail

export PATH="$HOME/bin:$HOME/.local/bin:$PATH"
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PACK="$HOME/.cache/socialdivine_colab_pack"
mkdir -p "$PACK"
LOG_FILE="$PACK/pilot_keeper_v2.log"

MAX_RELAUNCH="${MAX_RELAUNCH:-5}"
SLEEP_S="${SLEEP_S:-600}"
RETRY_S="${RETRY_S:-300}"
MAX_H="${MAX_H:-12}"

# Locate colab helper scripts (drive_mount.sh, selfstop_install.sh, colab_pilot.sh)
if [ -n "${COLAB_DIR:-}" ] && [ -d "$COLAB_DIR" ]; then
  :
elif [ -d "$HERE/../fine-retrieval-ablation/colab" ]; then
  COLAB_DIR="$(cd -- "$HERE/../fine-retrieval-ablation/colab" && pwd)"
elif [ -d "$HOME/social/colab" ]; then
  COLAB_DIR="$HOME/social/colab"
else
  COLAB_DIR="$HERE/../fine-retrieval-ablation/colab"
fi

# session_prefix | descriptor_ckpt (or official) | run_name | samples | recipe (v1|v2)
JOBS=(
  "fre-colab-pilot|desc_disk_adapter/ckpt_p67.pt|lg_disk_pilot_p67|300000|v1"
  "fre-colab-p33|desc_disk_adapter/ckpt_p67.pt|lg_disk_p67_v2|300000|v2"
  "fre-colab-2b-r1|official|lg_disk_official_v2|300000|v2"
)

say() {
  printf '%s keeper_v2: %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG_FILE"
}

has_done_marker() {
  timeout 30 rclone lsf "gdrive:socialdivine/fre/runs/PILOT_DONE_$1" 2>/dev/null | grep -q .
}

has_done_event() {
  timeout 45 rclone cat "gdrive:socialdivine/fre/runs/$1/log.jsonl" --tail 32000 2>/dev/null | grep -q '"event":[[:space:]]*"done"' && return 0
  timeout 45 rclone cat "gdrive:socialdivine/fre/live/$1/log.jsonl" --tail 32000 2>/dev/null | grep -q '"event":[[:space:]]*"done"' && return 0
  return 1
}

# Genuine completion requires BOTH PILOT_DONE_<name> AND "event": "done" in log.jsonl
is_genuinely_done() {
  has_done_marker "$1" && has_done_event "$1"
}

find_session_endpoint() {
  local sess_out="$1"
  local prefix="$2"
  local name="$3"
  local ep=""
  ep=$(cat "$PACK/endpoint_$name" 2>/dev/null || true)
  if [ -n "$ep" ] && printf '%s\n' "$sess_out" | grep -q -F " $ep "; then
    printf '%s\n' "$ep"
    return 0
  fi
  # Fallback match by session name (exact prefix or <prefix>-r<k>) and cache endpoint
  local matched_ep=""
  matched_ep=$(printf '%s\n' "$sess_out" | awk -v p="$prefix" '
    $0 ~ "^\\[" p "\\] " || $0 ~ "^\\[" p "-r[0-9]+\\] " { print $2; exit }
  ')
  if [ -n "$matched_ep" ]; then
    printf '%s\n' "$matched_ep" > "$PACK/endpoint_$name"
    printf '%s\n' "$matched_ep"
    return 0
  fi
  return 1
}

handoff_from_kratos() {
  local name="$1"
  [ "$name" = "lg_disk_official_v2" ] || return 0
  local fre_dir
  fre_dir="$(cd -- "$HERE/../fine_retrieval_exp" && pwd)"
  local run_dir="$fre_dir/runs/$name"
  date -u +%FT%TZ > "$PACK/handed_off_$name"

  if tmux has-session -t lg_v2_kratos 2>/dev/null; then
    say "[$name] Colab GPU granted! Gracefully stopping Kratos interim session lg_v2_kratos for checkpoint handoff..."
    local pane_pid
    pane_pid=$(tmux list-panes -t lg_v2_kratos -F '#{pane_pid}' 2>/dev/null | head -n 1 || true)
    if [ -n "$pane_pid" ]; then
      # Signal child python/script processes cleanly by exact PID (never pkill -f)
      local child_pids
      child_pids=$(ps --ppid "$pane_pid" -o pid= 2>/dev/null || true)
      for cp in $child_pids; do
        local gkids
        gkids=$(ps --ppid "$cp" -o pid= 2>/dev/null || true)
        for gk in $gkids; do kill -TERM "$gk" 2>/dev/null || true; done
        kill -TERM "$cp" 2>/dev/null || true
      done
      kill -TERM "$pane_pid" 2>/dev/null || true
      for _ in $(seq 15); do
        tmux has-session -t lg_v2_kratos 2>/dev/null || break
        sleep 1
      done
    fi
    tmux kill-session -t lg_v2_kratos 2>/dev/null || true
    say "[$name] Kratos lg_v2_kratos stopped cleanly"
  fi

  # Clear OWNER lock locally and on Drive so Colab claims immediately without 45-min stale wait
  rm -f "$run_dir/OWNER"
  timeout 30 rclone deletefile "gdrive:socialdivine/fre/runs/$name/OWNER" 2>/dev/null || true
  timeout 30 rclone deletefile "gdrive:socialdivine/fre/live/$name/OWNER" 2>/dev/null || true

  # Flush Kratos's newest checkpoints (last.pt, best.pt, ckpt_p*.pt, log.jsonl, config.json) to Drive
  if [ -d "$run_dir" ]; then
    say "[$name] syncing Kratos checkpoints to Drive (live/ & runs/) before Colab resumes..."
    timeout 240 rclone copy "$run_dir" "gdrive:socialdivine/fre/live/$name" \
      --include 'last.pt' --include 'best.pt' --include 'ckpt_p*.pt' \
      --include 'config.json' --include 'log.jsonl' --exclude '*.tmp*' 2>/dev/null || true
    timeout 240 rclone copy "$run_dir" "gdrive:socialdivine/fre/runs/$name" \
      --include 'last.pt' --include 'best.pt' --include 'ckpt_p*.pt' \
      --include 'config.json' --include 'log.jsonl' --exclude '*.tmp*' 2>/dev/null || true
    say "[$name] handoff sync to Drive complete"
  fi
}

relaunch_job() {
  local sess_name="$1"
  local ckpt="$2"
  local name="$3"
  local samples="$4"
  local recipe="$5"
  local attempt="$6"

  local t0
  t0=$(date +%s)

  say "[$name] relaunch #$attempt starting: session=$sess_name recipe=$recipe ckpt=$ckpt samples=$samples"

  until [ "$ckpt" = "official" ] || timeout 30 rclone lsf "gdrive:socialdivine/fre/live/$ckpt" >/dev/null 2>&1; do
    say "[$name] waiting for $ckpt on Drive"
    sleep 120
  done

  local have_cmd
  have_cmd() { colab sessions </dev/null 2>/dev/null | grep -q "^\[$sess_name\]"; }

  local gpu_opts=("H100" "A100 --high-mem" "A100" "G4")
  until have_cmd; do
    if is_genuinely_done "$name"; then
      say "[$name] completed on Kratos while waiting for Colab GPU; skipping Colab acquisition"
      return 0
    fi
    local g out
    for g in "${gpu_opts[@]}"; do
      if is_genuinely_done "$name"; then
        say "[$name] completed on Kratos while waiting for Colab GPU; skipping Colab acquisition"
        return 0
      fi
      # shellcheck disable=SC2086
      out=$(timeout 400 colab new -s "$sess_name" --gpu $g </dev/null 2>&1 | tail -1)
      if have_cmd; then
        say "[$name] GRANTED $g on $sess_name"
        break 2
      fi
      say "[$name] $g unavailable: ${out:0:90}"
    done
    if [ $(( $(date +%s) - t0 )) -ge $(( MAX_H * 3600 )) ]; then
      say "[$name] ERROR: no GPU granted within ${MAX_H}h; giving up this relaunch"
      return 1
    fi
    sleep "$RETRY_S"
  done

  # Stop Kratos interim trainer (if running) and flush its latest checkpoint to Drive before Colab starts
  handoff_from_kratos "$name"

  local new_ep
  new_ep=$(colab sessions </dev/null 2>/dev/null | awk -v s="[$sess_name]" '$1 == s { print $2; exit }')
  if [ -n "$new_ep" ]; then
    printf '%s\n' "$new_ep" > "$PACK/endpoint_$name"
    say "[$name] recorded endpoint $new_ep"
  fi

  bash "$COLAB_DIR/drive_mount.sh" "$sess_name" || { say "[$name] ERROR: drive_mount.sh failed on $sess_name"; return 1; }

  local driver_local
  if [ "$recipe" = "v2" ]; then
    driver_local="$HERE/colab_lg_v2.sh"
  else
    driver_local="$COLAB_DIR/colab_pilot.sh"
  fi
  [ -f "$driver_local" ] || { say "[$name] ERROR: driver script missing: $driver_local"; return 1; }

  # Upload versioned driver script directly via rclone copyto (zero SSH-to-script race, never overwrites running scripts)
  local ts remote_rel drive_script
  ts=$(date -u +%Y%m%dT%H%M%SZ)
  remote_rel="code/colab_${recipe}_${name}_r${attempt}_${ts}.sh"
  rclone copyto "$driver_local" "gdrive:socialdivine/$remote_rel" \
    || { say "[$name] ERROR: rclone copyto failed for $remote_rel"; return 1; }
  drive_script="/content/drive/MyDrive/socialdivine/$remote_rel"
  say "[$name] uploaded versioned driver to gdrive:socialdivine/$remote_rel"

  local env_prefix="FRE_OWNER_STALE_MIN=45 PILOT_CKPT=$ckpt PILOT_NAME=$name PILOT_SAMPLES=$samples PILOT_DONE_MARK=PILOT_DONE_$name PILOT_FAST=1"
  if [ "$recipe" = "v2" ]; then
    env_prefix="$env_prefix PILOT_CROP=${PILOT_CROP:-768} PILOT_SHIFT_FRAC=${PILOT_SHIFT_FRAC:-0.40} PILOT_MAX_KP=${PILOT_MAX_KP:-2048} PILOT_P_NEG=${PILOT_P_NEG:-0.25}"
  fi
  # Wait up to 60s for Drive FUSE mount to reflect the newly uploaded versioned script before executing
  local launch_cmd="for i in \$(seq 30); do [ -f '$drive_script' ] && break; sleep 2; done; $env_prefix bash '$drive_script'"

  bash "$COLAB_DIR/selfstop_install.sh" "$sess_name" "PILOT_DONE_$name" 30 24 "$launch_cmd"
  local ss_rc=$?
  say "[$name] LAUNCHED ($recipe) on $sess_name (selfstop_install exit $ss_rc)"
  return "$ss_rc"
}

say "started (MAX_RELAUNCH=$MAX_RELAUNCH, SLEEP_S=$SLEEP_S, COLAB_DIR=$COLAB_DIR)"

while true; do
  sess=$(colab sessions </dev/null 2>&1)
  if ! printf '%s\n' "$sess" | grep -q -E "Hardware:|No active sessions"; then
    say "heartbeat: colab sessions failed (auth/network?): ${sess:0:200}; skipping round"
    sleep "$SLEEP_S"
    continue
  fi

  left=0
  alive_cnt=0
  done_cnt=0
  launching_cnt=0
  warn_cnt=0

  for j in "${JOBS[@]}"; do
    IFS='|' read -r S CK NAME N RECIPE <<<"$j"

    if is_genuinely_done "$NAME"; then
      done_cnt=$((done_cnt + 1))
      continue
    fi

    left=$((left + 1))

    if has_done_marker "$NAME" && ! has_done_event "$NAME"; then
      warn_cnt=$((warn_cnt + 1))
      say "WARNING PREMATURE_DONE [$NAME]: PILOT_DONE_$NAME exists on Drive WITHOUT event='done' in log.jsonl! Holding relaunch until stale marker is inspected/cleared."
      continue
    fi

    if [ -f "$PACK/external_owner_$NAME" ]; then
      alive_cnt=$((alive_cnt + 1))
      continue
    fi

    if find_session_endpoint "$sess" "$S" "$NAME" >/dev/null; then
      alive_cnt=$((alive_cnt + 1))
      continue
    fi

    if [ -f "$PACK/launching_$NAME" ] && kill -0 "$(cat "$PACK/launching_$NAME" 2>/dev/null)" 2>/dev/null; then
      launching_cnt=$((launching_cnt + 1))
      continue
    fi

    k=$(( $(cat "$PACK/relaunches_$NAME" 2>/dev/null || echo 0) + 1 ))
    if [ "$k" -gt "$MAX_RELAUNCH" ]; then
      warn_cnt=$((warn_cnt + 1))
      say "[$NAME] $MAX_RELAUNCH relaunches exhausted; leaving stopped (inspect $PACK/pilot_$NAME.log)"
      continue
    fi

    printf '%s\n' "$k" > "$PACK/relaunches_$NAME"
    rm -f "$PACK/endpoint_$NAME"
    say "[$NAME] VM gone and not done -> triggering relaunch $k/$MAX_RELAUNCH as ${S}-r${k} ($RECIPE)"
    (
      relaunch_job "${S}-r${k}" "$CK" "$NAME" "$N" "$RECIPE" "$k"
    ) >> "$PACK/pilot_$NAME.log" 2>&1 < /dev/null &
    printf '%s\n' "$!" > "$PACK/launching_$NAME"
    launching_cnt=$((launching_cnt + 1))
  done

  say "heartbeat: done=$done_cnt/3 alive=$alive_cnt launching=$launching_cnt remaining=$left warnings=$warn_cnt"

  if [ "$left" -eq 0 ]; then
    say "all 3 Option-A jobs genuinely done (marker + event='done' verified); exiting cleanly"
    exit 0
  fi

  sleep "$SLEEP_S"
done
