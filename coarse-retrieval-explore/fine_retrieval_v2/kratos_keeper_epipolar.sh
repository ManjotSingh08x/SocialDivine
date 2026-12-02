#!/usr/bin/env bash
# Persistent Kratos Colab keeper for the two DISK("epipolar") LightGlue training runs:
#   1) lg_disk_epipolar_v1  (exact v1 recipe: crop 512, p_neg 0.0, batch 16, pixel_budget 7000000)
#   2) lg_disk_epipolar_v2  (tuned v2 recipe: crop 768, shift 0.40, max_kp 2048, p_neg 0.05, subpixel, zero-pad, thermal-aug-v2, batch 16, pixel_budget 7000000)
#
# Never trains on Kratos. Cycles Colab GPU tiers in user-preferred order:
#   H100 -> G4 -> A100 --high-mem -> A100
# Uses PILOT_SKIP_TESTS=1 (~18 min startup) and explicit batch/pixel_budget (no autotune OOM).
set -uo pipefail

export PATH="$HOME/bin:$HOME/.local/bin:$PATH"
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
COLAB_DIR="$HOME/social/colab"
PACK="$HOME/.cache/socialdivine_colab_pack"
mkdir -p "$PACK"
LOG_FILE="$PACK/epipolar_keeper.log"

SLEEP_S="${SLEEP_S:-300}"
TIER_TIMEOUT="${TIER_TIMEOUT:-240}"

# session_prefix | run_name | recipe | crop | p_neg
JOBS=(
  "fre-colab-epi-v1|lg_disk_epipolar_v1|v1|512|0.0"
  "fre-colab-epi-v2|lg_disk_epipolar_v2|v2|768|0.05"
)

say() { printf '%s epipolar_keeper: %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG_FILE"; }

is_done() {
  local name="$1"
  timeout 30 rclone lsf "gdrive:socialdivine/fre/runs/PILOT_DONE_${name}" 2>/dev/null | grep -q . || return 1
  timeout 45 rclone cat "gdrive:socialdivine/fre/live/${name}/log.jsonl" --tail 32000 2>/dev/null | grep -q '"event":[[:space:]]*"done"' && return 0
  return 1
}

find_session() {
  local sess_out="$1"
  local prefix="$2"
  printf '%s\n' "$sess_out" | awk -v p="$prefix" '$0 ~ "^\\[" p "(-r[0-9]+)?\\] " { print $1; exit }' | tr -d '[]'
}

try_launch() {
  local prefix="$1" name="$2" recipe="$3" crop="$4" p_neg="$5"
  local attempt_file="$PACK/epi_attempt_${name}"
  local attempt=$(( $(cat "$attempt_file" 2>/dev/null || echo 0) + 1 ))
  local sess="${prefix}-r${attempt}"

  say "[$name] attempting GPU grant for $sess (recipe=$recipe crop=$crop p_neg=$p_neg)"
  local granted=""
  for g in "H100" "G4" "A100 --high-mem" "A100"; do
    # shellcheck disable=SC2086
    local out
    out=$(timeout "$TIER_TIMEOUT" colab new -s "$sess" --gpu $g </dev/null 2>&1 | tail -n 2)
    if colab sessions </dev/null 2>/dev/null | grep -q "^\[$sess\]"; then
      granted="$g"
      say "[$name] GRANTED $g on $sess!"
      break
    fi
    say "[$name] $g unavailable: ${out:0:110}"
  done

  if [ -z "$granted" ]; then
    say "[$name] no Colab GPU available this round; will retry after ${SLEEP_S}s"
    return 1
  fi

  printf '%d\n' "$attempt" > "$attempt_file"

  if ! bash "$COLAB_DIR/drive_mount.sh" "$sess" >> "$LOG_FILE" 2>&1; then
    say "[$name] ERROR: drive_mount.sh failed on $sess"
    return 1
  fi

  local ts remote_rel drive_script
  ts=$(date -u +%Y%m%dT%H%M%SZ)
  remote_rel="code/colab_${recipe}_${name}_r${attempt}_${ts}.sh"
  rclone copyto "$HERE/colab_lg_v2.sh" "gdrive:socialdivine/${remote_rel}" \
    || { say "[$name] ERROR: failed to upload driver"; return 1; }
  drive_script="/content/drive/MyDrive/socialdivine/${remote_rel}"

  local env_prefix="FRE_OWNER_STALE_MIN=45 PILOT_RECIPE=${recipe} PILOT_SKIP_TESTS=1 PILOT_CKPT=official PILOT_NAME=${name} PILOT_DISK_WEIGHTS=epipolar PILOT_BATCH=16 PILOT_PIXEL_BUDGET=7000000 PILOT_SAMPLES=300000 PILOT_DONE_MARK=PILOT_DONE_${name} PILOT_FAST=1 PILOT_CROP=${crop}"
  if [ "$recipe" = "v2" ]; then
    env_prefix="${env_prefix} PILOT_SHIFT_FRAC=0.40 PILOT_MAX_KP=2048 PILOT_P_NEG=${p_neg}"
  fi
  local launch_cmd="for i in \$(seq 30); do [ -f '${drive_script}' ] && break; sleep 2; done; ${env_prefix} bash '${drive_script}'"

  bash "$COLAB_DIR/selfstop_install.sh" "$sess" "PILOT_DONE_${name}" 30 24 "$launch_cmd" >> "$LOG_FILE" 2>&1
  local rc=$?
  say "[$name] LAUNCHED ($recipe on $granted) in $sess (selfstop_install exit=$rc)"
  return "$rc"
}

say "started persistent epipolar keeper (priority: H100 > G4 > A100 --high-mem > A100, retry=${SLEEP_S}s)"

while true; do
  sess_out=$(colab sessions </dev/null 2>&1)
  if ! printf '%s\n' "$sess_out" | grep -q -E "Hardware:|No active sessions"; then
    say "colab sessions check failed: ${sess_out:0:150}; sleeping ${SLEEP_S}s"
    sleep "$SLEEP_S"
    continue
  fi

  done_cnt=0
  alive_cnt=0
  for job in "${JOBS[@]}"; do
    IFS='|' read -r prefix name recipe crop p_neg <<< "$job"
    if is_done "$name"; then
      done_cnt=$((done_cnt + 1))
      continue
    fi
    active=$(find_session "$sess_out" "$prefix")
    if [ -n "$active" ]; then
      alive_cnt=$((alive_cnt + 1))
      say "[$name] alive in $active"
      continue
    fi
    try_launch "$prefix" "$name" "$recipe" "$crop" "$p_neg" || true
    sess_out=$(colab sessions </dev/null 2>&1 || true)
  done

  say "heartbeat: done=${done_cnt}/2 alive=${alive_cnt}"
  if [ "$done_cnt" -ge 2 ]; then
    say "BOTH lg_disk_epipolar_v1 and lg_disk_epipolar_v2 are COMPLETE! Exiting keeper."
    exit 0
  fi
  sleep "$SLEEP_S"
done
