#!/usr/bin/env bash
# Laptop side. Launch the LightGlue pilot (colab_pilot.sh) on a billable Colab GPU once the stage-1 66 % checkpoint is
# on Drive. GPU priority H100 > A100 > G4, retried every RETRY_S (300) for up to MAX_H (6) hours.
#   setsid nohup bash colab/pilot_launch.sh > ~/.cache/socialdivine_colab_pack/pilot_launch.log 2>&1 &
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
S="${PILOT_SESSION:-fre-colab-pilot}"
CKPT="${PILOT_CKPT:-desc_disk_adapter/ckpt_p67.pt}"
RETRY_S="${RETRY_S:-300}"; MAX_H="${MAX_H:-6}"
say() { echo "$(date '+%F %T') pilot_launch: $*"; }
t0=$(date +%s)
until [ "$CKPT" = official ] || rclone lsf "gdrive:socialdivine/fre/live/$CKPT" >/dev/null 2>&1; do say "waiting for $CKPT on Drive"; sleep 120; done
say "$CKPT is on Drive"
have() { colab sessions </dev/null 2>/dev/null | grep -q "^\[$S\]"; }
P=~/.cache/socialdivine_colab_pack; mkdir -p $P
NAME="${PILOT_NAME:-lg_disk_pilot}"
until have; do
  for g in ${PILOT_GPUS:-"H100" "A100 --high-mem" "A100" "G4"}; do
    out=$(timeout 400 colab new -s $S --gpu $g </dev/null 2>&1 | tail -1)
    have && { say "GRANTED $g"; break 2; }
    say "$g: ${out:0:90}"
  done
  [ $(( $(date +%s) - t0 )) -ge $(( MAX_H * 3600 )) ] && { say "no GPU in $MAX_H h; giving up"; exit 1; }
  sleep "$RETRY_S"
done
colab sessions </dev/null 2>/dev/null | grep "^\[$S\]"
# the endpoint identifies the VM on any machine (session names are local to the CLI that created them)
colab sessions </dev/null 2>/dev/null | grep "^\[$S\]" | awk '{print $2}' > "$P/endpoint_$NAME"
bash "$here/drive_mount.sh" $S || { say "drive mount failed"; exit 1; }
# PILOT_UPLOAD=0 (kratos keeper): reuse the code already on Drive (upload.sh needs the laptop's git branch)
[ "${PILOT_UPLOAD:-1}" = 1 ] && { COLAB_SESSION=$S bash "$here/upload.sh" code | grep -E "uploaded|drive has" | tr '\n' ' '; echo; }
SCRIPT=/content/drive/MyDrive/socialdivine/code/colab_pilot_$NAME.sh   # own copy: never rewrite a script bash is running
ssh -F "$P/ssh_config_$S" -o BatchMode=yes colab-$S "cat > $SCRIPT" < "$here/colab_pilot.sh"
ssh -F "$P/ssh_config_$S" -o BatchMode=yes colab-$S "wc -c < $SCRIPT" </dev/null
bash "$here/selfstop_install.sh" $S "PILOT_DONE_$NAME" 30 24 \
  "FRE_OWNER_STALE_MIN=45 PILOT_CKPT=$CKPT PILOT_NAME=$NAME PILOT_SAMPLES=${PILOT_SAMPLES:-300000} PILOT_DONE_MARK=PILOT_DONE_$NAME bash $SCRIPT"
say "LAUNCHED pilot on $S (selfstop_install exit $?)"
