#!/usr/bin/env bash
# fine_retrieval_exp on Colab, in two phases on two runtimes (README.md "Running on Colab"). Everything persistent is
# on Drive (MyDrive/socialdivine/fre/), every step resumes, and each phase refuses to start twice on one VM.
#
#   bash run_colab.sh cpu     CPU runtime (no GPU billed): exclusion zone + camera model + coverage check, held-out
#                             validation pairs, the pair bank on every vCPU (mirrored shard by shard to Drive),
#                             lightglue weights into the Drive torch cache. Ends with fre/runs/CPU_DONE on Drive.
#   bash run_colab.sh gpu     GPU runtime (H100 / A100); can start while the bank is still rendering. In parallel:
#                             Track A  9.1 sweep on base DISK-LG (sweep.py all --arm F_disk): needs no bank
#                             Track B  gate 0 -> wait for CPU_DONE -> restore the bank -> stage 1 (DISK descriptor) and
#                                      stage 2 on the official descriptors concurrently -> gate 1a -> stage 2 on the
#                                      stage-1 descriptors -> gate 1b
#                             then Phase 2: the same sweep on every trained arm that passed gate 1b (in parallel).
#
# Run from bootstrap'ed runtimes (fine-retrieval-ablation/colab/bootstrap.sh). Logs: MyDrive/socialdivine/logs/fre_*.log
# Env: BANK_N (120000), BANK_PART (i/m: this runtime renders bank shards k % m == i; default 0/1), BUFFER_M (1000), WORKERS / THREADS (eval pool; default from the hardware), MODES ("adapter").
set -uo pipefail
FRE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CRE="$(dirname "$FRE")"
ABL="$CRE/fine-retrieval-ablation"
DRIVE="${DRIVE_ROOT:-/content/drive/MyDrive/socialdivine}"
LOGS_DRIVE="$DRIVE/logs"
LOGS="${FRE_LOGS_LOCAL:-/content/fre_logs}"   # written locally, copied to Drive every 60 s (rclone uploads on close)
BANK_LOCAL="${BANK_LOCAL:-/content/fre_bank}"
BANK_DRIVE="$DRIVE/fre/bank"
BANK_N="${BANK_N:-120000}"
BANK_PART="${BANK_PART:-$(cat "$DRIVE/fre/bank_part_$(hostname)" 2>/dev/null || echo 0/1)}"   # per-runtime file
BUFFER_M="${BUFFER_M:-1000}"
MODES="${MODES:-adapter}"
PHASE="${1:?usage: run_colab.sh cpu|gpu}"
mkdir -p "$LOGS" "$LOGS_DRIVE"
cp -n "$LOGS_DRIVE"/fre_*.log "$LOGS"/ 2>/dev/null || true      # continue earlier logs after a restart
( while true; do for f in "$LOGS"/*.log; do [ -f "$f" ] && cp -u "$f" "$LOGS_DRIVE"/ 2>/dev/null; done; sleep 60; done ) &
SYNC_PID=$!
trap 'for f in "$LOGS"/*.log; do cp -u "$f" "$LOGS_DRIVE"/ 2>/dev/null; done; kill $SYNC_PID 2>/dev/null' EXIT
[ -f "$ABL/colab/env.sh" ] && source "$ABL/colab/env.sh"
cd "$FRE"
exec 9>"/tmp/fre_$PHASE.lock"
flock -n 9 || { echo "run_colab.sh $PHASE already running on this VM"; exit 0; }
if [ "$PHASE" = cpu ]; then PLOG="$LOGS/fre_cpu_$(hostname).log"; else PLOG="$LOGS/fre_$PHASE.log"; fi   # cpu log is per host (shared Drive)
say() { echo "$(date -u '+%F %T') [fre-$PHASE] $*" | tee -a "$PLOG"; }
mark() { touch "$DRIVE/fre/runs/$1.done"; say "step $1 done"; }
done_() { [ -f "$DRIVE/fre/runs/$1.done" ]; }

case "$PHASE" in
cpu)
  say "CPU phase on $(hostname): $(nproc) vCPUs, $(free -g | awk '/Mem/{print $2}') GB RAM"
  if [ "${BANK_PART%%/*}" != 0 ]; then     # helper runtimes: part 0 owns sites / val pairs / weights
    say "part $BANK_PART: waiting for part 0 to finish sites + valpairs"
    until done_ sites && done_ valpairs; do sleep 60; done
  fi
  if ! done_ sites; then
    python3 train.py sites --buffer-m "$BUFFER_M" --check 300 2>&1 | tee -a "$LOGS/fre_sites.log" || exit 1
    python3 - <<'EOF' || exit 1
import json
c = json.load(open("runs/sites/check.json"))
assert c["no_gt_in_any_render"], c
print("coverage", c["alt_m_pct5_50_95"], c["query_gsd_pct5_50_95"], c["rejects"])
EOF
    mark sites
  fi
  if ! done_ valpairs; then
    python3 train.py valpairs --val-n 300 2>&1 | tail -1 | tee -a "$PLOG" && mark valpairs
  fi
  if ! done_ weights; then         # lightglue DISK / ALIKED / their LightGlue weights -> Drive torch cache
    python3 - <<'EOF' && mark weights
import lightglue as L
for f, E in (("disk", L.DISK), ("aliked", L.ALIKED)):
    E(max_num_keypoints=16); L.LightGlue(features=f)
print("weights cached")
EOF
  fi
  say "bank: $BANK_N pairs -> $BANK_LOCAL (mirror $BANK_DRIVE), part $BANK_PART"
  python3 train.py bank --n "$BANK_N" --out "$BANK_LOCAL" --mirror "$BANK_DRIVE" --part "$BANK_PART" \
    --workers "${BANK_WORKERS:-0}" 2>&1 \
    | tee -a "$LOGS/fre_bank_${BANK_PART/\//of}.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { say "bank failed"; exit 1; }
  python3 - "$BANK_DRIVE" "$BANK_N" <<'EOF' || { say "bank not complete yet (other parts still rendering?)"; exit 0; }
import glob, math, sys
d, n = sys.argv[1], int(sys.argv[2])
k = len(glob.glob(f"{d}/shard_*.npz"))
assert k >= math.ceil(n / 1000), f"{k} shards on Drive, need {math.ceil(n / 1000)}"
print(f"{k} shards on Drive")
EOF
  [ $? -eq 0 ] || exit 0
  date -u +%FT%TZ > "$DRIVE/fre/runs/CPU_DONE"
  say "CPU phase complete: switch to the GPU runtime and run: bash run_colab.sh gpu"
  ;;

gpu)
  # Starts as soon as the GPU runtime is bootstrapped, even while the CPU runtimes still render the bank: Track A (base
  # DISK-LG sweep) needs no bank; Track B waits for fre/runs/CPU_DONE, restores the bank, then trains (stage 1 and the
  # stage-2 control on the official descriptors run concurrently, each probing for its share of the VRAM).
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a "$LOGS/fre_gpu.log" || { say "no GPU"; exit 1; }
  read -r VRAM CPUS < <(python3 -c "import torch,os;print(int(torch.cuda.get_device_properties(0).total_memory/2**30), os.cpu_count())")
  LW=$(( CPUS / 4 > 2 ? CPUS / 4 : 2 ))                       # loader workers per training job (two can run at once)
  W_GPU=$(( VRAM * 3 / 10 / 3 )); W_CPU=$(( (CPUS - 2 * LW) / 2 ))
  W=$(( W_GPU < W_CPU ? W_GPU : W_CPU )); W=$(( W < 1 ? 1 : (W > 8 ? 8 : W) ))
  export WORKERS="${WORKERS:-$W}" THREADS="${THREADS:-2}" FRE_LOADER_WORKERS="${FRE_LOADER_WORKERS:-$LW}"
  say "GPU phase: ${VRAM} GB VRAM, $CPUS vCPUs -> eval pool $WORKERS x $THREADS threads, $LW loader workers per training job"

  train_desc() {      # $1 mode, $2 VRAM share
    done_ "desc_disk_$1" && return 0
    say "stage 1: disk $1 (VRAM share $2)"
    FRE_VRAM_FRAC=$2 python3 train.py desc --feature disk --mode "$1" --bank "$BANK_LOCAL" >> "$LOGS/fre_desc_disk_$1.log" 2>&1 \
      && mark "desc_disk_$1"
  }
  train_lg() {        # $1 extractor ("official" or a checkpoint), $2 tag, $3 VRAM share
    done_ "lg_disk_$2" && return 0
    say "stage 2: LightGlue on $2 (VRAM share $3)"
    FRE_VRAM_FRAC=$3 python3 train.py lg --feature disk --extractor "$1" --bank "$BANK_LOCAL" >> "$LOGS/fre_lg_disk_$2.log" 2>&1 \
      && mark "lg_disk_$2"
  }
  gate1a() {          # $1 mode
    local suf=""; [ "$1" = full ] && suf="_full"
    done_ "gate1a_$1" && return 0
    python3 exp.py gate --arms "F_disk,S1_disk$suf" --margin m0.10 >> "$LOGS/fre_gate1a.log" 2>&1 \
      && python3 gates.py 1a "S1_disk$suf" "$DRIVE/fre/runs/gate1a_$1" >> "$LOGS/fre_gate1a.log" 2>&1 \
      && mark "gate1a_$1"
  }

  track_b() {
    done_ gate0 || {
      # (pipefail: a failing valdesc is not masked by tail)
      python3 train.py valdesc --extractor disk 2>&1 | tail -1 >> "$LOGS/fre_gate0.log" \
        && python3 exp.py gate --arms F_disk --margin m0.10 >> "$LOGS/fre_gate0.log" 2>&1 && mark gate0; }
    [ -f "$DRIVE/fre/runs/CPU_DONE" ] || say "Track B: waiting for the bank (fre/runs/CPU_DONE, at most ${BANK_WAIT_H:-6} h)"
    local waited=0
    until [ -f "$DRIVE/fre/runs/CPU_DONE" ]; do
      sleep 60; waited=$((waited + 1))
      [ $waited -ge $(( ${BANK_WAIT_H:-6} * 60 )) ] && { say "Track B: no bank after ${BANK_WAIT_H:-6} h, skipping training"; return 1; }
    done
    python3 gates.py restore "$BANK_DRIVE" "$BANK_LOCAL" >> "$LOGS/fre_gpu.log" 2>&1
    local pids="" m suf arms
    for m in $MODES; do ( train_desc "$m" 0.35 && gate1a "$m" ) & pids="$pids $!"; done
    train_lg official official 0.35 & pids="$pids $!"
    wait $pids
    arms="F_disk"; ntrained=0
    [ -f runs/lg_disk_official/best.pt ] && { arms="$arms,M_disk_lg"; ntrained=$((ntrained + 1)); }
    pids=""
    for m in $MODES; do
      suf=""; [ "$m" = full ] && suf="_full"
      [ -f "$DRIVE/fre/runs/gate1a_${m}.pass" ] || { say "gate 1a failed for $m: no stage 2 on its descriptors"; continue; }
      train_lg "runs/desc_disk_$m/best.pt" "desc_disk_$m" 0.5 & pids="$pids $!"
    done
    [ -n "$pids" ] && wait $pids
    for m in $MODES; do
      suf=""; [ "$m" = full ] && suf="_full"
      [ -f "runs/lg_disk_desc_disk_$m/best.pt" ] && { arms="$arms,M_disk$suf"; ntrained=$((ntrained + 1)); }
    done
    if [ "$ntrained" -eq 0 ]; then
      say "gate 1b skipped: no trained arm (no runs/lg_disk_official/best.pt or runs/lg_disk_desc_disk_*/best.pt)"
    else
      done_ gate1b || {
        python3 exp.py gate --arms "$arms" --margin m0.10 >> "$LOGS/fre_gate1b.log" 2>&1 \
          && python3 gates.py 1b >> "$LOGS/fre_gate1b.log" 2>&1 \
          && mark gate1b; }
    fi
  }

  track_a() {
    done_ parity || {
      python3 exp.py run --split tune --arms F_disk --settings 4 --margins m0.05_g0.50 --limit 10 >> "$LOGS/fre_sweep.log" 2>&1
      python3 exp.py parity-fre 10 >> "$LOGS/fre_sweep.log" 2>&1 && mark parity || say "parity CHECK: see fre_sweep.log"; }
    done_ sweep_F_disk || { python3 sweep.py all --arm F_disk >> "$LOGS/fre_sweep.log" 2>&1 && mark sweep_F_disk; }
  }

  # FRE_TRACKS selects what this machine runs when the work is split across machines (default: everything here):
  #   "a"  Track A only (base DISK-LG sweep)        "b"  Track B (training, gates) + Phase 2       "a b" both
  TRACKS="${FRE_TRACKS:-a b}"
  TB=""
  case " $TRACKS " in *" b "*) track_b & TB=$! ;; esac
  case " $TRACKS " in *" a "*) track_a ;; esac
  [ -n "$TB" ] && wait $TB
  case " $TRACKS " in *" b "*) ;; *) say "Track A finished (FRE_TRACKS=$TRACKS)"; exit 0 ;; esac
  say "Phase 2: sweeps on the trained arms that passed gate 1b (in parallel)"
  pids=""
  for a in $(cat runs/gate1b_pass.txt 2>/dev/null); do
    done_ "sweep_$a" || { ( python3 sweep.py all --arm "$a" >> "$LOGS/fre_sweep_$a.log" 2>&1 && mark "sweep_$a" ) & pids="$pids $!"; }
  done
  [ -n "$pids" ] && wait $pids
  python3 exp.py report --split tune >> "$LOGS/fre_gpu.log" 2>&1
  while pgrep -f "milestone_eval.py" >/dev/null; do say "waiting for milestone evaluations"; sleep 60; done
  python3 analyze_milestones.py >> "$LOGS/fre_gpu.log" 2>&1 || true
  date -u +%FT%TZ > "$DRIVE/fre/runs/GPU_DONE"
  say "GPU phase complete"
  ;;
*) echo "usage: run_colab.sh cpu|gpu" >&2; exit 2 ;;
esac
