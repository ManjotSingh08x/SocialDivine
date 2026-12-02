#!/usr/bin/env bash
# Drive-method setup + training driver for ~/flame/fre_epipolar on ub (amritanshu_t@10.13.1.162).
# Strictly isolated inside ~/flame/fre_epipolar and pinned to CUDA_VISIBLE_DEVICES (default 1: RTX 6000 Ada 48 GB).
#
# Modes:
#   bash ub_setup_and_train_epipolar.sh setup   # build .venv, pull repo/derived/maps/bank from Drive, run unit tests
#   bash ub_setup_and_train_epipolar.sh train   # train lg_disk_epipolar_v1 -> lg_disk_epipolar_v2 on GPU 1, sync to Drive
#   bash ub_setup_and_train_epipolar.sh all     # setup followed by train
set -uo pipefail

MODE="${1:-all}"
GPU_ID="${GPU_ID:-1}"
BASE="$HOME/flame/fre_epipolar"
BIN="$BASE/bin"
RC="$BIN/rclone"
export RCLONE_CONFIG="$BASE/rclone.conf"
export PATH="$BIN:$BASE/.venv/bin:$PATH"

REPO="$BASE/SocialDivine"
CRE="$REPO/coarse-retrieval-explore"
ABL="$CRE/fine-retrieval-ablation"
FRE="$CRE/fine_retrieval_exp"
SAT="$REPO/refdata/satellite/cartosat3_pan"
DRONE="$REPO/refdata/drone/d1"
PROC="$CRE/processed_data"
BANK="$BASE/bank"
MAPS_ZIP="$BASE/drive/maps"
LOGS="$BASE/logs"
mkdir -p "$BASE" "$BIN" "$LOGS" "$BANK" "$MAPS_ZIP" "$BASE/drive/code" "$BASE/drive/data" "$BASE/tmp"

LOG_FILE="$LOGS/ub_${MODE}.log"
say() { printf '%s [ub_flame] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG_FILE"; }

do_setup() {
  say "=== PHASE 1: DRIVE-METHOD SETUP IN $BASE (GPU_ID=$GPU_ID) ==="
  [ -x "$RC" ] || { say "ABORT: missing $RC"; exit 1; }
  [ -f "$RCLONE_CONFIG" ] || { say "ABORT: missing $RCLONE_CONFIG"; exit 1; }

  # 1. Code from Drive (SocialDivine.bundle + overlay.tar)
  say "Pulling SocialDivine.bundle and overlay.tar from Drive..."
  "$RC" copyto gdrive:socialdivine/code/SocialDivine.bundle "$BASE/drive/code/SocialDivine.bundle" --update
  "$RC" copyto gdrive:socialdivine/code/overlay.tar "$BASE/drive/code/overlay.tar"
  if [ ! -d "$REPO/.git" ]; then
    git clone -q -b coarse-retreival-explore "$BASE/drive/code/SocialDivine.bundle" "$REPO"
  else
    git -C "$REPO" fetch -q "$BASE/drive/code/SocialDivine.bundle" coarse-retreival-explore
    git -C "$REPO" checkout -q -f -B coarse-retreival-explore FETCH_HEAD
  fi
  tar -C "$REPO" -xf "$BASE/drive/code/overlay.tar"
  say "Repo ready at $(git -C "$REPO" rev-parse --short HEAD) + overlay ($(tar -tf "$BASE/drive/code/overlay.tar" | wc -l) files)"

  # 2. Isolated Python 3.10 venv + CUDA PyTorch + project deps
  if [ ! -x "$BASE/.venv/bin/python" ]; then
    say "Creating isolated Python 3.10 venv at $BASE/.venv ..."
    /usr/bin/python3.10 -m venv "$BASE/.venv"
    "$BASE/.venv/bin/pip" install -q --upgrade pip wheel setuptools
  fi
  if ! "$BASE/.venv/bin/python" -c "import torch, kornia, lightglue, rasterio, pyproj, cv2, pandas" >/dev/null 2>&1; then
    say "Installing CUDA PyTorch + requirements into $BASE/.venv ..."
    "$BASE/.venv/bin/pip" install -q torch torchvision --index-url https://download.pytorch.org/whl/cu124
    "$BASE/.venv/bin/pip" install -q numpy pandas scipy matplotlib opencv-python-headless Pillow
    "$BASE/.venv/bin/pip" install -q -r "$ABL/colab/requirements-colab.txt"
  fi
  say "Python env verified: $(CUDA_VISIBLE_DEVICES=$GPU_ID "$BASE/.venv/bin/python" -c 'import torch, kornia, lightglue; print(torch.__version__, "cuda=", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", "kornia=", kornia.__version__)')"

  # 3. Derived data, coarse.tar, drone frames, sites, and 120-shard bank from Drive (parallel transfers!)
  mkdir -p "$SAT" "$DRONE" "$PROC/pyramid" "$PROC/models/splg" "$FRE/runs/sites" "$FRE/results/milestones" "$ABL/weights/torch"

  if [ ! -f "$CRE/.coarse_unpacked" ]; then
    say "Pulling & unpacking coarse.tar..."
    "$RC" copyto gdrive:socialdivine/data/coarse.tar "$BASE/drive/data/coarse.tar" --update
    tar -C "$CRE" -xf "$BASE/drive/data/coarse.tar"
    touch "$CRE/.coarse_unpacked"
  fi

  say "Syncing derived pyramid, splg models, drone d1, and sites from Drive..."
  "$RC" copy gdrive:socialdivine/derived/pyramid "$PROC/pyramid" --transfers 32 --checkers 32 --update
  "$RC" copy gdrive:socialdivine/derived/models/splg "$PROC/models/splg" --transfers 16 --update
  if [ "$(ls "$DRONE/frames" 2>/dev/null | wc -l)" -lt 500 ]; then
    "$RC" copy gdrive:socialdivine/derived/drone/d1 "$DRONE" --transfers 32 --checkers 32 --update
  fi
  "$RC" copy gdrive:socialdivine/fre/runs/sites "$FRE/runs/sites" --transfers 16 --update

  # 4. Pull & unpack the 4 Cartosat-3 GeoTIFFs (needed for milestone_eval.py)
  if [ "$(find "$SAT" -name '*.tif' -size +1G 2>/dev/null | wc -l)" -lt 4 ]; then
    say "Pulling Cartosat-3 satellite zips from Drive (~17 GB, parallel)..."
    "$RC" copy gdrive:socialdivine/maps "$MAPS_ZIP" --include '*.zip' --transfers 4 --retries 10 --drive-pacer-min-sleep 100ms --update
    say "Extracting satellite GeoTIFFs..."
    "$BASE/.venv/bin/python" "$ABL/colab/unpack_inputs.py" --drive "$BASE/drive" --repo "$REPO"
    rm -rf "$MAPS_ZIP"
  fi
  say "Satellite GeoTIFFs (>1G): $(find "$SAT" -name '*.tif' -size +1G 2>/dev/null | wc -l) files; Drone frames: $(ls "$DRONE/frames" 2>/dev/null | wc -l)"

  # 5. Pull 120-shard training bank from Drive (rate-limit-safe retries)
  n_bank=$(ls "$BANK"/shard_*.npz 2>/dev/null | wc -l)
  for attempt in 1 2 3 4 5; do
    [ "$n_bank" -ge 120 ] && break
    say "Syncing 120-shard training bank from Drive (attempt $attempt, $n_bank/120 present)..."
    "$RC" copy gdrive:socialdivine/fre/bank "$BANK" --include 'shard_*.npz' \
      --transfers 8 --checkers 8 --retries 10 --low-level-retries 20 --drive-pacer-min-sleep 100ms --update || true
    n_bank=$(ls "$BANK"/shard_*.npz 2>/dev/null | wc -l)
    [ "$n_bank" -ge 120 ] && break
    sleep 15
  done
  say "Training bank ready: $n_bank/120 shards"
  [ "$n_bank" -eq 120 ] || { say "ABORT: expected 120 bank shards, got $n_bank"; exit 1; }

  # 6. Pre-download DISK epipolar weights & LightGlue weights once cleanly
  cat > "$BASE/env.sh" <<EOF
export RCLONE_CONFIG="$BASE/rclone.conf"
export PATH="$BIN:$BASE/.venv/bin:\$PATH"
export CRE_SAT="$SAT"
export CRE_DRONE="$DRONE"
export CRE_PROCESSED="$PROC"
export PYTHONPATH="$CRE/fine_sweep:$ABL:\${PYTHONPATH:-}"
export TORCH_HOME="$ABL/weights/torch"
export FRE_LOCAL_CACHE="/tmp/fre_ms_cache_flame_ub"
EOF
  # shellcheck disable=SC1091
  source "$BASE/env.sh"
  mkdir -p "$FRE_LOCAL_CACHE"

  say "Pre-caching DISK epipolar + LightGlue weights in TORCH_HOME..."
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$BASE/.venv/bin/python" -c 'import lightglue as L; L.DISK(weights="epipolar", max_num_keypoints=16); L.DISK(weights="depth", max_num_keypoints=16); L.LightGlue(features="disk"); print("weights cached OK")'

  say "Running v2 & precision unit tests..."
  cd "$CRE"
  "$BASE/.venv/bin/pytest" fine_retrieval_v2/tests/test_v2_infra.py fine_retrieval_v2/tests/test_precision_exp.py -v 2>&1 | tee -a "$LOG_FILE"
  say "=== SETUP COMPLETE ==="
}

run_one_train() {
  local name="$1" recipe="$2" crop="$3" p_neg="$4" pbudget="${5:-0}"
  # shellcheck disable=SC1091
  source "$BASE/env.sh"
  export FRE_LOCAL_CACHE="/tmp/fre_ms_cache_flame_ub_${name}"
  mkdir -p "$FRE/runs/$name" "$FRE_LOCAL_CACHE"
  cd "$FRE"

  # Skip if already done on Drive
  if timeout 30 "$RC" lsf "gdrive:socialdivine/fre/runs/PILOT_DONE_${name}" 2>/dev/null | grep -q . && \
     timeout 45 "$RC" cat "gdrive:socialdivine/fre/live/${name}/log.jsonl" --tail 32000 2>/dev/null | grep -q '"event":[[:space:]]*"done"'; then
    say "[$name] already genuinely complete on Drive; skipping."
    return 0
  fi

  # Pull any existing checkpoint from Drive for seamless resume
  timeout 120 "$RC" copy "gdrive:socialdivine/fre/live/$name" "runs/$name" \
    --include 'last.pt' --include 'best.pt' --include 'ckpt_p*.pt' \
    --include 'config.json' --include 'log.jsonl' --update 2>/dev/null || true
  rm -f "runs/$name/OWNER"

  if [ -z "${SLURM_JOB_ID:-}" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU_ID"
  fi
  export FRE_VRAM_FRAC="0.75"
  export FRE_LOADER_WORKERS="12"
  export FRE_OWNER_STALE_MIN="45"
  export WORKERS="4"
  export THREADS="2"
  export FRE_SYNC_CMD="$RC copy {dir} gdrive:socialdivine/fre/live/{name} --exclude '*.tmp' --exclude '*.tmp.*' --exclude 'OWNER'"

  sync_bg() {
    [ -f "$FRE/runs/$name/log.jsonl" ] && timeout 45 "$RC" copyto "$FRE/runs/$name/log.jsonl" "gdrive:socialdivine/fre/runs/$name/log.jsonl" 2>/dev/null || true
    [ -f "$FRE/runs/$name/config.json" ] && timeout 45 "$RC" copyto "$FRE/runs/$name/config.json" "gdrive:socialdivine/fre/runs/$name/config.json" 2>/dev/null || true
    for dst in "gdrive:socialdivine/fre/results/milestones" "gdrive:socialdivine/fre/results_pilot/milestones"; do
      timeout 90 "$RC" copy "$FRE/results/milestones" "$dst" \
        --include "MS_${name}_*.json" \
        --include "gate_MS_${name}_*.csv" \
        --include "frames_MS_${name}_*.csv" \
        --exclude '*.tmp*' 2>/dev/null || true
    done
  }

  ( while true; do sleep 120; sync_bg; done ) &
  local spid=$!

  local args=(
    train.py lg
    --feature disk
    --extractor official
    --disk-weights epipolar
    --batch 16
    --pixel-budget "$pbudget"
    --samples 300000
    --crop "$crop"
    --bank "$BANK"
    --out "runs/$name"
  )
  if [ "$recipe" = "v2" ]; then
    args+=(
      --crop-shift-frac 0.40
      --max-kp-train 2048
      --p-neg "$p_neg"
      --subpixel
      --zero-pad
      --thermal-aug-v2
    )
  fi

  local tlog="$LOGS/train_${name}.log"
  say "[$name] STARTING (SLURM_JOB_ID=${SLURM_JOB_ID:-none} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-auto} recipe=$recipe crop=$crop p_neg=$p_neg batch=16 pbudget=$pbudget samples=300000) -> $tlog"
  "$BASE/.venv/bin/python" "${args[@]}" >> "$tlog" 2>&1
  local rc=$?

  while pgrep -f "[m]ilestone_eval.py.*${name}" >/dev/null 2>&1; do
    say "[$name] waiting for background milestone_eval..."
    sleep 60
  done

  kill "$spid" 2>/dev/null || true
  sync_bg
  timeout 180 "$RC" copy "$FRE/runs/$name" "gdrive:socialdivine/fre/live/$name" \
    --exclude '*.tmp' --exclude '*.tmp.*' --exclude 'OWNER' 2>/dev/null || true
  rm -rf "$FRE_LOCAL_CACHE" 2>/dev/null || true

  if [ "$rc" -eq 0 ]; then
    date -u +%FT%TZ | timeout 30 "$RC" rcat "gdrive:socialdivine/fre/runs/PILOT_DONE_${name}" 2>/dev/null || true
    say "[$name] COMPLETE! PILOT_DONE_${name} written to Drive."
  else
    say "[$name] FAILED (exit $rc); NOT writing PILOT_DONE_${name}"
    return "$rc"
  fi
}

wait_for_setup() {
  while tmux has-session -t flame_setup 2>/dev/null; do
    say "Waiting for flame_setup to finish 120/120 bank shards..."
    sleep 15
  done
  local nb
  nb=$(ls "$BANK"/shard_*.npz 2>/dev/null | wc -l)
  [ "$nb" -eq 120 ] || { say "ABORT: bank has $nb/120 shards after flame_setup"; exit 1; }
}

do_train() {
  say "=== PHASE 2: TRAINING EPIPOLAR V1 -> V2 ON GPU $GPU_ID (RTX 6000 Ada 48 GB) ==="
  run_one_train "lg_disk_epipolar_v1" "v1" "512" "0.0" "0" || exit $?
  run_one_train "lg_disk_epipolar_v2" "v2" "768" "0.05" "7000000" || exit $?
  say "=== ALL EPIPOLAR TRAINING RUNS COMPLETE ==="
}

case "$MODE" in
  setup)    do_setup ;;
  train)    do_train ;;
  train_v1) wait_for_setup && run_one_train "lg_disk_epipolar_v1" "v1" "512" "0.0" "0" ;;
  train_v2) wait_for_setup && run_one_train "lg_disk_epipolar_v2" "v2" "768" "0.05" "7000000" ;;
  all)      do_setup && do_train ;;
  *)        echo "Usage: $0 {setup|train|train_v1|train_v2|all}" >&2; exit 2 ;;
esac
