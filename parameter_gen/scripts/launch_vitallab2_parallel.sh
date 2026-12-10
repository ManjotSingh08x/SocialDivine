#!/usr/bin/env bash
# Dynamic work-stealing 12-worker parallel GPU launcher for parameter_gen/ on vitallab2.
# Spawns SLOTS_PER_GPU (default 3) workers per idle 48 GB GPU across GPUs 0,1,2,3
# (skipping any GPU with >4096 MiB already used by teammates).
set -euo pipefail

PG="/var/tmp/sd_param_gen"
PY="/home/vineet51005/socialdivine/.conda_sd/bin/python"
SUB="/var/tmp/sd_dahisar/sandbox_low_alt/submission_t13_6065abc"
MANIFEST="$PG/manifests/frozen_arms_manifest.json"
LOCKDIR="$PG/queue_locks"
LOGDIR="$PG/logs/workers"
SLOTS_PER_GPU="${SLOTS_PER_GPU:-3}"

mkdir -p "$LOCKDIR" "$LOGDIR" "$PG/results/pokhran_test400" "$PG/results/dahisar_test400" "$PG/results/stress_test"

# Build the PRIORITY-ORDERED task list so headline bundles & top non-transferable parameters finish FIRST
# (streaming immediate conclusions within ~10 min while universal p=1.0 params are skipped entirely).
$PY - "$MANIFEST" "$PG/task_queue.txt" << 'PY'
import json, sys
from pathlib import Path
m = json.loads(Path(sys.argv[1]).read_text())
valid = {site: {a["arm_id"] for a in m["arms_by_site"][site]} for site in ("dahisar", "pokhran")}

PRIORITY_ORDER = [
    # Tier 1 (First ~10 min, 12 concurrent GPU slots): Headline Bundles + Query Mean Transfer
    "A23_all_pokhran_bundle",
    "A25_all_map_derivable_syn_bundle",
    "A24_all_dahisar_bundle",
    "A01_qmean_cross_site",
    "A03_qmean_syn_ind",
    "A02_qmean_uncentred",
    # Tier 2 (Next ~10 min): Rerank Weights + DSMAC Interleave + DSMAC GSD
    "A14_rerank_pok",
    "A17_rerank_syn_ind",
    "A15_rerank_dah",
    "A12_interleave_8",
    "A13b_interleave_syn_ind",
    "A08_dsmac_gsd_32",
    # Tier 3 (Next ~10 min): DSMAC Sweep + Fine Gates + Single-Frame DEM Rule
    "A10_sweep_k_1",
    "A11_sweep_k_3",
    "A11b_sweep_k_syn_ind",
    "A18_s1_thr_40",
    "A18b_s1_thr_syn_ind",
    "A21_verify_occ_025",
    "A21b_occ_syn_ind",
    "A22b_alt_tol_single_frame_dem",
    "A22_verify_alt_tol_010",
    # Tier 4 (Final ~8 min): Remaining Sensor & Secondary Controls
    "A07_b3_before_caevl_on",
    "A06_canny_pok",
    "A04_alpha_pok",
    "A05_alpha_dah",
    "A13_interleave_26",
    "A16_rerank_equal",
]

lines = []
seen = set()
for arm_id in PRIORITY_ORDER:
    for site in ("dahisar", "pokhran"):
        if arm_id in valid[site]:
            lines.append(f"{site} {arm_id} test400")
            seen.add((site, arm_id))
# Append any remaining arms from manifest not explicitly listed
for site in ("dahisar", "pokhran"):
    for a in m["arms_by_site"][site]:
        if (site, a["arm_id"]) not in seen:
            lines.append(f"{site} {a['arm_id']} test400")
# Append Dahisar seed=69 perturbed-prior stress tests right after Tier 4
for arm_id in ("A25_all_map_derivable_syn_bundle", "A23_all_pokhran_bundle", "A17_rerank_syn_ind", "A01_qmean_cross_site"):
    lines.append(f"dahisar {arm_id} seed69_test400")

Path(sys.argv[2]).write_text("\n".join(lines) + "\n")
print(f"Queued {len(lines)} priority-ordered held-out test400 tasks (universal p=1.0 skipped) -> {sys.argv[2]}")
PY

# Write the work-stealing worker loop script
cat > "$PG/scripts/gpu_slot_loop.sh" << 'EOF'
#!/usr/bin/env bash
set -uo pipefail
GPU="$1"
SLOT="$2"
PG="/var/tmp/sd_param_gen"
PY="/home/vineet51005/socialdivine/.conda_sd/bin/python"
SUB="/var/tmp/sd_dahisar/sandbox_low_alt/submission_t13_6065abc"
MANIFEST="$PG/manifests/frozen_arms_manifest.json"
LOCKDIR="$PG/queue_locks"
LOG="$PG/logs/workers/gpu${GPU}_slot${SLOT}.log"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GDAL_NUM_THREADS=1

echo "[$(date -Iseconds)] START gpu=${GPU} slot=${SLOT}" >> "$LOG"
while read -r SITE ARM_ID SPLIT_TAG; do
  [ -z "$SITE" ] && continue
  KEY="${SITE}__${SPLIT_TAG}__${ARM_ID}"
  if [ "$SPLIT_TAG" = "seed69_test400" ]; then
    OUTDIR="$PG/results/stress_test"
    SPLIT_DIR="/var/tmp/sd_dahisar/sandbox_low_alt/splits_strat_seed69/dahisar_strat_test400"
    SUM_FILE="$OUTDIR/summary_${SITE}_test400_${ARM_ID}.json"
  elif [ "$SITE" = "pokhran" ]; then
    OUTDIR="$PG/results/pokhran_test400"
    SPLIT_DIR="/var/tmp/sd_pokhran_port/splits_strat_v2/pokhran_strat_test400"
    SUM_FILE="$OUTDIR/summary_${SITE}_test400_${ARM_ID}.json"
  else
    OUTDIR="$PG/results/dahisar_test400"
    SPLIT_DIR="/var/tmp/sd_dahisar/sandbox_low_alt/splits_strat_v2/dahisar_strat_test400"
    SUM_FILE="$OUTDIR/summary_${SITE}_test400_${ARM_ID}.json"
  fi

  # Skip if already completed
  if [ -f "$SUM_FILE" ]; then
    continue
  fi
  # Atomic mkdir lock so exactly one worker claims each task
  if ! mkdir "$LOCKDIR/$KEY.lock" 2>/dev/null; then
    continue
  fi

  if [ "$SITE" = "pokhran" ]; then
    STORE="/var/tmp/sd_pokhran_port/artefacts_caevl"
    MAPD="/var/tmp/sd_pokhran_port/artefacts_caevl/map"
    MODS="/var/tmp/sd_pokhran_port/pokhran_models"
  else
    STORE="/var/tmp/sd_dahisar/sandbox_low_alt/store_ft_lg100"
    MAPD="/var/tmp/sd_dahisar/store_ft/map"
    MODS="/var/tmp/sd_dahisar/models"
  fi

  echo "[$(date -Iseconds)] CLAIMED $KEY on gpu=${GPU} slot=${SLOT}" >> "$LOG"
  $PY -u "$PG/scripts/run_param_gen_worker.py" \
    --manifest "$MANIFEST" \
    --site "$SITE" \
    --arm-id "$ARM_ID" \
    --submission-dir "$SUB" \
    --store-dir "$STORE" \
    --map-dir "$MAPD" \
    --models-dir "$MODS" \
    --split-dir "$SPLIT_DIR" \
    --out-dir "$OUTDIR" \
    >> "$PG/logs/workers/${KEY}.log" 2>&1
  RC=$?
  echo "[$(date -Iseconds)] FINISHED $KEY rc=${RC} on gpu=${GPU} slot=${SLOT}" >> "$LOG"
  if [ "$RC" -ne 0 ]; then
    rmdir "$LOCKDIR/$KEY.lock" 2>/dev/null || true
  fi
done < "$PG/task_queue.txt"
echo "[$(date -Iseconds)] WORKER DONE gpu=${GPU} slot=${SLOT}" >> "$LOG"
EOF
chmod +x "$PG/scripts/gpu_slot_loop.sh"

# Discover idle GPUs (< 4096 MiB used) and verify CUDA on each
ELIGIBLE=()
while IFS=, read -r GIDX MEM_USED; do
  GIDX=$(echo "$GIDX" | xargs)
  MEM_USED=$(echo "$MEM_USED" | awk '{print $1}')
  if [ "$MEM_USED" -lt 4096 ]; then
    if CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GIDX" "$PY" -c "import torch; torch.zeros(4,device='cuda')" 2>/dev/null; then
      ELIGIBLE+=("$GIDX")
    fi
  fi
done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader)

echo "Eligible idle GPUs: ${ELIGIBLE[*]} (launching ${SLOTS_PER_GPU} workers/GPU = $((${#ELIGIBLE[@]} * SLOTS_PER_GPU)) total)"
for G in "${ELIGIBLE[@]}"; do
  for S in $(seq 1 "$SLOTS_PER_GPU"); do
    SESS="sd_pg_g${G}_s${S}"
    tmux kill-session -t "$SESS" 2>/dev/null || true
    tmux new-session -d -s "$SESS" "bash $PG/scripts/gpu_slot_loop.sh $G $S"
    sleep 1
  done
done
tmux ls | grep sd_pg_g || true
