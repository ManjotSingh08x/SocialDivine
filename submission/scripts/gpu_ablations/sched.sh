#!/bin/bash
# Workstation queue, resumable: run ./sched.sh again at any time (after a reboot, a crash or a kill) and it continues.
#   - a job is done when results/<name>.md exists; inside a job, finished 40-frame shards are skipped
#   - at most 2 pipeline runs on the GPU at once (~1.75 GB each); a per-job lock prevents running a job twice
#   - a job that fails twice is left out (results/<name>.fails counts failures)
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$here/../../.." && pwd)"
WORK="${FI_WORK:-$root/refdata/final_ironing}"  # data + results (git-ignored)
cd "$WORK"
mkdir -p locks results
JOBS=(n10_bf16 n12_centred_bf16_k12 n2_up125 n6_ckpt840 n3_k16 n13_centred_k16 n2_long800 oracle440 n15_centred_fp16_k16
      n2_up10)
running() { pgrep -fc "[d]iagnose_stages.py .*results/|[4]-4_table_8_descriptor_centring.py fine |[o]racle_fine.py .*results/"; }
pending() {
  for j in "${JOBS[@]}"; do
    [ -s "results/$j.md" ] && continue
    [ "$(cat "results/$j.fails" 2>/dev/null || echo 0)" -ge 2 ] && continue
    echo "$j"
  done
}
echo "[$(date +%H:%M)] sched start; pending: $(pending | tr '\n' ' ')"
while [ -n "$(pending)" ]; do
  started=0
  for j in $(pending); do
    pgrep -f "results/$j( |/|$)" >/dev/null && continue        # already running (this or an older queue)
    [ "$(running)" -ge 2 ] && break
    (
      flock -n 9 || exit 0
      if [ "$j" = oracle440 ]; then "$here/4-3_table_7_oracle_matcher.sh"; else "$here/run_variant.sh" "$j"; fi || echo $(( $(cat "results/$j.fails" 2>/dev/null || echo 0) + 1 )) > "results/$j.fails"
    ) 9>"locks/$j.lock" &
    started=1
    sleep 120  # let the new run allocate its GPU memory before counting again
  done
  [ "$started" = 0 ] && sleep 60
done
wait
echo "[$(date +%H:%M)] all done; failed: $(ls results/*.fails 2>/dev/null | tr '\n' ' ')"
