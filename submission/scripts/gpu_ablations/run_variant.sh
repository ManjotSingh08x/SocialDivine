#!/bin/bash
# One ablation of the deployed pipeline on the 440 held-out frames + paired comparison with the deployed baseline.
# Resumable: the frames run in 11 shards of 40 (ds_shards/sNN); a shard with frames.csv is done and skipped, so a
# restart repeats at most the shard that was interrupted. Job done = results/<name>.md exists.
# overrides/<name>.json holds the settings; a name containing "centred" also centres the retrieval descriptors
# (4-4_table_8_descriptor_centring.py fine: thermal mean from the 60 tuning frames, satellite mean per level).
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$here/../../.." && pwd)"
WORK="${FI_WORK:-$root/refdata/final_ironing}"  # data + results (git-ignored)
cd "$WORK"
n="$1"
[ -s "results/$n.md" ] && { echo "[$(date +%H:%M)] $n already done"; exit 0; }
export SD_MAP="$root/refdata/small_sat_area" SD_MODELS="$root/submission/models" SD_PREPROCESS="$root/submission/preprocess"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py="$root/.venv/bin/python"
echo "[$(date +%H:%M)] $n start ($(cat $here/overrides/$n.json))"
# Since the 7 Nov freeze, settings.py defaults are centring + fp16 + K = 16. These jobs were defined against the
# mid-term defaults, so the mid-term values go under each job's own overrides (4-4_table_8_descriptor_centring.py adds its own centring).
mkdir -p "results/$n"; merged="$WORK/results/$n/overrides_merged.json"
# a value "@path" is a path relative to submission/ (e.g. "@models/xoftr/weights_xoftr_840.ckpt"): weights ship with the package
$py -c 'import json,os,sys; b={"CENTRE_DESCRIPTORS": False, "XOFTR_BACKEND": "torch", "TOP_K": 8}; b.update(json.load(open(sys.argv[1]))); b={k: os.path.join(sys.argv[3], v[1:]) if isinstance(v, str) and v.startswith("@") else v for k, v in b.items()}; json.dump(b, open(sys.argv[2], "w"))' "$here/overrides/$n.json" "$merged" "$root/submission"
for s in ds_shards/s*; do
  out="results/$n/shards/$(basename "$s")"
  [ -s "$out/frames.csv" ] && continue
  if [[ "$n" == *centred* ]]; then
    cmd=("$py" "$here/4-4_table_8_descriptor_centring.py" fine "$s" "$out" means.npz)
  else
    cmd=("$py" "$root/submission/scripts/diagnose_stages.py" "$s" "$out" --limit 100000 --viz 0)
  fi
  SD_OVERRIDES="$merged" "${cmd[@]}" >> "results/$n.log" 2>&1 \
    || { echo "[$(date +%H:%M)] $n FAILED in $(basename "$s")"; exit 1; }
done
# merge the shards in shard order (= held-out order), then compare
$py - "$n" <<'PY'
import csv, glob, sys
n = sys.argv[1]
rows = []
for p in sorted(glob.glob(f"results/{n}/shards/s*/frames.csv")):
    with open(p, newline="") as f:
        rows += list(csv.DictReader(f))
with open(f"results/{n}/frames.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"merged {len(rows)} frames")
PY
$py "$here/4-4_table_8_paired_comparison.py" "results/$n/frames.csv" "results/$n" "$n $(cat $here/overrides/$n.json)" > "results/$n.compare.log" 2>&1 \
  && echo "[$(date +%H:%M)] $n done" || echo "[$(date +%H:%M)] $n FAILED in compare"
