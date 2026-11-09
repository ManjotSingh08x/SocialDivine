#!/usr/bin/env bash
# Assemble (or update) ~/mideval on the Jetson from this checkout. Run on the workstation, from the repo root:
#   bash mideval/make_mideval.sh [HOST]          (default box@white.goose-salary.ts.net)
#
# Copies: the tracked + new source files of submission/, tools/dinov3/, zero_shot_mean_ranking/, the fine-tuning
# docs, and mideval/{README.md,smoke.sh,full.sh} to ~/mideval's root; the fine-tuned model
# (submission/models/finetuned/, git-ignored); the small inputs of the ablations (refdata/final_ironing: frame lists,
# base embeddings, centring means, colour-tile tokens) and the frame lists for the harness (submission/runs/).
# On the box, read-only from other folders: code/XoFTR and preprocess/ from ~/sd_submission, XoFTR 840 from
# ~/SocialDivine, then sat_means.npz is written into the preprocess copy. Data are symlinks to ~/dataset.
# Models already in ~/mideval/submission/models (dinov3, xoftr 640, encoders/) are kept. Nothing runs on the GPU.
set -euo pipefail
host="${1:-box@white.goose-salary.ts.net}"
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
R() { for i in 1 2 3 4 5; do ssh -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 "$host" "$@" && return 0; echo "ssh retry $i" >&2; sleep 5; done; return 1; }
T() { for i in 1 2 3 4 5; do tar cz "$@" | ssh -o ConnectTimeout=10 -o ServerAliveInterval=15 "$host" 'cd ~/mideval && tar xz' && return 0; echo "copy retry $i" >&2; sleep 5; done; return 1; }

echo "== source files"
R 'mkdir -p ~/mideval'
git ls-files -co --exclude-standard submission tools/dinov3 zero_shot_mean_ranking fine_tuning/finetune.md fine_tuning/repro_tile_retrieval.sh \
  | while read -r f; do [ -f "$f" ] && echo "$f"; done | grep -v '/__pycache__/' > /tmp/mideval_files.$$
T -T /tmp/mideval_files.$$; rm -f /tmp/mideval_files.$$
T -C mideval README.md smoke.sh full.sh
T --transform 's,^refdata/team_kit,team_kit,' refdata/team_kit/harness refdata/team_kit/interface refdata/team_kit/tools refdata/team_kit/base refdata/team_kit/README.md

echo "== fine-tuned model (ships with the build)"
T submission/models/finetuned

echo "== ablation inputs (small; frame lists, base embeddings, centring means, colour-tile tokens)"
F=refdata/final_ironing
T $F/emb_heldout.npz $F/emb_tune.npz $F/means.npz $F/work_bands/*.npy $F/work_bands/*.json \
  $(find $F/ds_heldout $F/ds_tune $F/ds_shards -name metadata.csv) refdata/devset_offset/metadata.csv
S=/tmp/mideval_runs.$$; rm -rf $S; mkdir -p $S/submission/runs/{devset_heldout,devset_tune60,smoke5,t_test}
cp $F/ds_heldout/metadata.csv $S/submission/runs/devset_heldout/
cp $F/ds_tune/metadata.csv $S/submission/runs/devset_tune60/
head -6 $F/ds_heldout/metadata.csv > $S/submission/runs/smoke5/metadata.csv
.venv/bin/python - $F/ds_heldout/metadata.csv $S/submission/runs/t_test/metadata.csv <<'EOF'
import csv, sys
# 4 frames answered at T = 29 but not at T = 40, and 2 answered at both (the Orin run of 7-8 Nov)
pick = ["6daf1d3db9b9481badc7c8885baf28b7.png", "a6cc93105b1d4f4eb63b89f9c2bf03a6.png", "72a70b33be444dacaa0ceb96a19fcad5.png",
        "43507064a8e340c79ae5793fc5f458e1.png", "9053fd836a714cdc880ff0267d0607ed.png", "0abd483ed91644199348690a513bee61.png"]
rows = {r["filename"]: r for r in csv.DictReader(open(sys.argv[1]))}
with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(next(iter(rows.values())))); w.writeheader(); w.writerows(rows[p] for p in pick)
EOF
T -C $S submission/runs; rm -rf $S

echo "== on the box: build models, preprocess, XoFTR code, data links, Python, pylib"
R 'set -e; M=~/mideval; S=$M/submission
[ -d $S/code/XoFTR ] || cp -a ~/sd_submission/code/XoFTR $S/code/
mkdir -p $S/models/xoftr
[ -f $S/models/dinov3/model.safetensors ] || cp -a ~/sd_submission/models/dinov3 $S/models/
[ -f $S/models/xoftr/weights_xoftr_640.ckpt ] || cp -a ~/sd_submission/models/xoftr/weights_xoftr_640.ckpt $S/models/xoftr/
[ -f $S/models/xoftr/weights_xoftr_840.ckpt ] || cp -a ~/SocialDivine/pipeline/fine_matching/weights/weights_xoftr_840.ckpt $S/models/xoftr/
if [ ! -f $S/preprocess/tokens.npy ]; then mkdir -p $S/preprocess; cp -a ~/sd_submission/preprocess/. $S/preprocess/; fi
ln -sfn ~/uav_env $M/.venv
cd $S && $M/.venv/bin/python -c "import sys, numpy as np; sys.path.insert(0, \"code\"); from sd import centring
t = np.load(\"preprocess/tiles.npy\"); k = np.load(\"preprocess/tokens.npy\", mmap_mode=\"r\")
lv, m = centring.write_sat_means(\"preprocess\", t, k); print(\"sat_means.npz:\", m.shape)"
mkdir -p $M/refdata $M/runs
ln -sfn ~/dataset/images $M/refdata/images; ln -sfn ~/dataset/small_sat_area $M/refdata/small_sat_area
for d in $M/refdata/devset_offset $M/refdata/final_ironing/ds_heldout $M/refdata/final_ironing/ds_tune $M/refdata/final_ironing/ds_shards/s* \
         $S/runs/devset_heldout $S/runs/devset_tune60 $S/runs/smoke5 $S/runs/t_test; do
  rm -rf $d/images; ln -s ~/dataset/images $d/images; done
mkdir -p $M/refdata/final_ironing/results
[ -d $M/pylib/_pytest ] || $M/.venv/bin/python -m pip install -q --target $M/pylib pytest 2>&1 | grep -v notice || true
chmod +x $M/smoke.sh $M/full.sh; find $M -name __pycache__ -prune -exec rm -rf {} +
echo; du -sh $S/models/* $S/preprocess $M/pylib 2>/dev/null || true; echo "~/mideval: $(du -sh $M | cut -f1)"'
echo "done: $host:~/mideval"
