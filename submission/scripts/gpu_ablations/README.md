# GPU ablations of the submission (440 held-out frames, accuracy only)

The scripts that produced the GPU accuracy results behind the frozen design (centring, K replay, matching resolution,
checkpoint, bands, precision, descriptor choice, early stop, oracle matcher), tracked in git. Their data and
results are not: everything is read from and written to `WORK` (env `FI_WORK`, default `refdata/final_ironing`,
git-ignored): `ds_heldout/`, `ds_tune/`, `ds_shards/`, `emb_*.npz`, `means.npz`, `weights/`, `results/`, `locks/`.
Run from anywhere; the scripts `cd` into `WORK`. Nothing here runs on the Jetson.

**Since the 7 Nov freeze, `settings.py` defaults are the frozen design** (centring, fp16 XoFTR, K = 16).
`run_variant.sh` puts the mid-term values (no centring, fp32, K = 8) under each
job's `overrides/<name>.json`, so a job measures what its name says against the mid-term baseline; `4-4_table_8_descriptor_centring.py
fine` switches the submission's own centring off before adding its own.

Extra tools:
- `4-4_table_8_descriptor_centring.py thermal-json WORK/means.npz OUT.json` regenerates `submission/code/sd/thermal_mean.json` (byte-identical).
- `4-1_table_3_level_rule.py`: tile level rule, nearest (deployed) vs cover (CPU only).
- `4-1_text_finetune_retrieval.py`: the fine-tuned DINOv3 (`fine_tuning/`) on this protocol, paired against the deployed retrieval.
- `4-1_text_similarity_calibration.py`: the Kaggle similarity-calibration notebook on our data and code (grey tiles,
  base and fine-tuned; `FT_WEIGHTS` at the top picks the weights, a missing file skips the fine-tuned part).

## Resume after a reboot, crash or kill

```bash
setsid nohup submission/scripts/gpu_ablations/sched.sh >> refdata/final_ironing/results/sched.log 2>&1 < /dev/null &
```

`sched.sh` is safe to start at any time, also twice:
- a job is finished when `results/<name>.md` exists, and is skipped;
- each job runs the 440 held-out frames in 11 shards of 40 (`ds_shards/s00..s10`); finished shards
  (`results/<name>/shards/sNN/frames.csv`) are skipped, so a restart repeats at most the interrupted shard
  (about 5-10 min per running job);
- a lock per job (`locks/<name>.lock`) stops the same job from running twice;
- at most 2 pipeline runs share the GPU (each ~1.75 GB of the 6 GB);
- a job that fails twice is skipped (`results/<name>.fails`); delete that file to retry it.

Progress: `tail results/sched.log`, `tail -1 results/<name>.log`, `ls results/<name>/shards`.

## Jobs (overrides/<name>.json; names with "centred" also centre the retrieval descriptors)

| job | setting(s) | question |
|---|---|---|
| n10_bf16 | XoFTR bf16 autocast | accuracy cost of bf16 (E13/E20) |
| n12_centred_bf16_k12 | centring + bf16 + TOP_K 12 | candidate next configuration |
| n2_up125 | MATCH_UPSAMPLE 1.25 | matching resolution (E10) |
| n6_ckpt840 | XoFTR 840 checkpoint, rest as submitted | checkpoint (E9) |
| n3_k16 | TOP_K 16 (replay K = 8, 12, 16) | number of candidates (E8) |
| n13_centred_k16 | centring + TOP_K 16 | centring and K together |
| n2_long800 | MATCH_LONG_SIDE 800 | crop size (E10) |
| oracle440 | `4-3_table_7_oracle_matcher.sh`: the 20-frame E10 oracle sweep (6 variants) on 440 frames; one GPU slot; summary only when all variants ran | matching alone, retrieval removed (E10) |
| n14_fp16_k16 | XoFTR fp16 autocast + TOP_K 16 | fits the Orin 24 s limit; K replay with `4-2_table_5_candidate_replay.py --orin fp16_k8` |
| n15_centred_fp16_k16 | centring + fp16 + TOP_K 16 | candidate next configuration |
| n2_margin035 | CROP_MARGIN_TILES 0.35 | crop margin (D8) |
| n6_ckpt840_native | 840 checkpoint, camera GSD, crop <= 840 | checkpoint at its own best settings (E9) |
| n11_fp16 | XoFTR fp16 autocast | is fp16 safe for XoFTR |
| n2_up10 | MATCH_UPSAMPLE 1.0 | matching resolution (E10); first run was unsharded |

Each finished job: `results/<name>.md` (paired comparison with the deployed baseline
`refdata/diagnostics/heldout440/frames.csv`: serve points, causes, replay with 2-fold CV, altitude bands),
`results/<name>.json`, `results/<name>_points_vs_T.png`, merged `results/<name>/frames.csv`.

The XoFTR 840 checkpoint is `weights/weights_xoftr_840.ckpt`, copied from the Jetson
(`~/SocialDivine/pipeline/fine_matching/weights/`), sha256 9b56ca3b...4f3f, same as the source.

## Finished earlier (not in the queue)

retrieval.md (centring, retrieval only), fine.md (centring end to end), bands.md, precision.md (N5),
descriptor_eval.csv (N4), n7_early_stop.md (N7).

## Removed from the queue (16:47, user's call)

n14_fp16_k16 (stopped on its last shard; centring is kept, so only the centred run matters), n16_thr02,
n6_ckpt840_native, n11_fp16 (fp16 K = 8 with centring comes from a K replay of n15: `4-2_table_5_candidate_replay.py
results/n15_centred_fp16_k16/frames.csv results/n15_k_replay --orin fp16_k8`). Partial shards of n14 are kept.
