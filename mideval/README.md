# mideval: the SocialDivine mid-term submission, self-contained

This folder holds everything needed to build, test and freeze the submission, and to reproduce every result in
the report, on the Jetson Orin NX:
- the code and the Docker environment;
- every model weight, including the fine-tuned model, which cannot be downloaded;
- the test scripts.

Nothing is fetched online. It is a copy of the `midterm_presubmit` branch of the team repository (assembled by
`mideval/make_mideval.sh`), plus the weights and data files, which are not in git.

## Quick start

```bash
cd ~/mideval
bash smoke.sh     # about 10 min: tests, model checks, the submission in the real container, the threshold T
bash full.sh      # about 3 h: preprocessing check, the 440 held-out + 60 tuning frames, the threshold analysis
```

Both scripts check that the Jetson is in 15 W mode with clocks not locked, and wait while another job uses the
GPU. They write only to `~/mideval/runs/<smoke|full>_<date>/` and end with a PASS / FAIL summary.

## What is in this folder

```
README.md  smoke.sh  full.sh
submission/                the submission (this is what gets frozen)
  code/                    code/run (serve), code/preprocess, sd/ (the pipeline), XoFTR/ (matcher sources)
  models/                  every model weight (table below)
  preprocess/              the map index: tiles, DINOv3 tokens, satellite means (sat_means.npz)
  Dockerfile, requirements.txt, build_image.sh, setup_assets.sh, gpu_check.py
  midterm/                 DECLARATIONS.md, make_zip.sh, evidence/reproduce.sh
  scripts/                 the experiments, named after the report section they back (scripts/README.md)
  tools/                   shared tools (oracle matcher, descriptor study, model checks, ...)
  tests/                   unit tests
  runs/                    frame lists for the harness: devset_heldout (440), devset_tune60, smoke5, t_test
tools/dinov3/, zero_shot_mean_ranking/   the encoder-comparison tools (report Tables 1-3)
fine_tuning/               how the fine-tuned model was made (finetune.md) and how to re-score it
team_kit/                  the organisers' harness (harness/evaluate.py) and freeze tool (tools/freeze.py)
refdata/                   data: images -> ~/dataset/images (dev set), small_sat_area -> ~/dataset/small_sat_area (map),
                           devset_offset/ (priors moved up to 5 km), final_ironing/ (inputs and outputs of the ablations)
pylib/                     pytest (for the unit tests), installed here, not system-wide
.venv -> ~/uav_env         the Python the scripts use
runs/                      outputs of smoke.sh, full.sh and the encoder-comparison scripts
```

## The models (`submission/models/`)

| Folder | What | Used by | sha256 (start) |
|---|---|---|---|
| `dinov3/` | DINOv3 ViT-L/16, web-trained (LVD-1689M), frozen | the submission (retrieval) | `dcb2e451` |
| `xoftr/weights_xoftr_640.ckpt` | XoFTR, 640 px checkpoint, frozen | the submission (matching) | `6e7f24e5` |
| `xoftr/weights_xoftr_840.ckpt` | XoFTR, 840 px checkpoint | the matching ablation (Table 7) | `9b56ca3b` |
| `finetuned/dinov3_l16_lora_20261107-172737.safetensors` | The team's fine-tuned DINOv3 adapter (LoRA rank 8 on q/v of all 24 blocks + head, 2.4 M parameters, trained on the Caltech aerial RGB-thermal pairs). It applies on top of `dinov3/`. Config, epoch and metrics are in the file's metadata and in the `.json` beside it. | the fine-tuning results (Section 4.1) | `36da7ede` |
| `encoders/<key>/` | The 12 encoders of the encoder comparison: DINOv2-reg S/B/L, DINOv3 S/S+/B/L, DINOv3 L SAT-493M, DINOv3 ConvNeXt T/S/B/L. Revisions and every file's sha256 are in `encoders/MANIFEST.json`. `dinov3_l16` is a link to `../dinov3`. | Tables 1-3 | MANIFEST.json |

`code/run` loads only `dinov3/` and the 640 checkpoint; the rest is for the report's ablations. Check everything
with `.venv/bin/python submission/tools/check_models.py` (sha256 and an offline load; `smoke.sh` runs it).

## The pipeline, and what changed since the mid-term

Each image:
1. **Prepare the query:** undistort, stretch, warp north-up at the camera's ground resolution.
2. **Retrieve:** DINOv3 class tokens; cosine against the map tiles within 5 km of the prior.
3. **Match:** the best candidates with XoFTR, then a homography.
4. **Accept or refuse:** at least T inliers, plus scale, rotation and distance checks.

Three changes, frozen on 7 Nov 2026 (`submission/code/sd/settings.py`):

| Change | Setting | Effect (440 held-out frames) |
|---|---|---|
| Centred descriptors: query minus the thermal mean of the 60 tuning frames (`code/sd/thermal_mean.json`), tile minus its level's mean (`preprocess/sat_means.npz`), then re-normalised | `CENTRE_DESCRIPTORS = True` | right tile in the top 8: 27.3 -> 33.6 % |
| XoFTR in fp16 | `XOFTR_BACKEND = "autocast_fp16"` | half the time per candidate on the Orin (0.95 vs 1.91 s), no accuracy loss |
| 16 candidates per image (was 8) | `TOP_K = 16` | possible only with fp16; worst image 23.6 s on the Orin, under the 24 s deadline |

Together they score 1212 points with 0 wrong answers on the 440 held-out frames (GPU workstation, no time limit),
against 720 for the mid-term pipeline. On the Orin, in the real container, the first 335 of those frames scored
874 points with 0 wrong; the workstation gave 900 on the same frames, a statistical tie.

## The threshold T (`MIN_INLIERS`): 40 or 29-30?

A wrong answer costs 20 points and a refusal costs nothing, so a candidate is accepted only with at least T
homography inliers.
- **T = 40 is the frozen value.** It has given no wrong answer in any run.
- **T = 29-30 answers about 15 % more frames.** The first wrong answers appear between T = 26 and 29.

| Run (points, wrong answers in brackets) | T = 40 | T = 30 | T = 29 | T chosen elsewhere |
|---|---|---|---|---|
| 440 held-out, workstation, every candidate scored | 1228 (0) | 1406 (0) | 1422 (0) | T from the 60 tuning frames: T = 26, 1442 (1) |
| Same, T chosen on one half, scored on the other (20 splits) | | | | median 1412 (1), chosen T 24-32 |
| Orin harness, first 335 held-out frames | 874 (0) | 976 (0) | 992 (0) | 2-fold median 972 (1) |
| Mid-term image, raw dev set (prior = truth), 500 frames | 760 (0) | 854 (0) | 834 (1) | |

`full.sh` produces this analysis from fresh Orin runs (`runs/full_*/threshold/threshold.md`).

- **Try another T without changing the frozen code:** in a test copy of `submission/code/`, add
  `code/overrides.json` containing `{"MIN_INLIERS": 29}`. The container reads it at start-up, as `smoke.sh` step 4
  shows. Do not leave that file in the folder you freeze unless the team decides to change T.
- **Replay any T (up to 120) from a run you already have:**
  `.venv/bin/python submission/scripts/4-4_table_9_threshold_repro.py <harness run folder> --T 40,30,29 [--tune <run>]`.

## Docker and freezing

The team image holds only the environment. The harness mounts `code/`, `models/` and `preprocess/` at run time,
so changes to code or weights need no rebuild. The images on this Jetson: `uav-geoloc-base:jp6-arm64` (the
organisers' base, loaded) and `team0000:mid1` (= `team0000:dev`), which runs this code as is.

```bash
cd ~/mideval
# (only if requirements.txt changes) rebuild and check the team image
(cd submission && ./build_image.sh team0000:dev)
# run the submission on any dataset folder (images/ + metadata.csv) with the organisers' harness
.venv/bin/python team_kit/harness/evaluate.py --image team0000:mid1 --code submission/code --models submission/models \
    --preprocess submission/preprocess --map "$(readlink -f refdata/small_sat_area)" --dataset submission/runs/devset_heldout
#   add --run-preprocess to rebuild preprocess/ inside the container first (about 14 min; bit-identical to the shipped one)
# freeze (check first that submission/code/overrides.json is absent, unless T changes)
.venv/bin/python team_kit/tools/freeze.py submission --image team0000:mid1 --team 0000 \
    --public-datasets "Caltech aerial RGB-thermal (fine-tuned adapter in models/finetuned, report ablation only)"
```

`submission/midterm/DECLARATIONS.md` declares every model and dataset, including the Caltech aerial RGB-thermal
dataset used to train the shipped fine-tuned adapter. Confirm that dataset's licence from its data record before
freezing (marked TODO there).

## Reproducing the report

Every experiment script is named `<section>_<table|figure|text>_<n>_<what>`; `submission/scripts/README.md` maps
them all. Run them from `~/mideval`. They find the models, data and Python by themselves. Accuracy experiments
use the 440 held-out frames (no time limit), and timing only the Orin at 15 W. The expected values are the
report's tables.

| Report | Command (from `~/mideval`) | Notes |
|---|---|---|
| Table 1: encoder pair test | `bash submission/scripts/encoder_zoo/4-1_table_1_pair_test.sh` | 12 encoders, 400 frames |
| Tables 2-3: encoder tile retrieval | `bash submission/scripts/encoder_zoo/4-1_table_2_tile_retrieval.sh` | 12 encoders; colour tiles at 0.3-1.5 m/px |
| Table 3 note: level rule | `.venv/bin/python submission/scripts/gpu_ablations/4-1_table_3_level_rule.py` | CPU; nearest vs cover |
| Table 4: descriptor choice | `bash submission/scripts/gpu_ablations/4-1_table_4_descriptor_eval.sh` | |
| Centring, retrieval (Fig. 2) | `bash submission/scripts/gpu_ablations/run_all.sh retrieval` | also writes the embeddings and means other steps use |
| Fine-tuned model, our protocol | `.venv/bin/python submission/scripts/gpu_ablations/4-1_text_finetune_retrieval.py`, then `4-1_text_finetune_funnel.py` | the funnel script also needs the n15 run below |
| Fine-tuned model, the CSV setup | `bash fine_tuning/repro_tile_retrieval.sh` | raw dev set, colour tiles |
| Fig. 1, Fig. 2b: time per stage and per K (Orin) | `SD_MAP=$(readlink -f refdata/small_sat_area) SD_MODELS=$PWD/submission/models SD_PREPROCESS=$PWD/submission/preprocess PY=$PWD/.venv/bin/python PIPEMON_NOROOT=1 BASE_SETS= VARIANTS="k8:TOP_K=8 k16:TOP_K=16" bash submission/scripts/jetson_ablations/sweep.sh submission/runs/devset_heldout runs/sweep 20`, then `.venv/bin/python submission/scripts/jetson_ablations/4-2_figure_1_timing_report.py runs/sweep` | `BASE_SETS=` runs the frozen settings; leave it out for the mid-term base |
| Table 5: points vs K | `bash submission/scripts/gpu_ablations/run_variant.sh n15_centred_fp16_k16`, then `.venv/bin/python submission/scripts/gpu_ablations/4-2_table_5_candidate_replay.py refdata/final_ironing/results/n15_centred_fp16_k16/frames.csv refdata/final_ironing/results/n15_k_replay` | the 1212-point run itself |
| Table 6: XoFTR speed-ups (Orin) | `submission/scripts/jetson_ablations/4-2_table_6_*` (TensorRT build / compare / container, `torch.compile`, batching) | **The `torch.compile` rows are excluded.** They need triton 3.4.0 (matching torch 2.8), which is not on this Jetson, in the team image or on PyPI for aarch64. A precompiled version is not possible either, because Inductor needs triton to build and to load its kernels. Both compile scripts print EXCLUDED and exit; the report's numbers come from the 7 Nov run. The TensorRT and batching tests run as they are. |
| Table 7: matcher at the true position | `bash submission/scripts/gpu_ablations/4-3_table_7_oracle_matcher.sh` | includes the 840 checkpoint |
| Table 8: where frames are lost | `bash submission/scripts/gpu_ablations/run_all.sh fine` and `run_variant.sh <job>` (jobs in `gpu_ablations/overrides/`; `sched.sh` runs them all) | each job is paired against the mid-term baseline |
| Table 9, Fig. 5: threshold T | `bash full.sh` (Orin) or `4-4_table_9_threshold_repro.py` on any run | |
| Bands (Section 3.2), DINOv3 precision (3.3), early stop (3.5) | `bash submission/scripts/gpu_ablations/run_all.sh bands`; `3-3_text_dino_precision.py`; `3-5_text_early_stop.py` | |

The workstation runs of 7-8 Nov used a 6 GB workstation GPU. On the Orin, each 440-frame accuracy run takes
2-3 hours. Run one GPU job at a time.

## Data

`refdata/images` and `refdata/small_sat_area` are links to `~/dataset` (the organisers' dev set and map; not
copied). The frame lists derived from it are in `refdata/devset_offset/`, `refdata/final_ironing/ds_*` and
`submission/runs/`:
- the 440 held-out frames;
- the 60 tuning frames, which are the only frames any setting or mean was fitted on;
- 11 shards of 40 frames.

This competition data must not leave the box or go into any repository.
