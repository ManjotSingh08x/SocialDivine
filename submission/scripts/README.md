# scripts/: development and benchmarking (never frozen)

`tools/freeze.py` packs only `code/`, `models/` and `preprocess/`. Everything here is tracked in git but is
not part of the submission. These scripts run the solution in `../code` exactly as committed. They wrap its
functions or set its settings, and never patch its files.

Scripts are named after the report section they back: `<section>_<table|figure|text>_<n>_<two words>`, e.g.
`4-2_table_5_candidate_replay.py` backs Table 5 in Section 4.2. Shared helpers and runners keep plain names
(`diagnose_stages.py`, `altitude_threshold.py`, `profile_run.py`, `sweep.sh`, `run_variant.sh`, ...); `sibling.py`
loads a section-named script from another one. Accuracy numbers come from GPU runs on the 440 held-out frames
(no time limit), timing numbers only from the Jetson Orin NX at 15 W. Score retrieval comparisons with the funnel
rule (NMS at half a tile, top K, a hit is any candidate within half a tile of the footprint centre): single-tile rank
counts overlapping neighbours of the right tile as misses.

| Section | Script | What it produces |
|---|---|---|
| 3.2 | `gpu_ablations/3-2_text_tile_bands.py`, `3-2_text_bands_eval.py` | RGB / false colour / band 4 / grey tiles for retrieval (grey kept) |
| 3.3 | `gpu_ablations/3-3_text_dino_precision.py` | DINOv3 fp16 NaN, bf16 vs fp32 cosine |
| 3.5 | `gpu_ablations/3-5_text_early_stop.py` | early stop at 60 vs 120 inliers, replayed |
| 4.1 Table 3 | `gpu_ablations/4-1_table_3_level_rule.py` | tile level rule: nearest (deployed) vs cover, single-tile rank and funnel rule |
| 4.1 | `gpu_ablations/4-1_text_finetune_retrieval.py` | the fine-tuned DINOv3 (`fine_tuning/`) on our protocol; single-tile rank only, see `fine_tuning/finetune.md` 6.2 for the funnel rule |
| 4.1 | `gpu_ablations/4-1_text_similarity_calibration.py` | the Kaggle calibration notebook redone as serve: base and fine-tuned on grey tiles, the deployed search disc, retrieval hits with the exact serve rule (matches `coarse_rank_topk` on 440/440 frames), right-tile vs non-matching cosine per level, thresholds tuned on the 60 and scored on the 440 |
| 4.2 Figure 1 | `jetson_ablations/4-2_figure_1_timing_report.py` | per-stage timeline and timing tables from `sweep.sh` runs |
| 4.2 Figure 2 | `jetson_ablations/4-2_figure_2_k_sweep.sh` | time per image vs `TOP_K` and backend (Orin) |
| 4.2 Table 5 | `gpu_ablations/4-2_table_5_candidate_replay.py`, `jetson_ablations/4-2_table_5_orin_accuracy.py` | points vs K (replay, Orin time limit), paired tests on the Orin runs |
| 4.2 Table 6 | `jetson_ablations/4-2_table_6_*` | XoFTR speed-ups: TensorRT build/compare/container, `torch.compile`, batching, charts |
| 4.2 | `jetson_ablations/4-2_text_xoftr_breakdown.py`, `4-2_text_dla_test.sh` | XoFTR per-module time; DLA check |
| 4.3 Table 7 | `gpu_ablations/4-3_table_7_oracle_matcher.sh` (+ `tools/oracle_fine.py`) | matcher alone, crop at the true position |
| 4.4 Table 8 | `gpu_ablations/4-4_table_8_descriptor_centring.py`, `4-4_table_8_paired_comparison.py`, `4-4_table_8_stage_report.py`, `diagnose_stages.py` | centring, loss causes per frame, paired comparisons |
| 4.4 Figure 5 | `jetson_ablations/4-4_figure_5_threshold_calibration.py` | points vs accept threshold, Orin runs |
| 4.4 Table 9 | `4-4_table_9_threshold_repro.py`, `jetson_ablations/4-4_table_9_tune60_threshold.py` | T = 40 vs 29/30, 2-fold CV, T tuned on the 60 tuning frames |

| Folder | What |
|---|---|
| `gpu_ablations/` | 440-frame accuracy ablations on a GPU workstation; data and results in git-ignored `refdata/final_ironing` ([README](gpu_ablations/README.md)) |
| `jetson_ablations/` | Orin NX timing and accuracy runs (pipemon + torch.profiler, `sweep.sh`, TensorRT / compile, queues) ([README](jetson_ablations/README.md)) |

**Threshold repro** (`4-4_table_9_threshold_repro.py`): reads a `diagnose_stages.py` frames.csv or a harness run
folder (also one stopped part-way); exact for T <= 120; T = 40 is checked against the harness score. A live run at
another T: `code/overrides.json` `{"MIN_INLIERS": 29}` in a test copy, never in the frozen submission unless T changes.

## Solution switches these scripts exercise (`code/sd/settings.py`, defaults = validated behaviour)

| Setting | Default | Meaning |
|---|---|---|
| `XOFTR_BACKEND` | `"autocast_fp16"` (frozen; mid-term `"torch"`) | `"autocast_bf16"`, or `"trt"` (static part of XoFTR in TensorRT, matching in PyTorch, falls back to torch on any failure) |
| `TRT_ENGINE_MODE` | `"startup"` | `"startup"`: build into `/tmp` at every start (the container rule). `"cache"`: reuse `TRT_CACHE_DIR/<key>.engine`, else build it there |
| `TRT_PRECISION` | `"bf16"` | DINOv3 overflows in fp16, and XoFTR guards fp16 overflow too |
| `XOFTR_ONNX`, `TRT_CACHE_DIR` | `models/xoftr/xoftr_static.onnx`, `/tmp/sd_trt` | |

Set them for a run with `--set KEY=VALUE` (profiling) or an `SD_OVERRIDES` JSON file (container check).
**Shipping `"trt"` changes the frozen code**, so agree it with the team, then re-freeze and redo the evidence.

## On the Jetson

`jetson_ablations/jetson_sync.sh push` mirrors `submission/` and `pipemon/` to a folder on the Jetson (set
`REMOTE_DIR`); there `models/` and `preprocess/` can link to the team's submission folder. Outputs go to
`submission/runs/` (git-ignored); `pull` copies them into `refdata/profiling/`. One job on the GPU at a time: the
scripts refuse to start while serve, the harness or profiling runs, and check the 15 W mode.
