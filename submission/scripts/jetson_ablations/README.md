# Profiling the solution: pipemon + torch.profiler

Where does one image's time go, and what does `TOP_K` (and a few other settings) cost? The solution code in
`code/` is **not modified**. `profile_run.py` wraps its functions from outside, so each stage is timed three ways:

| Stage (timeline row) | Wrapped function |
|---|---|
| startup, DINOv3 load, XoFTR load, warm-up | `Localiser()`, `DinoEncoder()`, `XoFTRMatcher()`, `warmup` |
| one image (serve) | `Localiser.localise`, exactly as `code/run serve` calls it |
| query prep | `sd.query.prepare` (undistort, north-up warp, preview) |
| coarse retrieval → DINOv3 forward | `Localiser.candidates` → `DinoEncoder.__call__` |
| crop render | `MapSet.render` (one satellite crop per candidate) |
| XoFTR match | `XoFTRMatcher.__call__` (one pair) |
| MAGSAC | `sd.localise.homography` |

1. **pipemon spans.** Sent to the pipemon daemon, a no-op without it. On the Jetson the daemon also samples GPU load,
   `VDD_IN` power, RAM, CPU and nvmap GPU memory every 20 ms.
2. **Own timers.** `spans.csv` and `per_image.csv`, so the report works with or without pipemon.
3. **`torch.profiler`.** Only in the extra `k8_torchprof` run, because it slows the profiled images. Those images
   are excluded from all latency numbers.

On the workstation pipemon has no GPU source, so `profile_run.py` adds an `nvidia-smi` sampler (100 ms; impossible
power readings are blanked). **Workstation numbers only prove that the tooling works.** The Jetson is 5–8× slower and
its stage shares differ, so decide on Jetson runs.

## Workstation (check the tooling)

```bash
cd submission/scripts/jetson_ablations
SD_MAP=../../../refdata/small_sat_area SD_MODELS=../../models SD_PREPROCESS=../../preprocess \
PY=../../../.venv/bin/python ./sweep.sh ../../../refdata/devset_offset ../../../refdata/profiling/workstation 8
../../../.venv/bin/python 4-2_figure_1_timing_report.py ../../../refdata/profiling/workstation
```

## Jetson (15 W, no jetson_clocks, nothing else on the GPU)

```bash
./jetson_sync.sh push          # workstation: submission/ + pipemon/ -> box@white:~/socialdivine_manjot/ (+ builds pipemon)
ssh box@white.goose-salary.ts.net
cd <mirror>/submission/scripts/jetson_ablations/jetson_ablations
sudo ./4-2_figure_2_k_sweep.sh 20        # base sweep -> submission/runs/profiling/ (log: runs/profiling.log)
sudo ./4-2_figure_2_k_sweep.sh 20 trt    # backends x TOP_K -> runs/profiling_trt/ (after ../jetson_ablations/4-2_table_6_trt_build.sh built the engines)
./jetson_sync.sh pull          # workstation: runs/* -> refdata/profiling/{jetson,jetson_trt,trt}
python3 4-2_figure_1_timing_report.py ../../../refdata/profiling/jetson
```

`4-2_figure_2_k_sweep.sh` runs in the background (it survives SSH drops) and refuses to start while another serve,
evaluation or profiling job uses the GPU: two jobs on the Orin share one GPU and 16 GB, so both measure wrong.
It runs under `sudo` because pipemon's runner checks or sets the 15 W mode and starts its daemon as root
(root is also needed for nvmap GPU memory and for torch.profiler's CUDA kernels via CUPTI).

Variants (base): `TOP_K` 1, 2, 4, 8, 12, 16; at K = 8 also `STRONG_INLIERS=60`, `MATCH_UPSAMPLE=1.0` and
`MATCH_LONG_SIDE=640`; then `k8_torchprof`. Variants (trt): torch, autocast bf16 and TensorRT bf16 at K = 8, then
TensorRT at K = 12/16/24/32, and one run that builds the engine at start-up. Override them with
`VARIANTS="name:KEY=VAL,KEY=VAL ..."`. About 40 min each on the Orin for 20 images per variant.

## Outputs (`OUT/report/`)

| File | What |
|---|---|
| `timeline_<v>.png`, `timeline_<v>_zoom.png` | Gantt row per stage, plus memory, CPU, GPU load and power (whole run, and images 2–4) |
| `stage_breakdown.png` | mean seconds per image, split into exclusive stages, one bar per variant |
| `per_image_<v>.png` | the same split for every image (number = XoFTR pairs, ✓ = match) |
| `sweep_tradeoff.png` | TOP_K: latency (mean/p90/max vs the 24 s and 30 s limits), accuracy/availability/wrong answers, energy per image |
| `torch_ops.png`, `runs/k8_torchprof/torch_ops.txt`, `torch_trace.json` | top GPU kernels; GPU vs CPU time per stage; Chrome trace (ui.perfetto.dev) |
| `summary.csv`, `summary.md` | one row per variant: latency, stage shares, time per XoFTR pair and per crop, accuracy, energy, memory |
| `pipemon/` | pipemon's own `analyze.py` output (per-component latency, load footprint, p99) |

Accuracy needs ground truth and an **offset** search centre (`tools/perturb_sc.py`); with 20 images it is noisy.

**Historical defaults.** Some runners default to folders of the 7 Nov runs (`REMOTE_DIR`, `TRITON_DIR`, `DATA`,
`WAIT_LOG`); set those variables for a new run. The Jetson mirror folders of those runs were removed on 8 Nov
(archived, git-ignored, in `submission/results/jetson/archive_7nov/`).
