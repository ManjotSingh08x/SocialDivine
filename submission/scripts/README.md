# scripts/: development and benchmarking (never frozen)

`tools/freeze.py` packs only `code/`, `models/` and `preprocess/`. Everything here is tracked in git but is
not part of the submission. These scripts run the solution in `../code` exactly as committed. They wrap its
functions or set its settings, and never patch its files.

| Path | What |
|---|---|
| `diagnose_stages.py` | Per-stage check against ground truth: coarse rank of the right tile, fine within 4σ, the oracle crop, and the final answer as serve gives it, plus images. |
| `profiling/` | pipemon + torch.profiler timelines and the TOP_K / settings sweep ([profiling/README.md](profiling/README.md)). |
| `trt/` | XoFTR TensorRT: ONNX export, engine build, backend comparison on real pairs, the container check. |

## Solution switches these scripts exercise (`code/sd/settings.py`, defaults = validated behaviour)

| Setting | Default | Meaning |
|---|---|---|
| `XOFTR_BACKEND` | `"torch"` | `"autocast_bf16"`, or `"trt"` (static part of XoFTR in TensorRT, matching in PyTorch, falls back to torch on any failure) |
| `TRT_ENGINE_MODE` | `"startup"` | `"startup"`: build into `/tmp` at every start (the container rule). `"cache"`: reuse `TRT_CACHE_DIR/<key>.engine`, else build it there |
| `TRT_PRECISION` | `"bf16"` | DINOv3 overflows in fp16, and XoFTR guards fp16 overflow too |
| `XOFTR_ONNX`, `TRT_CACHE_DIR` | `models/xoftr/xoftr_static.onnx`, `/tmp/sd_trt` | |

Set them for a run with `--set KEY=VALUE` (profiling) or an `SD_OVERRIDES` JSON file (container check).
**Shipping `"trt"` changes the frozen code**, so agree it with the team, then re-freeze and redo the evidence.

## Layout on the Jetson

`profiling/jetson_sync.sh push` mirrors `submission/` and `pipemon/` to `~/socialdivine_manjot/`. Inside it,
`models/` and `preprocess/` are links to `~/sd_submission/`, which hold the same weights and the preprocess
output of the same code. Outputs go to `submission/runs/`, which is git-ignored. `pull` copies them into
`refdata/profiling/`.

```bash
# laptop
scripts/profiling/jetson_sync.sh push
# Jetson (one job on the GPU at a time: the scripts refuse to start while serve/evaluate/profiling runs)
cd ~/socialdivine_manjot/submission/scripts/trt && ./trt_jetson.sh        # engines, trtexec, backend comparison
./trt_docker.sh team0000:dev                                              # engine build inside the container
cd ../profiling && sudo ./run_jetson.sh 20 && sudo ./run_jetson.sh 20 trt  # pipemon sweeps
# laptop
scripts/profiling/jetson_sync.sh pull && .venv/bin/python scripts/profiling/report.py refdata/profiling/jetson
```
