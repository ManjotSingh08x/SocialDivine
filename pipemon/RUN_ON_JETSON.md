# Running pipemon on the Jetson, step by step

These are the exact steps from SSH-ing into the Orin NX to per-component results on the laptop. The commands are meant to be copied as they are; replace `<…>` placeholders. For what pipemon measures and its limitations, see [README.md](README.md).

## 0. Laptop: push the branch

```bash
cd ~/Files/Code/InterIIT/SocialDivine
git add docs pipemon
git commit -m "Add pipemon: low-overhead pipeline monitor (C daemon, Python shim, runner, analysis)"
git push -u origin pipeline-monitor
```

## 1. SSH in and get the branch

```bash
ssh box@white.goose-salary.ts.net
cd ~/SocialDivine
git remote set-branches --add origin pipeline-monitor   # needed if the repo was cloned with --single-branch
git fetch origin
git branch -r | grep pipeline-monitor                  # must show origin/pipeline-monitor; if not, step 0 wasn't pushed
git switch pipeline-monitor                            # first time: creates it from origin/pipeline-monitor
git pull
cd pipemon
```

Always give `git switch` the branch name on its own, as above. `git switch -c pipeline-monitor --track` with nothing after `--track` creates a copy of the branch you're currently on instead. If that happened, run `git switch drone-encoder-profiling && git branch -D pipeline-monitor` and repeat the steps above.

## 2. Build (once per change, takes a second)

```bash
gcc --version          # JetPack ships gcc; if it's missing: sudo apt install build-essential
make
bin/pipemon --version  # pipemon 0.1.0
```

## 3. Check the data sources

```bash
sudo bin/pipemon probe
```

Every source should show `ok`: `gpu_load`, `gpu_freq`, `gpu_temp`, `power VDD_IN`, `power CPU_GPU_CV`, `meminfo`, `cpu stat` and **`nvmap clients`**. The line below the list is one system sample, with real values for each column.

The output also prints the first lines of the nvmap clients file, and how many pids were parsed from it. With nothing using the GPU, 0 parsed pids is normal; step 5 checks GPU memory under real use. **If `nvmap clients` is MISSING, or its lines don't look like `user python3 1234 102400K`, send me the probe output** so the parser can be adjusted. Latency, RSS and all system columns work without it.

## 4. Fake pipeline (no models, about 3 minutes)

The host's `python3` is enough here, because the fake pipeline uses only the standard library.

```bash
bash run_eval.sh -n 3 --label fake_single -- python3 examples/fake_pipeline.py --mode single
```

1. It checks JetPack 6 and 15 W (switching the mode with sudo if needed) and refuses to run if `jetson_clocks` has locked the clocks. **Type your sudo password when asked**; the daemon runs as root.
2. It prints `Running in the background; safe to disconnect` and follows the log. You'll see `[1/3] fake_single | GPU 57.0 C` headers, the pipeline's output, and `run 1 finished … exit code 0`.
3. It ends with `Done: 3 repeats, 0 failed. Results: …/results/white_<stamp>`.

Then the same in multi-process mode:

```bash
bash run_eval.sh -n 3 --label fake_multi -- python3 examples/fake_pipeline.py --mode multi
```

Quick check on the Jetson:

```bash
column -s, -t < results/latest/events.csv | grep -E "ready|span_end" | head
grep -E "msgs_|daemon_" results/latest/meta.txt
```

- `rss_kb` should grow by about 300 MB for the encoder, 100 MB for retrieval and 150 MB for the matcher, between their `load_start` and `ready` rows.
- `span_end` rows should have `span_ns` and `peak_rss_kb` filled in.
- `msgs_malformed=0`, and `daemon_cpu_*` should be small.

## 5. Real encoder (DINOv3 in the random-input-profile image)

This reuses the image built by `random-input-profile/run.sh`, which contains Jetson torch and the model code.

```bash
docker images | grep random-input-profile          # e.g. random-input-profile:7764ea0-6876159
IMG=random-input-profile:7764ea0-6876159            # use the tag shown above
bash run_eval.sh -n 3 --label dinov3_s16_fp16 --image "$IMG" -- \
  docker run --rm --runtime nvidia --ipc=host \
    -v /run/pipemon:/run/pipemon \
    -v "$PWD/python:/pipemon:ro" -v "$PWD/examples:/examples:ro" \
    -e PYTHONPATH=/pipemon --entrypoint python3 "$IMG" \
    /examples/encoder_pipeline.py --model dinov3_s16 --precision fp16 --queries 50
```

If the image doesn't exist yet, run `cd ../random-input-profile && SMOKE=1 MODELS=dinov3_s16 UPLOAD=0 bash run.sh` once, then come back.

Each repeat prints something like `dinov3_s16 fp16 224x224 on cuda: median 45 ms …`. Check the GPU columns:

```bash
column -s, -t < results/latest/events.csv | grep -E "load_start|ready|span_end" | head -5
```

- **`nvmap_kb` on the `ready` row should be non-zero:** the model and CUDA context allocated on the GPU. If it's empty or 0, nvmap isn't readable or parsed; send me the step 3 output.
- **Compare `rss_kb` and `nvmap_kb` at `ready`.** If `rss_kb` jumped by roughly the same amount as `nvmap_kb`, GPU memory is also counted in RSS, so the `_sum` columns double-count. Tell me, and the analysis will use the larger of the two instead of their sum.

## 5b. All candidate encoders (the full sweep)

This runs every candidate (DINOv2 S/B/L, DINOv3 S/S+/B/L, ConvNeXt T/S/B/L) in fp32 and fp16 at 224×224 and 336×336: 44 configurations. Each configuration gets its own fresh container, which loads the model, then times 100 queries. The whole sweep repeats `-n` times, giving median and p99 over the repeats.

Quick check first, about a minute:
```bash
IMG=random-input-profile:7764ea0-6876159
MODELS=dinov3_s16 SIZES=224 QUERIES=10 bash run_eval.sh -n 1 --label sweep_smoke --image "$IMG" -- bash examples/encoder_sweep.sh "$IMG"
```

Full sweep:
```bash
bash run_eval.sh -n 3 --label encoder_sweep --image "$IMG" -- bash examples/encoder_sweep.sh "$IMG"
```

- **Time:** expect very roughly 30–60 minutes per repeat, dominated by model loading and the large fp32 models at 336. That is my estimate, not a measurement; `-n 1` first tells you the real time.
- **Disconnecting:** you can disconnect; `bash run_eval.sh --attach` shows the log again, with a `--- [k/44] model.precision.size` line per configuration.
- **Failures:** a configuration that fails, e.g. out of memory, is logged as `FAILED`, recorded with a `config_failed` mark, and skipped. The sweep continues.
- **Narrowing the sweep:** put `MODELS=…`, `PRECISIONS=…`, `SIZES=…`, `QUERIES=…` or `CONFIG_COOLDOWN_S=…` in front of the command.

**Checking the GPU is used:** every configuration's log ends with `… on cuda: median … ms`. Without CUDA, `encoder_pipeline.py` refuses to run (`CUDA is not available, refusing to benchmark on the CPU`), and the sweep records that configuration as failed. `flags.csv` also lists any component that reported a non-CUDA device, or whose GPU load stayed below 5 % during its work. The `xFormers is not available` warnings from DINOv2 are harmless: it falls back to PyTorch's built-in attention on the GPU, as in the old benchmark.

Then analyse on the laptop (step 8). Because components are named `model.precision.size`, the analysis adds the encoder charts and `plots/encoder_summary.csv`.

## 6. Your own pipeline

1. Copy `python/pipemon.py` into your image, or mount it as in step 5. Add `pm.register`/`loading`/`ready`/`span` calls (see the README) around each component, plus `pm.mark("query_sent"/"result_received", item=…)` in the eval script for end-to-end latency.
2. Add `-v /run/pipemon:/run/pipemon` to your `docker run`. The runner warns if a `docker run` command lacks it.
3. Run it:
   ```bash
   bash run_eval.sh -n 10 --label mypipe_v1 --image <your-image> -- docker run --rm --runtime nvidia --ipc=host \
     -v /run/pipemon:/run/pipemon <your mounts> <your-image> <your command>
   ```

Each repeat starts a fresh container, so `cold_start_s` includes container start, imports, CUDA initialisation and model loading.

## 7. Disconnect and reattach

Runs continue in the background after Ctrl-C or an SSH drop.

```bash
bash run_eval.sh --attach      # follow the latest run's log again
bash run_eval.sh --stop        # stop it: kills the command, shuts the daemon down
```

Don't start a second run while one is active: two runs would share the GPU, and the runner refuses if a daemon is already listening.

## 8. Laptop: copy and analyse

```bash
cd ~/Files/Code/InterIIT/SocialDivine/pipemon/analysis
source ~/Files/Code/InterIIT/SocialDivine/.venv/bin/activate   # the repo's single venv (setup: docs/dev_setup.md)
bash pull_results.sh box@white.goose-salary.ts.net          # every finished run -> analysis/data/
bash pull_results.sh box@white.goose-salary.ts.net latest   # or only the newest
python analyze.py                                           # the latest run -> analysis/out/
python analyze.py --all                                     # every run in analysis/data/, compared by label
```

`pull_results.sh` keeps `analysis/data/latest` pointing at the newest copied run, so `analyze.py` with no arguments always analyses the latest results. Runs already copied are skipped. A run still in progress on the Jetson is skipped too; pull again when it has finished.

It prints a summary table and writes these to `analysis/out/`:

| File | Contents |
|---|---|
| `summary.csv` | one row per label × component: startup, first result, cold start, load footprint, peak memory (median/p99 over repeats), latency, GPU utilisation, power, energy (median/p99/mean/std over items), disk, image size |
| `per_repeat.csv`, `per_item.csv` | the values behind those statistics |
| `flags.csv` | anything to distrust: not 15 W, throttling, failed repeats or spans, unmatched spans, overlapping components in one process, malformed messages |
| `daemon.csv` | the monitor's own CPU time and memory per run |
| `plots/` | charts (below) |

Charts in `analysis/out/plots/` (skip them with `--no-plots`):

| Chart | Shows |
|---|---|
| `timeline_<run>.png` | the latest analysed run's last repeat: a row per component (grey = loading, blue = processing an item) above memory (RAM and GPU), GPU load and module power on the same time axis |
| `latency_<label>.png` | per-component latency: bar = median, whisker = p99 |
| `load_memory_<label>.png` | memory each component adds while loading, RAM + GPU stacked |
| `startup_<label>.png` | seconds from process start to `ready` and to the first result |
| `encoder_latency.png` | encoder sweeps: latency per model, fp32 vs fp16, one panel per input size |
| `encoder_memory.png`, `encoder_startup.png`, `encoder_energy.png`, `encoder_gpu_util.png` | the same layout for peak memory, time to first result, energy per image and GPU load |
| `encoder_latency_vs_memory.png` | latency vs peak memory per model (log scales, Pareto front labelled) |
| `encoder_summary.csv` | the encoder rows of `summary.csv` with `model`, `precision` and `hw` columns |

Smoke and fake runs end up in `analysis/data/` too. Delete their folders, or filter on the `label` column, before comparing real components.

## Troubleshooting

| Message | Fix |
|---|---|
| `make: gcc: No such file or directory` | `sudo apt install build-essential` |
| `power mode is '…', not 15W (the switch may need a reboot)` | `sudo reboot`, then run again |
| `clocks are locked … jetson_clocks --restore` | `sudo jetson_clocks --restore` (or reboot), then run again |
| `another pipemon daemon is already listening` | `bash run_eval.sh --stop`, or `sudo pkill -f "pipemon daemon"` if no run is active |
| `daemon failed to start` | Read `results/latest/daemon.log` |
| `WARNING: the docker run command does not mount /run/pipemon` | Add `-v /run/pipemon:/run/pipemon`; without it the container's events are dropped |
| Events missing for a container | Check `PIPEMON_SOCK` isn't set to another path inside the container, and that the image's Python can `import pipemon` (`PYTHONPATH`) |
| `CUDA is not available, refusing to benchmark on the CPU` | The container lacks `--runtime nvidia`, or the image's torch has no CUDA build for this JetPack |
| `nvmap_kb` empty everywhere | `sudo bin/pipemon probe`; nvmap needs root and debugfs (`sudo mount -t debugfs none /sys/kernel/debug` if `/sys/kernel/debug` is empty) |
| `disk … error=No_such_file_or_directory` in `flags.csv` | The registered path doesn't exist inside the container, or the process had exited by the time it registered |
| `--attach` says the worker is not running and left no exit code | The Jetson rebooted or the run was killed; partial results are in `results/latest/` |
