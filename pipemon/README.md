# pipemon: low-overhead pipeline monitor for the Jetson

pipemon measures each pipeline component (encoder, retrieval, matcher, …) without relying on PyTorch's own tools, and with very little overhead. It has three parts:

- **`pipemon` daemon (C, one file, libc only).** It runs on the Jetson host, outside the pipeline's container, as root.
  - Every 20 ms it samples GPU load, GPU clock, power, temperature, CPU and RAM.
  - It samples per-process memory: resident memory (RSS) every 20 ms, and per-process GPU allocations (nvmap) every 100 ms.
  - It receives events from the pipeline and writes raw CSV files.
- **`python/pipemon.py` shim (stdlib only).** The pipeline calls it to mark component events. Each call is one non-blocking datagram. If the daemon isn't running, events are dropped silently, so monitoring can never stall or crash the pipeline.
- **`run_eval.sh` runner and `analysis/analyze.py`.** The runner repeats a test N times under the monitor. The analysis turns the raw files into per-component **median and p99** figures on the laptop.

Step-by-step instructions for the Jetson are in [RUN_ON_JETSON.md](RUN_ON_JETSON.md).

## What it measures, per component

| Metric | Definition | Column in `summary.csv` |
|---|---|---|
| **Startup time** | Process start (exec) → `ready()` | `startup_s_*` |
| **Time to first result** | Process start → end of the component's first span ("time to first token") | `first_result_s_*` |
| **Cold start** | The runner's `run_start` → `ready()`; includes `docker run` when the command is a container | `cold_start_s_*` |
| **Load footprint** | Memory at `ready()` minus memory at `loading()`: RSS, GPU (nvmap) and their sum | `load_rss_mb_*`, `load_gpu_mb_*`, `load_sum_mb_*` |
| **Peak memory under load** | The process's highest RSS and GPU memory during the component's spans, maximum per repeat | `peak_run_rss_mb_*`, `peak_run_gpu_mb_*`, `peak_run_sum_mb_*` |
| **Latency** | Span start → span end per item, data in → result out | `latency_ms_*` |
| **End-to-end latency** | `mark("query_sent")` → `mark("result_received")` per item; other pairs via `--e2e` | component `end_to_end:…` |
| **GPU utilisation, power, energy** | System samples during each span: mean GPU load, mean `VDD_IN` power; energy = power × latency | `gpu_util_pct_*`, `power_in_mw_*`, `energy_mj_*` |
| **Disk space** | Size of the paths passed to `register()`, measured inside the container | `disk_mb`, `disk_files` |
| **Image size** | `docker image inspect` size, if the runner was given `--image` | `image_mb` |

- **Per-repeat metrics** (startup, load, peak) have one value per repeat. They are reported as `_median`, `_p99` and `_n`, where `_n` is the number of repeats.
- **Per-item metrics** (latency, GPU utilisation, power, energy) are pooled across all items of all repeats. They also report `_mean` and `_std`.
- **p99 with few samples:** p99 is interpolated, so with fewer than about 100 values it is close to the maximum. Check `_n`.

## Instrumenting a component

```python
import pipemon as pm   # copy python/pipemon.py into the image, or mount it and set PYTHONPATH

pm.register("encoder", paths=["/opt/models/dinov3", "/weights/encoder.pth"])  # disk footprint
pm.loading("encoder")
model = build_and_load()                  # everything the component needs before its first request
pm.ready("encoder")

with pm.span("encoder", item=query_id):   # one unit of work for one item
    vecs = model(x).cpu()                 # end AFTER the result is on the CPU: GPU work is asynchronous
pm.mark("query_sent", item=query_id)      # free-form marks (the eval script can send these too)
```

- **Single-process pipelines (the default):** call `loading`/`ready`/`span` for each component in the same process. Load footprints stay correct as long as components load one after another. The overlap caveat below covers what happens to memory peaks.
- **Separate processes:** use the same calls. Each process is tracked on its own, so memory figures are per component. This works with `multiprocessing` and with `fork`.
- **Inside Docker:** mount the socket directory with `-v /run/pipemon:/run/pipemon`. The daemon gets the sender's host pid from the kernel, so the container needs no pid namespace changes.
- **Environment variables:**
  - `PIPEMON_SOCK` sets the socket path (default `/run/pipemon/pipemon.sock`).
  - `PIPEMON_DISABLE=1` turns every call into a no-op.

## Running

```bash
make                                             # bin/pipemon (gcc + libc only)
sudo bin/pipemon probe                           # which data sources exist on this board
bash run_eval.sh -n 5 --label NAME -- COMMAND…   # N repeats under the monitor (Jetson; asks for sudo once)
bash run_eval.sh --attach                        # follow the latest run again after reconnecting
bash run_eval.sh --stop                          # stop the latest run
```

What `run_eval.sh` does:
1. Checks JetPack 6, the **15 W** power mode, and no clock locking. It refuses to run otherwise.
2. Starts the daemon as root, writing to `results/<host>_<stamp>/`.
3. Runs the command N times in a detached worker, which survives SSH disconnects. Each repeat has `run_start`/`run_end` marks, a `COOLDOWN_S` pause and a `TEMP_START_MAX_C` temperature wait (default 60 °C) before it.
4. Stops the daemon.

`--no-checks` is a laptop dry run: no Jetson checks, no sudo, and the socket goes under `$XDG_RUNTIME_DIR`.

## Charts (laptop)

`analysis/analyze.py` writes charts to `analysis/out/plots/` (`--no-plots` skips them):
- **For any pipeline:**
  - a **timeline** of the last repeat: a Gantt row per component (loading, then each processed item) above memory, GPU load and power
  - per-component **latency** (median with a p99 whisker)
  - **load footprint** (RAM + GPU)
  - **startup** (ready, and first result)
- **For an encoder sweep** (component names of the form `<model>.<precision>.<hw>`): per-model charts for latency, peak memory, time to first result, energy and GPU load, one panel per input size with fp32 and fp16 side by side. Also a latency-vs-memory scatter with the Pareto front labelled, and `encoder_summary.csv`.

Run `examples/encoder_sweep.sh` under `run_eval.sh` to sweep all candidate encoders (`RUN_ON_JETSON.md`, step 5b).

## Output files (`results/<host>_<stamp>/`)

| File | Contents |
|---|---|
| `events.csv` | One row per event, with columns `t_ns`, `recv_ns`, `pid`, `uid`, `kind`, `component`, `item`, `rss_kb`, `hwm_kb`, `nvmap_kb`, `peak_rss_kb`, `peak_nvmap_kb`, `span_ns`, `extra`. Memory columns are a snapshot taken when the event arrives, and `span_end` rows carry the span's peaks and duration. The daemon adds its own kinds: `proc_seen` (with `proc_start_ns`), `proc_exit` and `disk` |
| `samples_sys.csv` | Every 20 ms: GPU load %, GPU MHz, RAM used MB, CPU %, `VDD_IN` mW, `VDD_CPU_GPU_CV` mW, GPU °C |
| `samples_proc.csv` | Every 20 ms, per tracked pid: RSS kB, GPU (nvmap) kB |
| `meta.txt` | Daemon version, sampling intervals, sources found, message counts, and **the daemon's own CPU time and peak RSS** |
| `run_meta.json`, `cmd.sh`, `run.log`, `daemon.log`, `exit_code` | Runner settings, the exact command, the console log, the daemon log, the exit status |

All timestamps use `CLOCK_MONOTONIC` in nanoseconds. Python's `time.monotonic_ns()` uses the same clock, in the container and on the host.

## Protocol

There is one text line per Unix datagram, at most 512 bytes: `v1 <t_mono_ns> <kind> <component|-> <item|-> [key=value …]`. The kinds are `register` (repeated `path=`), `load_start`, `ready`, `span_start`, `span_end` (`ok=0` on failure), `mark` and `shutdown`. `shutdown` is accepted only from root or the user who started the daemon with sudo.

From a shell, use `bin/pipemon mark KIND [COMPONENT] [ITEM] [k=v…]`.

## Limitations

- **Single-process memory is split by time, not by owner.** A component's peak during its spans is the peak of the **whole process** (RSS, plus GPU memory, in the `_sum` columns), so in a single process every component's peak includes the others' resident memory.
  - Use `load_*` (memory added during the component's own load) for per-component footprints.
  - Run components in separate processes when you need true per-component peaks.
  - If spans of different components overlap or nest, `flags.csv` says so.
- **Allocators don't hand memory back.** Python, and PyTorch's caching allocator, keep freed memory. RSS and GPU memory therefore rarely drop, and a span's peak after the first item often equals its starting value. The per-repeat peak is still correct.
- **`import torch` and the CUDA context** count towards whichever component calls `loading()` first in a process.
- **Sampling resolution.** RSS is sampled every 20 ms and GPU memory every 100 ms, plus a fresh reading at every event. Spikes shorter than that can be missed. `--hwm-reset` gives exact RSS peaks from the kernel's high-water mark (`VmHWM`), but only for spans that don't nest or overlap.
- **Process start time** comes from `/proc/<pid>/stat` at 10 ms resolution, which is fine for startups of hundreds of milliseconds or more.
- **GPU memory per process** comes from `/sys/kernel/debug/nvmap/iovmm/clients`, which needs root. The daemon parses lines of the form `user python3 1234 102400K`. Still to confirm on JetPack 6 with `probe`:
  - that the file has this format there
  - whether nvmap memory also shows up in RSS, in which case `_sum` would double-count
- **Disk size** is measured once at `register()`. It reads `/proc/<pid>/root/<path>`, so the process must still be running at that point. Hard links are counted twice.

## Overhead

The daemon is single-threaded: it waits on the socket and its timers, and re-reads already-open files at each tick. On the laptop, at 20 ms sampling, it used about 0.04 s of CPU over a 5 s run (under 1 % of one core) and about 1.7 MB of memory. Both figures are recorded in each run's `meta.txt`. On the pipeline side, each event costs one `sendto()` system call.

## Tests (laptop)

```bash
source .venv/bin/activate      # from the repo root; the single venv (setup: docs/dev_setup.md)
pytest pipemon/tests
```

The tests build pipemon with `-Werror` and with AddressSanitizer/UBSan, then cover:
- a daemon with the fake pipeline in single- and multi-process mode
- malformed messages
- the shim with no daemon running
- the runner (`--no-checks`) and the analysis

Shell scripts are checked with `shellcheck run_eval.sh analysis/pull_results.sh`.
