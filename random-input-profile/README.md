# Random-input encoder profiling (Jetson Orin NX, 15 W)

This folder profiles the candidate encoders, one batch-1 forward pass at a time, on random 3-channel images. Preprocessing is assumed to be done already and is not timed. Each (model, precision, input size) is recorded as one CSV row with:

- latency: mean, std, median, p90/p99, min/max over all timed iterations
- memory: weights, peak allocated, activations, allocator reserved, process RSS, system RAM
- GPU and CPU utilisation, GPU clock, power (`VDD_IN`, `VDD_CPU_GPU_CV`), energy per image and GPU temperature

`run.sh` runs on the Jetson and uploads results to Google Drive. `analysis/` runs on the laptop.

> **To run it:** follow [RUN_ON_JETSON.md](RUN_ON_JETSON.md). It covers every step from SSH-ing in and fetching the `drone-encoder-profiling` branch to the analysed results on the laptop.

## Candidates

| Key | Model | Native input |
|---|---|---|
| `dinov2_s14_reg` / `_b14_reg` / `_l14_reg` | DINOv2 ViT-S/B/L/14 with registers | 224×224 |
| `dinov3_s16` / `_splus16` / `_b16` / `_l16` | DINOv3 ViT-S/S+/B/L/16 | 224×224 |
| `convnext_t` / `_s` / `_b` / `_l` | DINOv3 ConvNeXt T/S/B/L | 224×224 |

Every model also runs at each size in `INPUT_SIZES`, which defaults to `native 336x336`. 336×336 is the query crop the geoloc pipeline uses (ADR-010). It has 2.25× the pixels of 224×224, and attention cost grows faster than that, so judge models against the time budget using the 336 numbers. ViT sizes must be divisible by the patch size: 14 for DINOv2, 16 for DINOv3.

Each run times `NUM_IMAGES` distinct random images (default 100), once each, after `WARMUP` untimed passes (default 10). Timing continues, cycling through the images, until at least `MIN_SECONDS` have passed (default 5 s). The mean, std and percentiles are over all timed passes. Settings:

- `ITERS` cycles through the same images more times.
- `MIN_SECONDS` sets the minimum timing window. Fast models finish 100 images in a second or two, so this guarantees the utilisation and power sampler (every 20 ms) about 250 or more readings over a steady window.
- `SMOKE=1` is a quick end-to-end check: 10 images, no minimum duration, 5 s cooldown. Its latency numbers are fine, but don't trust its utilisation or power figures.

## Rules enforced by `run.sh`

- **15 W only.** The script reads the 15 W mode ID from `/etc/nvpmodel.conf`, switches to it if needed (using `sudo nvpmodel`), and aborts if the mode isn't `15W`.
- **No clock locking or overclocking.** It aborts if GPU or CPU min frequency equals max frequency, which is what `jetson_clocks` does. Fix with `sudo jetson_clocks --restore`, or reboot.
- **Mode is re-checked after the run.** The result is saved in `run_meta.json`, and every CSV row carries `power_mode`.

## Setup on the Jetson (once)

1. JetPack 6 (L4T R36.x), with Docker and the NVIDIA container runtime. Both ship with JetPack; check with `docker info | grep -i runtimes`. Add yourself to the docker group, or set `DOCKER="sudo docker"` in `config.env`.
2. Set `BASE_IMAGE` in `config.env` to the L4T PyTorch image that matches your L4T release (`cat /etc/nv_tegra_release`), e.g. `dustynv/l4t-pytorch:r36.4.0`.
3. Google Drive setup with rclone. The Jetson runs rclone through its Docker image, so it doesn't need rclone installed. The laptop needs it only to create the login token.
   - On the laptop, install rclone and run `rclone authorize "drive"`. Log in in the browser and copy the token it prints.
   - On the Jetson, create the remote with the token:
     ```bash
     mkdir -p ~/.config/rclone
     docker run --rm -it --user "$(id -u):$(id -g)" -v ~/.config/rclone:/config/rclone rclone/rclone:1.68.2 config
     ```
     Choose `n` (new remote), name it `gdrive`, storage `drive`, leave the client id empty, scope `1`, answer `n` to "Use web browser", and paste the token.

## Run (Jetson)

```bash
cd random-input-profile
bash run.sh                                          # everything in config.env
SMOKE=1 MODELS=dinov3_s16 PRECISIONS=fp16 bash run.sh   # quick check first
SMOKE=1 bash run.sh                                  # all models, 10 images each
INPUT_SIZES="336x336 448x448" bash run.sh            # other sizes
UPLOAD=0 bash run.sh                                 # skip the Drive upload
bash run.sh --attach                                 # after reconnecting: follow the latest run
```

**Safe to disconnect.** `run.sh` runs the checks in your terminal, so the `sudo nvpmodel` password prompt works. It then starts a detached background worker (`setsid nohup`) and follows its log. Ctrl-C or an SSH drop only stops the log view, not the run. Reconnect with `bash run.sh --attach`. Use `--foreground` to run without detaching.

**Progress.** The log shows:
- the Docker build steps
- a `[k/N] model precision size | elapsed | ETA | failed` header per run
- the load, warmup and timing phases with iteration counts
- a one-line result per run
- cooldown and temperature waits
- rclone upload stats

What it does:
1. Preflight checks.
2. Enforces 15 W and refuses locked clocks.
3. `docker build`, which downloads the dinov2 and dinov3 code at the commits pinned in `config.env`.
4. Starts a host `tegrastats` log.
5. Runs the container, one process per (input size, model, precision), with a cooldown before each.
6. Writes `results/<host>_<stamp>/` and uploads it to `gdrive:drone-encoder-profiling/<host>_<stamp>/`.

A failed upload leaves the results in place. Re-run it with `bash upload.sh results/<host>_<stamp>`.

Output files per run:

| File | Contents |
|---|---|
| `results.csv` | one row per (model, precision, input size). `status=failed` rows carry the error, e.g. OOM |
| `run_meta.json` | power mode before and after, clock ranges, commits, config |
| `tegrastats.log` | whole-run power, temperature and clocks (to check for throttling) |
| `run.log` | full console output (build, every run, upload) |

### Weights (off by default)

Latency and memory don't depend on weight values, so models use random init and no checkpoint is needed. To load real weights anyway, set `USE_WEIGHTS=1`:

- DINOv2 weights download from Meta's public URLs.
- For DINOv3, copy `bench/weights.example.env` to `bench/weights.env` and fill in the gated URLs.

Downloads are cached in `.cache/`.

**Model code for browsing.** `.cache/models/dinov2` and `.cache/models/dinov3` hold the same upstream snapshots the Docker build downloads. They are source code only, with no weights. They're useful for reading the architectures and for a laptop dry run:
`python bench/bench_encoders.py --model dinov3_s16 --models-dir .cache/models --allow-cpu --allow-any-power-mode --csv /tmp/dry.csv`

## Analysis (laptop)

```bash
cd random-input-profile/analysis
source ~/Files/Code/InterIIT/SocialDivine/.venv/bin/activate   # the repo's single venv (setup: docs/dev_setup.md)
bash pull_results.sh box@white   # Jetson -> analysis/data/ over SSH (your user@host)
python analyze.py                # -> analysis/out/
```

`pull_results.sh user@host` copies every finished run from the Jetson with scp. Add `latest` to copy only the newest run, or a path to copy one run or a different results folder. It skips runs already in `analysis/data/` (`FORCE=1` re-copies them) and runs still in progress. The remote directory defaults to `~/SocialDivine/random-input-profile/results`.

It writes these to `analysis/out/`:

| File | Contents |
|---|---|
| `summary.csv` | one row per model × input size × precision. If a configuration ran more than once, the latest run is kept |
| `failed.csv` | failed runs |
| `issues.csv` | rows not run at 15 W, or where the GPU clock dropped below 90 % of its mean (throttling) |
| `latency.png`, `memory.png`, `gpu_util.png`, `energy.png`, `latency_vs_memory.png` | plots |

## CSV columns

| Column | Meaning |
|---|---|
| `mean_ms`, `std_ms`, `median_ms`, `p90_ms`, `p99_ms`, `min_ms`, `max_ms` | forward-pass time per image (CUDA events), over `iters_run` timed passes over `num_images` distinct images |
| `weights_MB` | GPU memory allocated by the model after loading |
| `inputs_MB` | GPU memory taken by the `num_images` input images |
| `peak_alloc_MB` / `activation_MB` | peak allocated during timing / that peak minus weights and inputs (memory the forward pass needs) |
| `peak_reserved_MB` | PyTorch caching-allocator footprint |
| `proc_rss_peak_MB` | process peak RSS (includes the CUDA context) |
| `sys_ram_before_load_MB` / `sys_ram_used_max_MB` | system RAM used before loading / max during timing. Orin's 16 GB is shared by CPU and GPU |
| `gpu_util_mean` / `gpu_util_max` | GPU load (%) sampled every 20 ms during timing (`samples` = number of readings) |
| `gpu_freq_mean_mhz` / `gpu_freq_min_mhz` | GPU clock during timing (a drop means throttling) |
| `cpu_util_mean` / `cpu_util_max` | all-core CPU utilisation (%) |
| `power_in_mean_mW` / `power_in_max_mW` | whole-module input power, `VDD_IN` |
| `power_cpu_gpu_cv_mean_mW` | CPU + GPU + CV rail |
| `energy_per_inf_mJ` | `power_in_mean_mW` × `median_ms` |
| `gpu_temp_max_C` | max GPU temperature during timing |
| `attn_backend` | `sdpa` or `xformers` (DINOv2 uses xFormers if installed) |

Timings are eager PyTorch at batch 1, with the input already on the GPU. TensorRT will be faster.

## Precision options

| Option | Behaviour |
|---|---|
| `fp32` | the model as built |
| `fp16`, `bf16` | weights and input cast to that type, which is representative of deployment memory |
| `amp_fp16` | autocast with fp32 weights |
