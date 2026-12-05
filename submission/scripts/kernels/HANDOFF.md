# Handover: workspace, access, rules, and the custom-kernel work (Jetson Orin NX)

Written 5 Dec 2026 by the Claude session that did this work, for the teammate (human or Claude) taking it over.
Read it top to bottom once. Every command below has been run in this setup.

**Start here:** §0 access, §0.2 how we work, §6 current work.

**If your access is limited to `~/clonedrepos/interiitr/`** (as for the Claude taking this over):
- Everything you need is in this file and in `~/clonedrepos/interiitr/HANDOVER-kernels/`: this doc plus the Gantt
  charts of the `real400` runs.
- The previous session's memory notes (`~/.claude/...`) and scratch files (`/tmp/...`) are outside your reach. Their
  content is summarised here (§0.2).
- SSH to the Orin uses the user's `~/.ssh` keys. If `ssh box@white.goose-salary.ts.net` is refused from your sandbox,
  ask the user to allow it or to run the command (`! <command>` in the prompt).
- All results that matter also live on the Orin (`~/runs/kernels/`, `~/kernels_dev/`) and in git, so they're
  reproducible from there.

## 0. Access, machines and accounts

All SSH goes over Tailscale (tailnet `turtle-dorian` for the team boxes, `goose-salary` for the Orin). Keys are the
user's (`~/.ssh/godkey`, `~/.ssh/godkey.pem` on the laptop). Nothing secret is written here: if a key or password is
needed, ask the user. Sudo passwords are never stored.

| machine | how to reach it | what it is / notes |
|---|---|---|
| **Orin NX (the target)** | `ssh box@white.goose-salary.ts.net` | Jetson Orin NX 16 GB at **15 W, 4 cores online**. Every kernel is built and proven here. Never run `jetson_clocks`. Layout in §2 and `~/experiments/README.md`. |
| **kratos** | `ssh kratos` (= `xeon@kratos.turtle-dorian.ts.net`, key `~/.ssh/godkey`) | x86, RTX 5070 Ti 16 GB. Repo `~/SocialDivine` (`.venv`: torch 2.8.0+cu128; nvcc there is 12.4). Models `~/ext/sd_final2/models`. **Shared and busy**: about 23 users, load ~14, another team's inference service holds ~9 GB of the GPU. Used for training and preprocessing by the team; don't use it for kernel work. |
| **poseidon** | `ssh xeon@10.25.1.8` (the user wants the IP, not the `poseidon` alias) | Team GPU server. **As of 5 Dec its NVIDIA driver/library versions mismatch** (`nvidia-smi`: "Driver/library version mismatch", NVML 580.196): it needs a reboot (ask the user) before CUDA works. |
| **veldora** | `ssh mallya@veldora` (140.245.238.160) | The user's Ubuntu 24.04 arm64 cloud box. `mallya` = admin (sudo needs the user's password), holds the clones, `interiit-repo-search` (cron every 3 h) and logins. `ubuntu` = no sudo (plain `ssh veldora` logs in as ubuntu via the local config). `interiit` = locked-down user. Not used for this work. |
| **laptop** | (you are here) | Arch Linux, RTX 3060 (sm_86), nvcc 13.5, **no CUDA torch**: edit and sync only, don't test here. |

**GitHub:** repo `ManjotSingh08x/SocialDivine` (private). `gh` is logged in as the user. The user's PR is **#27**.
Don't merge to `main`; push only branches the user asked for.

### 0.1 Workspace

- `~/clonedrepos/interiitr/SocialDivine`: the main clone. **Other Claude sessions may work there** (a fork named
  `custom-cuda-coarse-kernels` existed). Don't change it.
- `~/clonedrepos/interiitr/SocialDivine-kernels`: **this work's git worktree** (branches `speedup-kernels`,
  `speedup-kernels-rerank-wip`, `rerank-cfog-fp64-experiment`). Use a WIP commit, never a bare `git stash`: the
  stash is shared across worktrees.
- `~/clonedrepos/interiitr/localdev/`: a small local dataset/venv (CPU torch). Not used here.
- Inside the repo:
  - `submission/` = the shipped solution (`code/sd/*`, `settings.py` = every tunable).
  - `code/sd/kernels/` = the kernel library.
  - `scripts/kernels/` = dumps, equivalence and Gantt tools, plus this file.
  - `tests/test_kernels_*.py` = the proofs.

### 0.2 How the user works (rules, from the conversation and saved memories)

- **Bit-identical, proven on real dumped inputs, on the Orin** (§1). Show numbers, not reasoning.
- **Commit only after a successful targeted test run.** Small tests, never the full suite. One kernel or step per
  commit, with the numbers in the message.
- **Autonomy** (memory "autonomous-runs"): queue long Orin runs back to back, set a watcher that wakes you when each
  finishes, report results with the comparison to the best previous run, and keep working meanwhile. Never leave the
  Orin idle when work is queued. **But ask before stopping or contaminating a running harness evaluation**: the user
  chose case by case (twice "stop it", once "run anyway").
- **Short, simple shell commands** (memory "simple-commands"): one purpose per command, no long chained one-liners
  with `eval` or nested quoting, so approvals are quick.
- **Never broad `pkill` / `docker kill`:** stop only your own processes by exact PID or container name. The
  permission classifier blocks the broad form.
- **Never edit the Orin's `~/code/SocialDivine`** (git pull only). Develop in `~/kernels_dev`. Runs go in
  `~/runs/<campaign>/`.
- The user writes tersely, often by voice ("JSON" = Jetson, "DSPack" = DSMAC, "PT" = PR). Ask if genuinely unclear.
  The user likes a short status table and a direct answer to "status ?".
- **Deadlines:** first submission 6 Dec 2026, final 12 Dec 2026 18:00 (`frozen/`, `README.md`, `report/`,
  `presentation/`). The frozen submission is not this branch: changes reach it only via a merged PR.

## 1. The goal and the rules the user set

Speed up the per-image pipeline stage by stage (CAEVL retrieval → DSMAC → rerank → DISK+LightGlue → PnP) with
custom CUDA C++ / C++ kernels for the **Jetson Orin NX 16 GB at 15 W**. The rules:

- **Proven by experiment, not by reasoning:**
  1. Dump real inputs from the production code.
  2. Run the original code and the kernel on the same inputs.
  3. Compare the numbers.
  4. Then check end to end (the pipeline's output with the kernel off vs on).
- **Bar: bit-identical.** Every kernel shipped so far is bit-identical, including float32/float64 maths, reached by
  measuring the reference's rounding order. If something can't be exact, say so and let the user decide.
- **Commit only after a successful run** of that kernel's tests on the Orin. Use small, fast, targeted tests, never
  the full suite. Commit messages carry the numbers.
- **The user's PR is #27** (`speedup-kernels` → `main`, https://github.com/ManjotSingh08x/SocialDivine/pull/27).
  Proven work goes into that branch and the PR description; don't merge to main.
- **The user wants autonomy** (see the memory notes): chain Orin runs, watch them, report results with the comparison
  to the previous best, keep working without being prompted. But **ask before stopping or contaminating a running
  harness evaluation** (the user chose each time). Keep shell commands short and readable.

## 2. Machines, paths, environment

| what | where |
|---|---|
| this worktree (laptop) | `~/clonedrepos/interiitr/SocialDivine-kernels` (git worktree of `~/clonedrepos/interiitr/SocialDivine`) |
| Orin NX (the target) | `ssh box@white.goose-salary.ts.net` (Tailscale; the short name `white` sometimes fails to resolve) |
| Orin repo clone | `~/code/SocialDivine`: **never edit; it only ever gets `git pull`** |
| Orin dev mirror (ours) | `~/kernels_dev/submission` (code, scripts, tests), synced by `submission/scripts/kernels/sync.sh push` |
| Orin experiment env | `source ~/experiments/env.sh` → `$MAP $MODELS $STORES $DRONE $RUNS $PY $KIT` (see `~/experiments/README.md`) |
| Orin python (host) | `~/uav_env/bin/python`: torch 2.8.0 / CUDA 12.6, nvcc 12.6, **OpenCV 4.11** (not the production one) |
| pytest on the Orin | not in uav_env; installed to `~/kernels_dev/pylib` → run with `PYTHONPATH=~/kernels_dev/pylib` |
| production images | `team4389:mid2-scipy` (what the team's T11 suite uses) and `team4389:endterm-jetson` |
| image stack | **Python 3.10.12** (not free-threaded: the GIL stays), numpy 1.26.4, **OpenCV 4.10.0**, torch 2.8.0, CUDA 12.6 runtime only (no nvcc) |
| harness | `~/code/team_kit/harness/evaluate.py`, runs the container `--read-only --network none --shm-size=2g` |
| laptop | RTX 3060 but no CUDA torch: **not used for testing**. kratos (x86 GPU server) is shared and busy: avoid. |

**Why tests run inside the image:** OpenCV 4.10 (image) and 4.11 (Orin host) can round differently, so anything
involving `cv2` (render, RIFT) must be proven inside `mid2-scipy`. Kernels that don't touch cv2 can be tested on the
host with `uav_env`.

**Production cuDNN flags:** `sd/disklg/lightglue.py` sets `cudnn.deterministic = True` when the T-tier Localiser
imports it. Every test and equivalence script imports `sd.disklg.lightglue` so the reference runs with the same flags.

## 3. Build, sync, load

```bash
# laptop: push this worktree's submission/{code,scripts,tests} to the Orin mirror (lib/ excluded, the Orin builds it)
submission/scripts/kernels/sync.sh push
# Orin: build lib/_sdk_sm87.so (setuptools, no ninja, about 5-6 min; -ffp-contract=off -fopenmp for host code)
ssh box@white.goose-salary.ts.net 'cd ~/kernels_dev/submission && TORCH_CUDA_ARCH_LIST=8.7 ~/uav_env/bin/python code/sd/kernels/build.py'
# laptop: bring the built .so + BUILD.json back to commit them (verify the source sha256s in BUILD.json match)
submission/scripts/kernels/sync.sh lib
```

- **Loader (`sd/kernels/__init__.py`):** `load()` refuses a library built for another torch version. Any failure →
  the Python path runs. The x86 twin has no sm build, so it runs Python.
- **Switches:** `settings.KERNELS` holds one switch per call site; overrides look like `{"KERNELS.render": false}`.
- **Gotcha with the mirror:** `sync.sh` uses tar and doesn't delete files. Remove stale files on the Orin by hand
  (e.g. an old `.cu`), or they get built into the library.

## 4. What is shipped (branch `speedup-kernels`, HEAD `6aa0f3a`, pushed, all in PR #27)

`settings.KERNELS = {"retrieval", "dsmac_peaks", "dsmac_grad", "render", "phasecong"}` all on.

| kernel | replaces | proof | speed |
|---|---|---|---|
| `retrieval` (`csrc/retrieval.cpp`) | `toks[near].astype(f32) @ qt` + `nms_topk` | scores and picks bit-identical, 30/30 frames | 8.2× |
| `dsmac_peaks` (`dsmac_peaks.cu`) | `dsmac.peaks` (r = 128 max filter) | bit-identical, 30/30 + synthetic | 18.9× |
| `dsmac_grad` (`dsmac_grad.cu`) | `_grad` + mag / atan2 / polar | bit-identical to cuDNN, memory ≤ reference, no leak | 1.7× |
| `render` (`render.cu`) | DSMAC's `MapSet.render` (interp + 2× `cv2.remap`) | bit-identical, 30/30 discs, in image | 10.4× |
| `phasecong` (`phasecong.cu`) | rerank phase congruency after the IFFTs | M/m/A bit-identical on 2,759 tiles | 2.0× (rerank 1.10×) |

**Full `real400` harness run** (Orin 15 W, `mid2-scipy`, `centred_map`), branch `6aa0f3a` vs `main` `55bd436`:
- Points 3,289 = 3,289; accuracy 0.8223 both; 399/400 answers identical to the coordinate.
- Latency mean **9.49 vs 10.94 s**, p50 8.24 vs 10.19 s, p90 18.28 vs 19.86 s, max 29.01 vs 29.17 s.
- Stage means:

  | stage | `main` | branch |
  |---|---|---|
  | DSMAC | 1.548 s | 0.324 s |
  | rerank | 4.132 s | 3.822 s |
  | fine matching | 5.179 s | 5.274 s |

- Runs on the Orin: `~/runs/kernels/real400_k5_on`, `~/runs/kernels/real400_main55`.
- Gantt chart: `scripts/kernels/gantt.py` (reads `info["tl"]` from `serve.stderr.log`).

**Not shipped:** branch `rerank-cfog-fp64-experiment` (`44da6d2`). It holds a fused float64 CFOG-feature kernel,
bit-identical but 0.8× (float64 FMA-bound on the Orin GPU).

## 5. Findings that cost time (and will again if forgotten)

- **cuDNN fp32 convolutions** here are plain `fmaf` with taps in row-major order. TF32 is *not* used (it matched
  2–45%). The float64 13-tap CFOG blur is also fma in tap order.
- **numpy float64 scalar `x**2`** is libm `pow(x, 2.0)`, not `x*x` (they differ in 252/300k values). C++ code that
  reproduces numpy must call `pow` with an opaque exponent (GCC folds `pow(x, 2.0)` otherwise).
- **torch divides by a Python scalar** as a multiply by its float32 reciprocal (`x * (1/3)`, not `x / 3`).
- **torch's CUDA sum over a length-6 dim** uses 4 accumulators: `(a0+a4, a1+a5, a2, a3)`, combined in order.
- **torch complex `abs`** is `hypotf`.
- **`cv2.remap` 4.10 aarch64 float sum** is `fma(S3,w3, fma(S2,w2, fma(S0,w0, S1*w1)))`. Coordinates use
  `cvRound(x*32)` half-even, with a 32×32 float weight table.
- **Memory:** an extra Python reference keeps a big tensor alive (a helper's caller held `Mf` → +62 MB on a 3.9k
  disc). Keep `del` order identical to the reference. The first-call LUT cache (17 KB) is not a leak.
- **Orin float64 on the GPU is very slow:** exact float64 kernels rarely beat cuDNN.
- **Rerank threads are GIL-starved:** 1.47 of 4 cores busy, tasks get 24–41% of a core. *But* the rerank's critical
  path is the main thread's GPU calls: `rerank_t['cfog']` ≈ GPU float64 CFOG features (~1.2 s) + NCC (~0.8 s), not
  the threads.
- **Never `pkill`/`docker kill` broadly** (the permission classifier blocks it, and it could hit others' jobs). Stop
  your own processes by exact PID / container name.

## 5b. The workflow for one new kernel (what every shipped kernel went through)

1. **Profile on the Orin first:** wrap the call sites with timers, sync CUDA, use the dumps. Pick the target from
   the numbers. Twice the obvious target was wrong (CFOG float64, the rerank threads).
2. **Read the reference op by op:** every torch / numpy / cv2 op rounds once; note broadcasts, scalar ops, reductions.
3. **Write the kernel with a `mode` switch** for each rounding order you can't know (FMA or not, tap order, sum split,
   `abs` implementation). Register it in `csrc/sdk_ops.cpp` (schema) + `TORCH_LIBRARY_IMPL` in the `.cu`.
4. **Experiment test:** per stage, the % of bit-equal values for each mode against the reference, under production
   flags and, for cv2, inside the image. Pick the mode that hits 100%. If none does, find the missing op (the scalar
   reciprocal and the 4-accumulator sum were found this way).
5. **Gate test:** whole function bit-identical on every real input, 0 bytes leaked, peak memory ≤ reference, plus
   timing.
6. **Wire it behind `settings.KERNELS["name"]`, off.** Commit kernel + test + rebuilt `.so` (BUILD.json sha256s must
   match the sources).
7. **End to end:** `equiv_candidates.py` (coarse) or `equiv_rerank.py` (rerank), off/on/off/on, identical output.
   Then switch it on, re-run the regression tests with the new library, commit, push, update the PR description.
8. **When it matters:** a full `real400` harness pair against `main` for latency and accuracy, plus the Gantt chart.

## 6. In progress (uncommitted on the laptop until this handoff → now on branch `speedup-kernels-rerank-wip`)

The user asked for two things, then into PR #27 once proven:

1. **Rerank CPU work in worker processes** (`sd/rerank_procs.py`, `settings.RERANK_PROCS`, default 0).
   - RIFT + the CPU share of CFOG run in spawn processes (the team's `sd/hh/workers.start_pool`), with arrays in
     shared memory (~430 MB, within the harness's 2 GB `/dev/shm`).
   - Wired in `rerank.HandcraftedReranker`. At the end of each frame, outstanding tasks are cancelled or awaited.
   - **Proven identical:** `equiv_rerank.py --kernels "" --set RERANK_PROCS=3` gives 30/30 frames identical (order,
     CFOG peaks, RIFT inliers, cosine).
   - **But only 1.01× faster**, because the GPU path, not the threads, is critical.
   - **Share sweep with processes on** (`RERANK_PROCS=3`):

     | `RERANK_CFOG_GPU_SHARE` | result |
     |---|---|
     | 0.75 (current setting) | 1.01× |
     | 0.5 | **0.94×, slower** (still 30/30 identical) |
     | 0.25, 0.0 | were still running when I left. Their output is only in my session's /tmp, which you can't see. Re-run with the §7 command if you want them. |

     The 4 cores at 15 W saturate once more CFOG moves to the CPU, so lower shares are unlikely to win.
   - **Current conclusion:** worker processes are exact but don't speed up the rerank on this hardware. Keep
     `RERANK_PROCS = 0` unless a measurement says otherwise. The rerank's real limit is the GPU's float64 CFOG
     features + NCC on the main thread.
2. **Render rerank tiles with the GPU render kernel:** `rerank._tile` behind `settings.KERNELS["rerank_render"]`
   (not yet in the dict, so off). Written, **not yet tested**. Prove it with
   `equiv_rerank.py --kernels rerank_render` (in the image), then with both changes together.

After that:
- Run the full `real400` harness pair again (branch vs `main` HEAD) as in §7.
- Update PR #27's description (`gh pr view 27 --json body -q .body > body.md`, edit, `gh pr edit 27 --body-file body.md`).
- Merge the WIP branch into `speedup-kernels` only after the proofs.

Ideas ranked, not started:
- Exact order-statistic select instead of full sorts for the CFOG / phase-congruency medians (~0.1–0.2 s).
- Non-exact speed/accuracy trade-offs, only if the user decides: `RERANK_N` 128 → 64, CFOG float32 (368/400 identical
  orders), early stop.
- Fine matching is now the largest stage (5.2 s per frame).

## 7. Command cheat sheet (Orin)

```bash
# per-kernel tests on the host (dumps from scripts/kernels/dump_coarse.py)
cd ~/kernels_dev/submission && SD_KERNEL_DUMPS=~/kernels_dev/dumps/tune100 PYTHONPATH=~/kernels_dev/pylib \
  ~/uav_env/bin/python -m pytest -q -s -p no:cacheprovider tests/test_kernels_{infra,dsmac,retrieval,dsmac_grad}.py

# tests that involve cv2: inside the image (render, rerank)
source ~/experiments/env.sh
D="docker run --rm --runtime nvidia --network none --read-only --tmpfs /tmp:size=4g,exec --shm-size=2g -e HOME=/tmp \
 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/pylib -v $HOME/kernels_dev/submission:/data/sub:ro \
 -v $HOME/kernels_dev/pylib:/pylib:ro -v $MAP:/data/map:ro -v $STORES/centred_map:/data/preprocess:ro"
$D -v ~/kernels_dev/dumps/tune100:/dumps:ro -e SD_KERNEL_DUMPS=/dumps --entrypoint python3 team4389:mid2-scipy \
   -m pytest -q -s -p no:cacheprovider /data/sub/tests/test_kernels_render.py
$D -v ~/kernels_dev/dumps/rerank_real400:/dumps:ro -e SD_RERANK_DUMPS=/dumps --entrypoint python3 team4389:mid2-scipy \
   -m pytest -q -s -p no:cacheprovider /data/sub/tests/test_kernels_phasecong.py

# rerank end to end (30 real400 frames): kernels / settings off vs on, identical order + signals required
$D -v ~/kernels_dev/dumps/rerank_real400:/dumps:ro --entrypoint python3 team4389:mid2-scipy \
   /data/sub/scripts/kernels/equiv_rerank.py /dumps --kernels "" --set RERANK_PROCS=3 --set RERANK_CFOG_GPU_SHARE=0.25

# coarse stage end to end: Localiser.candidates off vs on (needs models + dataset mounts)
$D -v $MODELS:/data/models:ro -v $DRONE/real400:/data/dataset:ro -e SD_MODELS=/data/models --entrypoint python3 \
   team4389:mid2-scipy /data/sub/scripts/kernels/equiv_candidates.py /data/dataset \
   --kernels retrieval,dsmac_peaks,dsmac_grad,render --n 10

# full real400 harness pair: stage code dirs under ~/runs/kernels/_code/<name> (copy of the mirror's code, or
# `git archive main submission/code` + `cp -rn ~/code/vendor/.`), overrides.json {"DIAG_STDERR_TEE": true},
# then a queue script like ~/runs/kernels/_launch/run_pair5.sh (nohup; one run at a time; ~65 + 75 min)
```

**Dumps on the Orin:**
- `~/kernels_dev/dumps/tune100`: 30 frames of `rand42_tune100` (retrieval / DSMAC inputs).
- `~/kernels_dev/dumps/rerank_real400`: 30 frames of `real400` (rerank inputs from `scripts/rerank_dump.py`).
