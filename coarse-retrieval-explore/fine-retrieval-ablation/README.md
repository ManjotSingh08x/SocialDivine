# Fine-retrieval ablation

**Question:** when the fine stage fails to localise a drone frame, *which component* fails?

The candidates to blame:
- SuperPoint keypoints (SP);
- the LightGlue matcher (LG) or its weights;
- the satellite crop margin and resolution;
- RANSAC and the acceptance rules.

We swap **one component at a time** and measure, on the standard split, where the true match is lost.

This folder is self-contained:
- scripts, the Colab set-up, frozen choices and tracked results live here;
- raw results go to `results/`, which is git-ignored and mirrored to Google Drive;
- conclusions go to [RESULTS.md](RESULTS.md).

**Start here if you want to fix things:**
- [FIXES.md](FIXES.md): the problem explained from scratch, the theory and literature, the results with exact numbers, the baseline and proposed configurations, and the next experiments.
- [DISCUSSION.md](DISCUSSION.md): the decision log of how we got here.

> For agents and teammates picking this up: read *Current workload* first (what is running right now), then *Status*, then *Connecting*, then *The plan*. Every step has a command, and every result has a file.

---

## Current workload (handoff, updated 2026-12-01 02:55 IST)

**Phase:** FIXES §9.2 (fine-tuning DISK MINIMA-style; code in `../fine_retrieval_exp/`) plus §9.1 (sweeps that need no training). The plan is at `~/.claude/plans/eager-leaping-wombat.md`, summarised in FIXES.md §9.

**Reporting rule (from the user):** report every trained result as a **delta against pretrained zero-shot DISK + official LightGlue** (`F_disk`), never as a standalone number.

### Results so far

| what | result |
|---|---|
| Base DISK-LG, 9.1 sweep (kratos, frozen on tune, test run once) | setting s1 (1,024 keypoints, ×1.0), margin m0.30, thr 12: **5.41 points on test, 0 wrong**. **vs production:** +2.75 [2.27, 3.23]. **vs the ablation's DISK ×1.5 (5.45):** −0.05 [−0.35, +0.26], i.e. a tie. Refinement and fallback were *off* by the tune rules. Files: `gdrive:socialdivine/fre/results/`, `fre/frozen_kratos/`. |
| Stage 1, DISK descriptor adapter (synthetic thermal, InfoNCE), stopped at about 71 % | **Δ nnprec6 vs zero-shot DISK, 180 tune true tiles:** +0.006 at 5 %, −0.010 at 33 %, −0.014 at 66 %; Δ rep6 = 0. Synthetic val top-1 rose from 0.26 to 0.49, which points to a **sim-to-real gap**: gate 1a (≥ +0.05) is failing. Checkpoints: `gdrive:socialdivine/fre/live/desc_disk_adapter/ckpt_p33.pt`, `ckpt_p60.pt`, `ckpt_p67.pt`, `last.pt`. |
| Pair bank | 120 shards × 1,000 pairs (about 53 GB) at `gdrive:socialdivine/fre/bank`. Copies also live on kratos (`~/social/fre_drive/fre/bank`) and on the pragyan H100 (`~/flame/fre_drive/fre/bank`). |

### Running now: three LightGlue retrains on Colab

All three run in parallel. Their question: does retraining LightGlue (on our descriptor, or on official DISK) beat `F_disk`? Gate 1b is `inl_gt12` above `F_disk`.

| job (run name) | descriptor | samples | Colab VM endpoint | done marker |
|---|---|---|---|---|
| `lg_disk_pilot_p67` | stage-1 `ckpt_p67.pt` | 300k | A100, session `fre-colab-pilot`, endpoint `gpu-a100-s-ass1c0-2mgawtjoefn7s` | `fre/runs/PILOT_DONE_lg_disk_pilot_p67` |
| `lg_disk_official` (stage 2b, the MINIMA control) | official DISK | 800k | G4 (RTX PRO 6000, 96 GB), session `fre-colab-2b`, endpoint `gpu-g4-s-usw4a0-1xaogyp2chiuc` | `fre/runs/PILOT_DONE_lg_disk_official` |
| `lg_disk_pilot_p33` | stage-1 `ckpt_p33.pt` | 300k | A100, session `fre-colab-p33`, endpoint `gpu-a100-s-ass1c0-15tazwsrkd9xj` | `fre/runs/PILOT_DONE_lg_disk_pilot_p33` |

**State at 02:55 IST, 2026-12-01.** All three run the fast code (GPU jitter, fused attention, batched loss), each under a live self-stop watcher:

| run | progress | speed | 33% milestone (IST) | training ends (IST) |
|---|---|---|---|---|
| p67 | 81k/300k | 17–22 pairs/s, GPU 83–87% (was 11 pairs/s at 35%) | about 03:10 | about 06:30 |
| official DISK | 122k/800k | 32–58 pairs/s (was 13.7) | about 03:50 | about 07:00–08:15 |
| p33 | restarted at 45k (21:18 UTC) | expect about p67's | about 03:45 | about 07:00–07:30 |

**First milestone (p67 @ 33%, true-tile funnel, 175 tune frames, paired against `F_disk`, mean delta with bootstrap 95% CI):**
- `inl_gt12`: +145 [+124, +167]; better on 146 frames, worse on 2. Median goes from 215 to 361. **Gate 1b passes.**
- `match_gt12`: +220.
- `nnprec6`: −0.014. The descriptor is still worse than zero-shot DISK.
- `rep6`: 0.

**Its points (`protocol`) evaluation CRASHED:** `FileNotFoundError` on `os.replace` in `ablate.write_npz`, writing `results/tune/MS_…` caches on the rclone Drive mount. To fix, re-run `milestone_eval.py --kind lg --ckpt <live/lg_disk_pilot_p67/ckpt_p33.pt> --pct 33 --extractor <desc ckpt_p67.pt>` with `results/` on local disk (kratos, or a VM with a local results dir, synced afterwards). Later milestones may hit the same crash.

**Caveat:** more true-tile inliers could also mean more inliers on wrong tiles. Only the points evaluation answers that.

Session names are known only to the **laptop's** `colab` CLI; on kratos these sessions show as `[?] <endpoint>`.

**Live training log** (written line by line, because the VM's run folder is linked to Drive): `gdrive:socialdivine/fre/runs/<run>/log.jsonl`. `fre/live/<run>/` only updates at each 5% checkpoint.

**What each VM does** (`colab/colab_pilot.sh`, launched from the kernel by `colab/selfstop_install.sh`):
1. bootstrap;
2. copy the bank from Drive to local disk;
3. `train.py lg … --crop 512`.

**Checkpoints and evaluation:**
- Every 5 %, `last.pt` (overwritten) and the log go to `gdrive:socialdivine/fre/live/<run>/`.
- At 33 / 67 / 100 %, milestone checkpoints are evaluated on the 180 tune frames against `F_disk`, with results in `gdrive:socialdivine/fre/results/milestones/MS_<run>_p<pct>.json` (mirrored to `fre/results_pilot/milestones`). Report them as deltas against `F_disk`; `analyze_milestones.py` writes `REPORT.md`.

**Self-stop:** the self-stop watcher in the kernel ends the VM on the done marker, after 30 min idle, or at the 24 h cap.

**Logs:** `gdrive:socialdivine/logs/colab/<run>/pilot*.log` and `logs/selfstop_<host>.log`.

### What keeps it alive (laptop can be off)

- **SSH drops:** jobs are launched from the Colab kernel, not over SSH, so a dropped SSH connection cannot kill them.
- **Checkpoints:** every 5 % on Drive. A relaunch on any machine resumes from there. `train.py claim_run` is an owner lock in `live/<run>/OWNER`, so two machines never train the same run; a silent owner counts as stale after `FRE_OWNER_STALE_MIN` (45 min for pilots).
- **Keeper on kratos** (`colab/pilot_keeper.sh` via `colab/kratos_keeper.sh`, tmux session `pilot_keeper` on kratos). Every 10 min, for each job that is not done and whose VM endpoint is gone from `colab sessions`, it runs `colab/pilot_launch.sh` with a new session name `<session>-r<k>`. That launch:
  - takes the next GPU (H100 > A100 > G4), retrying for up to 12 h;
  - mounts Drive with rclone;
  - launches from the kernel with self-stop.

  At most 5 relaunches per job.

  **Keeper state on kratos:** in `~/.cache/socialdivine_colab_pack/`: `endpoint_<run>`, `relaunches_<run>`, `pilot_<run>.log`, `pilot_keeper.log`.

  **Colab CLI on kratos:** at `~/colabcli` (`~/.local/bin/colab`). Its OAuth token is in a file keyring (`~/.config/python_keyring/keyringrc.cfg`). If the token expires, the user logs in again with `ssh -t kratos '~/.local/bin/colab sessions'`.

### How to check / take over

```bash
ssh kratos 'tail -20 ~/.cache/socialdivine_colab_pack/pilot_keeper.log; ~/.local/bin/colab sessions'
rclone cat gdrive:socialdivine/fre/live/<run>/log.jsonl --tail 3000 | tail -3     # seen / samples, loss, s_per_step
rclone lsf gdrive:socialdivine/fre/runs/ | grep DONE                               # finished jobs
rclone copy gdrive:socialdivine/fre/results_pilot/milestones /tmp/ms && cat /tmp/ms/REPORT.md
```

**To move a job elsewhere** (kratos GPU, pragyan H100 at `chayan@192.168.184.71`, using `~/flame/fre_h100_*.sh`):
1. Stop the keeper.
2. Stop the Colab VM.
3. Run the same `train.py lg` command with `FRE_SYNC_CMD` set. It resumes from the Drive checkpoint once the old owner's lock goes stale, or at once if the lock is `released`.

### After the pilots finish

1. Compare each pilot's milestone deltas against `F_disk`; `analyze_milestones.py` writes `REPORT.md`.
2. Arms that pass gate 1b go through the same 9.1 sweep as base DISK (FIXES §9.1; `../fine_retrieval_exp/sweep.py` steps settings → margins → choose → refs → extras → test), then test once with paired bootstrap against the base DISK result above.
3. If gate 1a stays failed, the next lever is the training **data**, not more steps: a thermal translator, `--p-visible`, or `--mode full`. See FIXES §9.2 caveats.
4. Write results into `../fine_retrieval_exp/RESULTS.md` and FIXES.md. Never run git writes; hand the user the commands.

### Speed fix for LightGlue training (2026-12-01)

The first pilot ran at about 11 pairs/s with only about 35% GPU use on an A100. A profile on kratos found two causes:
- The query jitter ran on the CPU, despite its docstring.
- `flash=False` built explicit keypoint×keypoint attention matrices, so the backward pass took about 2× the forward.

**What changed:**
- `train.py gpu_query` now does the jitter and the fill on the GPU.
- Training runs with `flash=True`, i.e. fused SDPA with the padding masks. `--no-flash` restores the old path.

**Measured on kratos (batch 4):**
- 6.5 → 8.5 pairs/s;
- peak memory 12.9 → 8.7 GB;
- the loss agrees to 0.08%;
- gradient cosine 0.990 (the fused attention runs in fp16).

**Third fix, the main one: batched loss** (`fre/lgtrain.py`; the old per-pair version is kept as `pair_losses_batched_ref`):
- `gt_assignment_batched` plus NLL/confidence loss on the padded tensors, with one host sync per step.
- Checked on kratos: 26 tests pass; on real pairs the loss difference is 0 and the gradient cosine is 0.99997.
- On Colab the A100s went from 11 to 17–22 pairs/s, and the G4 from 13.7 to 32–58.

**Remaining hotspot:** per-image detect/describe in `feats.extract_batch` (about 40% of a kratos step, with many GPU syncs).

**How it was rolled out:**
- The official-DISK (G4) and p33 VMs got the new files copied in before `train.py` started.
- p67 is restarted on its own VM after a checkpoint by `colab/restart_at_ckpt.sh`. That script copies the pilot script to Drive and re-arms the self-stop from the kernel (`FORCE_RESTART`). `colab_pilot.sh` then skips bootstrap via `PILOT_FAST`, because the repo already exists at the same commit and the bank is local.

### Gotchas (learned the hard way)

- **"Already-active SSH session (HTTP 429)":** when the client that held a VM's SSH master connection dies, Colab keeps counting the connection as open for hours. This happened when the Claude session restarted. The VM and its job are unaffected. Inspect through Drive (`logs/colab/<run>/`, `fre/live/<run>/log.jsonl`), and use the `colab` CLI's kernel commands (`restart-kernel`, and `exec` through `selfstop_install.sh`), which don't need SSH.
- **Never rewrite a running script in place** (bash reads it incrementally; it executed garbage once). Write `x.new` and `mv`, or use a new name. Pilot scripts on Drive are versioned: `code/colab_pilot_<run>_<timestamp>.sh`.
- **`selfstop_install.sh` now confirms the launch from the cell's own output** ("blocking watcher started" in `~/.cache/socialdivine_colab_pack/selfstop_exec_<session>.log`). Before this fix, a stale `colab status` BUSY once made it detach before the cell ran: the kernel restarted with no watcher and the restart never happened. Always verify on Drive (`logs/selfstop_<host>.log` must show a new "launched … armed" pair).
- **To restart a job on its own VM** (code change; at most a few minutes lost): upload the code overlay to Drive (`gdrive:socialdivine/code/overlay.tar`, rclone, same HEAD), then run `AFTER=<last ckpt seen> colab/restart_at_ckpt.sh <session> <run> <ckpt|official> <samples>` on the laptop. It waits for the next checkpoint and for any running milestone evaluation, then restarts through the kernel. `colab_pilot.sh PILOT_FAST` skips bootstrap.
- **No compute on the user's laptop** (tests, smoke runs, benchmarks): run them on kratos (`~/social/SocialDivine/.venv`, rsync code from the laptop first).
- **The self-stop's kill list** (`selfstop.py PATTERNS`) must include the pilot driver (`colab_pilot`). Otherwise a relaunch kills only `train.py`, the old driver then writes its DONE marker, and the watcher stops the VM.

- **Long jobs must start from the kernel** (`selfstop_install.sh … "<cmd>"`). A process started over `colab ssh` dies when the connection closes.
- **One SSH connection per Colab VM.** Use the per-session config (`-F ~/.cache/socialdivine_colab_pack/ssh_config_<session>`), or the `Host colab-*` block in the laptop's `~/.ssh/config`.
- **Never `ssh` or `colab ssh` to a session name that does not exist:** it silently creates a new billable VM.
- **Never `pkill -f <pattern>`** when the pattern is in your own command line; kill by PID.
- **`colab status` BUSY/IDLE** is only the local CLI's record. Liveness is the endpoint in `colab sessions`, plus the Drive logs.
- **rclone uploads a file only when it is closed.** Write logs locally and sync them.
- **Each pilot needs its own** done marker, log folder and script copy (`code/colab_pilot_<run>.sh`). Never rewrite a script that bash is running.
- **The pragyan H100 server is shared:** touch only our own processes, and keep ≥ 80 GB of disk free.

---

## Status

| step | where | state |
|---|---|---|
| Crop-margin tune (11 configs × 180 tune frames, MINIMA-LG) | laptop | **done**, see [RESULTS.md](RESULTS.md#crop-margin-tune) |
| Margin selection frozen (baseline / safe / best) | laptop | **done**: `../fine_sweep/frozen/margin_minimalg2048.json` |
| Margin test, once (3 configs × 320 test frames) + renderer check | laptop | **done**: test 2.59 → 4.63 (safe) / 4.57 (best), 0 wrong answers |
| Colab runtime (L4) + Drive data | Colab | **done** (inputs, derived pyramid, weights, all results on `MyDrive/socialdivine/`) |
| Ablation harness (`ablate.py`, `matchers_extra.py`, `easy_pairs.py`) + tests | laptop | **written**; 10 synthetic tests pass; laptop A0 parity exact (0 flips, 0 Δ inliers on 92 candidates) |
| T3 easy pairs, small sample (3–5 pairs each, laptop CPU) | laptop | **done**: all pass, see [RESULTS.md](RESULTS.md#t3-easy-pairs-smoke) |
| Arms A0, T1–T9 and T3 at full size, tune + selection + test once + margin regrid (DISK, ALIKED) | Colab | **done** 2026-11-29: DISK+LG +0.51 points on test vs production, 0 wrong answers; see [RESULTS.md](RESULTS.md#matcher-ablation) |

---

## What we know already

The headline facts behind this ablation (details in RESULTS.md):

1. **The matcher returns about 0 matches on the true tile.** RANSAC never gets 8 matches to work with, and keypoints are not zero: the query has 220–700 and the crop about 1,900.
2. **The drone frames are 320 × 256 uint16 thermal**, matched against panchromatic optical Cartosat-3. It's a cross-modal problem.
3. **We never match at 256 × 256.** `TILE_PX = 256` is only the coarse map-tile size. At the baseline margin, the crop is 960 px long side and the query is upsampled 1.3–1.5× to 403–478 px. LightGlue is normally used at about 1024 px long side on both images.
4. **Crop margin:**
   - A smaller crop at the *same* resolution raises tune points from 2.93 to 4.67 and true-tile accepts from 32% to 58%.
   - A *finer* resolution on the same crop collapses to 0.77.
   - No setting ever produced a wrong answer (>8σ = 0), so the losses are all "no answer".

---

## Connecting (Colab + Google Drive)

**Runtime.** Use an **L4 GPU (24 GB)**, with high RAM if offered.
- It is about ¼ the credit rate of an H100 and plenty for SP/LG/SuperGlue, and fits dense matchers.
- A T4 also works, just slower.
- Don't use an H100/A100 for this.

**Every time the runtime is (re)started**, in the Colab notebook:

1. *Runtime → Change runtime type → L4 GPU*.
2. Run the tunnel cell (the team's Tailscale cell).
   - A new runtime may register as `colab-gpu-1`, `-2`, … while the old name is still held: check `tailscale status`, then `export COLAB_HOST=root@colab-gpu-N` for `upload.sh`.
   - ssh shells don't inherit Colab's `LD_LIBRARY_PATH`. `bootstrap.sh` and `colab/env.sh` add `/usr/lib64-nvidia`; without it `nvidia-smi` and torch see no GPU.
3. Mount Drive:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
   Drive can **only** be mounted from the notebook (it needs the browser OAuth prompt), not from an ssh shell. Once mounted, ssh sessions on the same VM see `/content/drive`.
4. Rebuild everything from Drive (repo, data, deps, results link, tests), over ssh or in a cell:
   ```bash
   bash /content/drive/MyDrive/socialdivine/code/bootstrap.sh
   source /content/SocialDivine/coarse-retrieval-explore/fine-retrieval-ablation/colab/env.sh
   ```
   It is idempotent and safe to rerun: about 5–10 min on a fresh VM, seconds otherwise.

**Where the inputs come from.** Nothing large is uploaded from the laptop: a laptop → Colab upload runs at about 1 MB/s.

| input | source | how it gets to Colab |
|---|---|---|
| 4 Cartosat-3 deliveries (`2684532111/121/171.zip`, `268453231.zip`, 17 GB) | team's shared Drive folder **pokhran** → `sat_imagery/` ([link](https://drive.google.com/drive/folders/1hA46PGaCF92CUKpQK6JThio6D8W07R9h)) | `colab/fetch_gdrive.py` copies them Google → Google into `MyDrive/socialdivine/maps/`, then checks each `BAND.tif` CRC32 and size against the laptop's |
| drone set `d1.zip` (500 thermal frames + metadata) | same folder | same script → `MyDrive/socialdivine/data/d1.zip` |
| map pyramid (`processed_data/pyramid`, 1.8 GB) | rebuilt on Colab from the tifs with our `cre/vendor/build.py` | `colab/rebuild_derived.py`; every file must match the laptop's sha256 (`colab/manifest.json`) |
| SP / SP-LG / MINIMA-LG weights (96 MB) | their public GitHub releases | `fine_match_candidates/setup_weights.sh --minima`; sha256-checked the same way |
| coarse-retrieval output, standard 180/320 lists, `map_index.json` (~110 MB) | **laptop only** | `colab/upload.sh derived` |
| code | laptop (repo is private) | `colab/upload.sh code`: git bundle + overlay of uncommitted files (~10 MB) |

The other 3 zips in `sat_imagery/` (`2684532131`, `2684532221`, `268703331`) aren't in our map index and aren't used.

**First-time set-up** (after the runtime is up and Drive is mounted):

```bash
# laptop
cd coarse-retrieval-explore/fine-retrieval-ablation
export COLAB_HOST=root@colab-gpu-1        # whatever `tailscale status` shows for the new runtime
colab/upload.sh all                       # code + derived (~2-3 min)
# Colab (ssh or a cell)
bash /content/drive/MyDrive/socialdivine/code/bootstrap.sh   # first run ~20-30 min, later runs fast
```

After any code change on the laptop, run `colab/upload.sh code`, then `bootstrap.sh` again on the VM. To bring outputs back, run `colab/pull.sh` on the laptop: it copies `frozen/` (commit these) and `results/` (git-ignored) from Drive and never deletes anything locally.

### Drive layout (`MyDrive/socialdivine/`)

| path | contents |
|---|---|
| `code/SocialDivine.bundle` | `git bundle` of branch `coarse-retreival-explore` (the repo is private, so no token on Colab) |
| `code/overlay.tar`, `code/HEAD` | uncommitted laptop work on top of that commit (notebooks excluded) |
| `code/bootstrap.sh` | copy of `colab/bootstrap.sh`, runnable before the repo exists |
| `maps/<delivery>.zip` | the 4 Cartosat-3 deliveries, copied from the shared folder. zip → scene: `2684532111` → scene055, `2684532121` → scene056, `268453231` → scene058 (2023), `2684532171` → scene054 (matched by CRC on the laptop; see `colab/manifest.json`) |
| `data/d1.zip` | drone set, copied from the shared folder (`images/*.png` + `images/metadata.csv`; unpacked to `refdata/drone/d1/{frames,metadata.csv}`) |
| `data/coarse.tar` | laptop-only: `processed_data/map_index.json`, coarse candidates `fusion_sweep/results/{tune,test}`, standard lists `fine_sweep/results/{tune,test}/{contexts.json,lists}`, laptop margin caches `fine_sweep/results/margin` (for parity) |
| `results/ablation/` | every ablation cache, CSV, log and easy-pair result; linked as `results/` here (written to Drive directly) |
| `frozen/` | tune-frozen choices `ablate_<arm>_<margin>.json`; linked as `frozen/` here. Copy them back to the laptop repo (tracked) |
| `weights/` | extra matcher code + weights (SuperGlue, later DISK/ALIKED/SIFT-LG, dense matcher); linked as `weights/` here |
| `derived/pyramid/`, `derived/models/splg/` | the rebuilt map pyramid and the downloaded SP / LG / MINIMA-LG weights. A new runtime restores them from here, re-checks the sha256 against `colab/manifest.json`, and rebuilds only what is missing or different |
| `derived/drone/d1/` | unpacked drone frames + metadata |
| `derived/VERIFIED` | time of the last successful sha256 check |

**Everything generated on Colab is on Drive.** The only exception is the extracted GeoTIFFs (44 GB, VM disk only): restoring them from the 17 GB zips in `maps/` reads less from Drive than copying the tifs would. A rebuilt pyramid was checked byte-identical to the laptop's (scene058, 137 s on the laptop).

**Cost tip:** fetching, extracting and rebuilding needs no GPU. Run the first bootstrap on a CPU runtime if you like; Drive keeps `maps/` and `data/`, so a later GPU runtime only redoes the local extraction.

### Resuming after the runtime dies

**What survives.** Everything is written to Drive as it's produced, under `MyDrive/socialdivine/`:
- per-frame caches `results/ablation/` (each frame is atomic: a temp file, then a rename);
- frozen choices `frozen/`;
- test CSVs, logs `logs/`, the derived pyramid and weights `derived/`, the inputs `maps/` and `data/`.

Only the VM's local copies (repo, extracted tifs) are lost, and setup rebuilds them in about 10 min.

**What restarts it: one cell.** Colab Pro+ background execution keeps a runtime going with the tab closed, up to the plan's session limit, but no plan restarts a runtime that has ended. After a disconnect, on a new GPU runtime, run:

```python
from google.colab import drive; drive.mount('/content/drive')
# (run the team's Tailscale cell too if you want ssh access; resuming does not need it)
!nohup bash /content/drive/MyDrive/socialdivine/code/resume.sh > /content/drive/MyDrive/socialdivine/logs/resume.log 2>&1 &
```

`resume.sh` runs setup, then phase 1, then phase 2. Each step skips what's already on Drive: cached frames, finished easy-pair sets, frozen choices, written test files. It refuses to start if a phase is already running on the VM, so running the cell twice is harmless.

**Where it stands:** `!bash /content/drive/MyDrive/socialdivine/code/status.sh` shows:
- what's running;
- cached frames per split / arm / margin / setting (out of 180 tune, 320 test);
- frozen and test counts;
- the last lines of each phase log.

---

## The plan

### Protocol (applies to every experiment)
- **Split:** CAEVL protocol, **180 tune / 320 test**, disjoint. These are the standard lists built by `fine_sweep/run.py`.
- **Candidates:** coarse lists `H_heldout` and `I_heldout`, top 32 (also scored @16). The union is matched once per frame.
- **Scoring:**
  - σ = hypot(8, 3·max(alt,100)/f);
  - points +10 (≤1σ) / +6 (≤2σ) / +3 (≤4σ) / 0 (no answer, or 4–8σ) / −20 (>8σ);
  - rule `first_accepted`.
  - The objective is mean points over H@32 and I@32.
- **Three configs per experiment, all frozen on tune before test:**
  - **baseline** (margin study) / **`arm_default`** (ablation arms): the production setting, or for an arm its first setting at the production threshold. Each arm is also compared with the shared production references, see *Arm index*;
  - **best:** the highest mean tune points;
  - **safe:** the most conservative setting within `SAFE_TOL` (0.15 points) of best on tune. For margins, conservative means the larger crop; for matchers it means the stricter threshold.
  - These go in `frozen/<experiment>.json` (sha256 recorded). Test is run **once**, scoring all three. The frozen "best" is the headline; nothing is chosen on test.
- **Acceptance:**
  - inliers ≥ 30;
  - scale 0.7–1.4;
  - |rot| ≤ 30°;
  - nadir inside the crop;
  - ≤ 5.5 km from the prior.
  - Arms whose matcher produces many more outliers (MNN, dense) get `min_inliers` recalibrated on tune as part of their best/safe choice.

### Two levels of measurement per arm

**(a) Stage funnel on the true-tile candidate.**
- This shows *where* the match is lost.
- It uses the ground-truth mapping from the north-up query to the crop: translation from the truth position and g_m, scale 1, rotation about 0.
- That mapping is first checked against the estimated homography on accepted frames, and ε is set from those residuals (≥ 3 px).

| stage | measure | low value means |
|---|---|---|
| detector | `n_kp0`, `n_kp1`; **repeatability**: share of query keypoints with a crop keypoint within ε under the GT map | SP can't find the same points (modality / resolution) |
| descriptor | **GT-NN precision**: for repeatable keypoints, how often the descriptor nearest neighbour is the GT partner | SP descriptors don't transfer thermal ↔ optical |
| matcher | GT-consistent matches before RANSAC (precision, recall) | LG / SuperGlue / weights / config |
| RANSAC | MAGSAC inliers vs the oracle count of GT-consistent matches; whether the estimated H is GT-consistent | RANSAC model / threshold |
| accept | which gate rejects (inliers / scale / rot / inside / prior) | acceptance thresholds |

**(b) Full protocol** (all candidates, points, ≤1σ, ≤4σ, >8σ, answered, false accepts), as above.

### Arm index

Each arm changes **one** component of production and keeps everything else identical: frames, candidates, renderer, margin, scorer, acceptance gates. `python ablate.py arms` prints the same index with the run settings `s0, s1, …`.

**How to compare (avoiding confounds).** Per arm and margin, three choices are frozen on tune, and test scores them once next to two shared references:

| row | what it is |
|---|---|
| `arm_default` | the arm's first setting at the production threshold (30 inliers). **Not production**: for T5 / T6 it is already a change |
| `safe` / `best` | within 0.15 tune points of the best / the best over (setting × `min_inliers`) on tune |
| `production` | A0 (unchanged pipeline) at 30 inliers: the true baseline |
| `production_tuned` | A0 with its own tune-frozen `min_inliers`: the fair reference for `best` |

- **The swap's effect = `best − production_tuned`.** Both rows had the same offline threshold tuning, so the threshold gain isn't credited to the swap.
- **For a fixed-threshold view, use `arm_default − production`.**

#### A0: Production reference

- **Changes:** Nothing. MINIMA-LightGlue weights, SuperPoint 2048 keypoints, adaptive LG, MAGSAC 3 px, >= 30 inliers.
- **Unchanged:** Everything.
- **Question:** Do Colab runs reproduce the laptop, and what does production score at each margin?
- **How to read it:** Every other arm is compared with A0 at the same margin. Its tune-frozen threshold is 'production_tuned'.
- **Run settings** (inner matcher `minimalg2048`): `s0` (as production)

#### T1: LightGlue replaced by mutual nearest neighbour

- **Changes:** Matcher only: SuperPoint descriptors matched by mutual nearest neighbour on cosine similarity, with no learned matcher; settings: plain, or + Lowe ratio test 0.95 / 0.9 / 0.8.
- **Unchanged:** Same SuperPoint weights and keypoints, crop, query, RANSAC, acceptance.
- **Question:** Is LightGlue throwing away correspondences that the raw descriptors would find?
- **How to read it:** MNN finds GT-consistent matches where A0 finds none -> LightGlue is the bottleneck. Conclusive only if the funnel also shows repeatability above chance and descriptor-NN precision > 0; if MNN also finds none, the problem is upstream in SuperPoint (detector or descriptor), not LightGlue.
- **Run settings** (inner matcher `sp_mnn`): `s0` {"kw": {"ratio": null}}; `s1` {"kw": {"ratio": 0.95}}; `s2` {"kw": {"ratio": 0.9}}; `s3` {"kw": {"ratio": 0.8}}

#### T2: LightGlue replaced by SuperGlue

- **Changes:** Matcher only: SuperGlue (outdoor weights, magicleap; non-commercial licence, diagnostic only); settings: match threshold 0.2 (default) / 0.05.
- **Unchanged:** Same SuperPoint, crop, query, RANSAC, acceptance.
- **Question:** Is it LightGlue specifically (architecture, training), or any learned SuperPoint matcher?
- **How to read it:** SuperGlue works where LightGlue fails -> LightGlue design or weights; both fail -> the features, not the matcher.
- **Run settings** (inner matcher `sp_superglue`): `s0` {"kw": {"match_threshold": 0.2}}; `s1` {"kw": {"match_threshold": 0.05}}

#### T2b_official: Official SuperPoint-LightGlue weights

- **Changes:** LightGlue weights: MINIMA (multimodal fine-tune) -> cvg's original SuperPoint-LightGlue.
- **Unchanged:** Architecture, SuperPoint, everything else.
- **Question:** Is the MINIMA fine-tune helping or hurting on thermal <-> optical?
- **How to read it:** Higher than A0 -> the MINIMA weights hurt; lower -> MINIMA helps but not enough.
- **Run settings** (inner matcher `splg2048`): `s0` (as production)

#### T2b_noadapt: LightGlue without early stopping or pruning

- **Changes:** depth_confidence and width_confidence -1: all 9 layers on all keypoints.
- **Unchanged:** Weights and everything else.
- **Question:** Does adaptive inference stop or prune too early on hard pairs?
- **How to read it:** Gain over A0 -> adaptivity loses matches; equal -> not the cause.
- **Run settings** (inner matcher `minimalg2048`): `s0` {"ov": {"adaptive": false}}

#### T2b_filter: LightGlue match filter loosened

- **Changes:** filter_threshold 0.1 -> 0.01 (keeps low-confidence matches).
- **Unchanged:** Weights and everything else.
- **Question:** Does LightGlue find the right correspondences but score them under 0.1?
- **How to read it:** More GT-consistent matches and points -> the filter was too strict; more matches but no more GT-consistent ones -> only noise was cut.
- **Run settings** (inner matcher `minimalg2048`): `s0` {"ov": {"filter_threshold": 0.01}}

#### T2b_fp32: Full precision

- **Changes:** fp16 autocast off for SuperPoint and LightGlue.
- **Unchanged:** Weights and everything else.
- **Question:** Is half precision costing matches?
- **How to read it:** Expected equal to A0; a difference means a numerical problem.
- **Run settings** (inner matcher `minimalg2048`): `s0` {"x": {"fp32": true}}

#### T5_px: Looser RANSAC threshold

- **Changes:** MAGSAC reprojection threshold 3 px -> 6 / 10 px.
- **Unchanged:** Matches are identical to A0; only the geometric fit changes.
- **Question:** Are correct matches present but rejected by a tight threshold?
- **How to read it:** Compare with the funnel's oracle count (GT-consistent matches before RANSAC): if that is ~0, no RANSAC setting can help and RANSAC is ruled out.
- **Run settings** (inner matcher `minimalg2048`): `s0` {"ov": {"ransac_px": 6.0}}; `s1` {"ov": {"ransac_px": 10.0}}

#### T5_method: Different robust estimator

- **Changes:** MAGSAC homography -> plain RANSAC homography / 4-DoF partial affine (rotation, uniform scale, shift; 2 correct matches determine it).
- **Unchanged:** Matches identical to A0.
- **Question:** Does the 8-DoF homography need more correct matches than exist?
- **How to read it:** 4-DoF gains -> too few correct matches for a homography; also needs false accepts checked (>8 sigma).
- **Run settings** (inner matcher `minimalg2048`): `s0` {"x": {"ransac_method": "ransac"}}; `s1` {"x": {"ransac_method": "affine4"}}

#### T6_up: Matching resolution

- **Changes:** Query upsampling 1.5 -> 1.0 / 0.75 (match at or coarser than the 320 px camera) / 3.0 with a 2048 px cap (close to LightGlue's usual ~1024 px query).
- **Unchanged:** Crop margin, weights, RANSAC, acceptance. The crop's pixel size follows the matching GSD.
- **Question:** Is the upsampled, blurred 320 px thermal query the problem (tune showed finer matching hurts)?
- **How to read it:** 1.0 / 0.75 beat A0 -> stop upsampling; 3.0 beats A0 -> more pixels help after all.
- **Run settings** (inner matcher `minimalg2048`): `s0` {"ov": {"match_upsample": 1.0}}; `s1` {"ov": {"match_upsample": 0.75}}; `s2` {"ov": {"match_upsample": 3.0, "long_side": 2048}}

#### T9_pre: Query preprocessing

- **Changes:** Query polarity inverted (thermal contrast can be opposite to optical) / CLAHE local contrast on query and crop.
- **Unchanged:** Everything else.
- **Question:** Is a simple intensity mismatch between thermal and optical blocking matches?
- **How to read it:** Inversion gains on some frames -> polarity flips (e.g. time of day); CLAHE gains -> contrast.
- **Run settings** (inner matcher `minimalg2048`): `s0` {"x": {"query_pre": "invert"}}; `s1` {"x": {"query_pre": "clahe"}}

#### T3: Easy pairs with exact ground truth (`easy_pairs.py`)

- **Changes:** the image pair, not the pipeline. There are three kinds:
  - (i) **selfwarp**: a satellite crop vs a random homography warp of itself (rotation ±15°, scale 0.8–1.25, gain/gamma/noise). A degraded variant shrinks the query to 320 px and upsamples it back, like the real thermal query.
  - (ii) **drone**: two overlapping thermal tune frames, with GT from metadata.
  - (iii) **satsat**: the 2023 scene vs a 2024 scene at the same place.
- **Unchanged:** the matchers, masks, RANSAC and coordinate handling of production.
- **Question:** do the matchers work on same-modality pairs?
- **How to read it:**
  - If selfwarp fails, it's a code or input bug.
  - If selfwarp passes but degraded fails, it's resolution.
  - If drone fails, SuperPoint can't handle thermal.
  - If satsat fails, it's temporal change.
  - If all pass, the remaining failure is the **thermal ↔ optical modality gap**.

#### T4: Oracle crop (stored in every arm's funnel)

- **Changes:** the crop is centred exactly on the true footprint (at the arm's margin), instead of on the retrieved candidate.
- **Unchanged:** everything else.
- **Question:** with perfect coarse retrieval, can the matcher do it?
- **How to read it:**
  - The oracle funnel ≈ the truth-candidate funnel → the candidate offset is not the problem.
  - The oracle is much better → the crop placement or margin is the problem.

#### T7_disk / T7_aliked / T7_sift: Detector swaps (each with its own LightGlue weights)

- **Changes:** SuperPoint → DISK / ALIKED / SIFT (OpenCV), 2048 keypoints, each matched by cvg's LightGlue weights for that detector (`lightglue` pip package; weights cached on Drive under `weights/torch`).
- **Unchanged:** crop, query, image sizes (no resize), masking, RANSAC, acceptance.
- **Question:** is SuperPoint specifically the weak link on thermal ↔ optical, or any sparse detector?
- **How to read it:**
  - One detector beats A0 → swap the detector.
  - All are near 0 → sparse keypoints are the limit (see T8).
  - SIFT doing relatively well → the learned features overfit to optical imagery.
- **Funnel:** matcher and RANSAC stages only (no SuperPoint keypoints to compare).

#### T8_xoftr: Detector-free matcher (XoFTR)

- **Changes:** SuperPoint + LightGlue → XoFTR: semi-dense, trained for visible ↔ thermal. It uses the 640 checkpoint we already ship (sha256-checked), with `arm_default` at XoFTR's production threshold of 40 inliers.
- **Unchanged:** crop, query, renderer, RANSAC, acceptance gates.
- **Question:** is keypoint repeatability on low-resolution thermal the root cause?
- **How to read it:** XoFTR works where the sparse arms fail → move the fine stage to a detector-free matcher. The funnel shows the matcher and RANSAC stages only.
- **Not built yet:** a fully dense matcher (RoMa / ELoFTR). It's the next candidate if XoFTR is promising.

**Run order:**
1. A0 parity.
2. T3(i) sanity (minutes; catches pipeline bugs before trusting any failure).
3. T1, T2, T2b.
4. Review the funnel.
5. T4–T9.
6. The margin grid again for the 1–2 best arms, since margin interacts with crop keypoint density.

### Running everything (Colab)

Two resumable scripts run the whole study. After a runtime death, rerun the same script: finished frames, frozen choices and written test files are skipped.

| script | what | time on an L4 |
|---|---|---|
| `colab/run_phase1.sh` | parity (5 frames); T3 easy pairs, 50 each; A0 on 180 tune frames at both margins; T1, T2, T2b_* on tune; tune report | ~2 h |
| `colab/run_phase2.sh` | T5, T6, T7, T8, T9 on tune (3 parallel lanes); selection of every arm on tune; margin regrid for the top-2 arms; **test once** per (arm, margin), A0 first; reports → `results/test_summary.csv` | ~8–12 h |

```bash
cd /content/SocialDivine/coarse-retrieval-explore/fine-retrieval-ablation
nohup bash colab/run_phase1.sh > /content/drive/MyDrive/socialdivine/logs/phase1.log 2>&1 &
# phase 2 after phase 1 (wait on the PID; setsid so it survives the ssh session)
P=$(pgrep -f "^bash colab/run_phase1.sh")
setsid nohup bash -c "while kill -0 $P 2>/dev/null; do sleep 60; done; exec bash colab/run_phase2.sh" \
  > /content/drive/MyDrive/socialdivine/logs/phase2.log 2>&1 < /dev/null &
```

Logs: `MyDrive/socialdivine/logs/phase{1,2}.log` (overview) and `results/logs/*.log` (per command).

### Commands

Run on Colab after `source colab/env.sh` (laptop: prefix GPU commands with `gpu-run`). `python ablate.py arms` lists every arm and setting.

```bash
python ablate.py parity --frames 5                          # A0 vs laptop caches
python easy_pairs.py --pairs selfwarp --n 50                # T3(i) sanity (also --pairs drone / satsat)
python ablate.py run    --split tune --arms T1,T2,T2b --margins m0.50,frozen
python ablate.py select --arm A0                            # production's own tuned threshold (needed by every test)
python ablate.py select --arm T1                            # -> frozen/ablate_T1_m0.50.json  (arm_default / safe / best)
python ablate.py test   --arm T1                            # 320 test frames, once
python ablate.py funnel --split tune --arms A0,T1,T2        # stage funnel table
python ablate.py report                                     # -> results/*.csv + tables for RESULTS.md
```

### Time (L4, estimated)
- Sparse arms: about 1.0–1.5 s per frame-arm, so 500 frames take ≈ 10–15 min per arm per margin. SuperGlue is about 2× that; dense matchers 3–5×.
- T1–T2b at two margins ≈ 2 h. T4–T9 ≈ 4–6 h. Margin regrid for two arms ≈ 4 h.

---

## Where results land and how to check them

| what | path |
|---|---|
| per-frame caches | `results/<split>/<arm>/<margin>/<frame_id>.npz` (on Drive: `MyDrive/socialdivine/results/ablation/`) |
| frozen choices | `frozen/*.json` (on Drive at `MyDrive/socialdivine/frozen/` while running; tracked in git once copied back) |
| tables | `results/*.csv`, summarised in [RESULTS.md](RESULTS.md) |
| margin study | `../fine_sweep/results/margin/` (laptop), `../fine_sweep/frozen/margin_minimalg2048.json` |

To check a run's progress: `tail results/logs/*.log`. To check completeness: `python ablate.py report` (it refuses to summarise incomplete splits).

---

## Rules

- **No git writes** (commit, push, branch…) by agents. Prepare the changes and give the commands to a human.
- **Laptop first:** edit code on the laptop, then `colab/upload.sh code`, then `bootstrap.sh`. Never edit code on the Colab VM.
- **No competition imagery in git.** Raw results stay in `results/` (git-ignored). Strip notebook outputs before committing.
- **The test split is only ever scored through frozen tune choices,** once per experiment.
- Keep this folder self-contained. It imports `../fine_sweep` and `../fine_match_candidates` (same tool, same repo folder) via `PYTHONPATH`; nothing outside `coarse-retrieval-explore/`.
