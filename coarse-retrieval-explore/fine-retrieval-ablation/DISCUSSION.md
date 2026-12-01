# DISCUSSION.md: decision log of the fine-retrieval work

A clean record of the discussion behind this folder:
- what was asked;
- what was decided and why;
- what went wrong along the way;
- the answers we reached.

It complements the other files:
- [README.md](README.md): how to run or resume;
- [RESULTS.md](RESULTS.md): raw tables;
- [FIXES.md](FIXES.md): the full explanation and the plan for fixing the fine stage.

Dates are UTC.

---

## 1. Timeline at a glance

| when | what |
|---|---|
| before 2026-11-28 | Keypoint outlier analysis (`fusion_sweep/outliers.ipynb`); live re-run tool `fine_sweep/live.py` |
| 2026-11-28 | Laptop crop-margin study: 11 crops × 180 tune frames, MINIMA-LG. Baseline / safe / best selected and frozen; 320 test frames run once |
| 2026-11-28 | Ablation planned, folder `fine-retrieval-ablation/` created, harness written and unit-tested on the laptop |
| 2026-11-28 | Colab (L4) set up from Google Drive. Inputs copied Drive→Drive, derived data rebuilt on Colab |
| 2026-11-28 22:06 → 11-29 07:03 | Full ablation on Colab as a parallel job pool (5 workers × 2 threads), 0 failed frames |
| 2026-11-29 | Results pulled to the laptop. RESULTS.md, FIXES.md and this log written |

---

## 2. What was asked (requests, in order)

1. **Margin study with three configs.** "Run different tuning settings where you select 3 configs (one baseline, one safe and one best one with highest results)."
2. **The ablation.**
   - Set up Colab (`ssh root@colab-gpu`) on our branch, with data on Google Drive so a dead runtime can be restored.
   - Isolate whether the failure is in **SuperPoint, LightGlue, the margin, or RANSAC**, swapping one component at a time on the 180 tune / 320 test protocol:
     - **T1:** SuperPoint + plain mutual nearest neighbour;
     - **T2:** SuperPoint + SuperGlue;
     - **T3:** SuperPoint + LightGlue on easy pairs;
     - any other isolating tests.
   - Check whether we really match at 256 × 256, and what resolution SuperPoint + LightGlue normally uses.
   - Repeat the margin sweep.
3. **Folder and docs.** Everything goes in `coarse-retrieval-explore/fine-retrieval-ablation/`: scripts, results (git-ignored) and a tracked RESULTS.md. A README with full instructions for any agent or person (Claude, Gemini, a teammate) to connect to Drive and continue. Clean and readable.
4. **Naming.** Confirm the "baseline" label confounds nothing, and give every arm (T1, T2, …) a full description in an index.
5. **Data from Drive, not the laptop.** Copy the inputs from the team's shared Drive folder instead of uploading from the laptop, and say exactly which data is needed.
6. **Generated files go on Drive too:** derived pyramid, weights, caches, results.
7. **No smoke tests on the laptop.** The laptop is in use (gaming).
8. **Run everything overnight**, phase 2 included: "we have a lot of compute".
9. **Resumable.** Colab Pro+ (Google AI Ultra): store intermediate results on Drive and pick up where we left off.
10. **Parallelise as much as possible.**
11. **Progress updates** as time taken and time remaining, in hours and minutes.
12. **Check that results are on Drive, save them in the repo's results folder, and give the answers.**
13. **Follow-up questions:**
    - what `m0.20_g0.50` means;
    - SuperPoint vs LightGlue as the cause;
    - fine-tuning SuperPoint on satellite imagery with contrastive or self-supervised methods;
    - MINIMA's SuperPoint vs LightGlue;
    - the resolution logic;
    - how much LightGlue fails, in points;
    - baseline vs current choice, on the best retrieval and on an oracle;
    - where to improve next;
    - the literature on cross-modal matchers trained without drone images.
14. **Write FIXES.md** (theory, literature, results, baseline and proposed setups as choice menus, next experiments), and **store all of this discussion** in a clean format (this file).

---

## 3. Decisions and why

### 3.1 Protocol

- **Tune/test discipline.** Every knob is chosen on the 180 tune frames and frozen in a JSON file with a sha256 hash. The 320 test frames are run once. The code refuses to run test without a frozen file.
- **Three variants per configuration:**
  - **baseline** (later renamed **arm_default**): the arm at its production threshold;
  - **best:** the highest tune score;
  - **safe:** the most conservative choice within 0.15 points of best (`SAFE_TOL = 0.15`). For the margin, "conservative" means the largest margin; for thresholds, the highest threshold.
- **Avoiding a confound.** Each arm's "baseline" row was *that arm* at threshold 30, not production. To avoid misreading it:
  - it was renamed `arm_default`;
  - two shared references were added: `production` (MINIMA-LG at threshold 30) and `production_tuned` (MINIMA-LG at its own tuned threshold);
  - the effect of a swap is `best − production_tuned`, so an arm gets credit only for the swapped component, not for re-tuning a threshold.

### 3.2 Margins

- **Laptop margin study result (MINIMA-LG).** Tune: baseline 2.93 → best `m0.05_g0.50` 4.67 / safe `m0.10_g0.50` 4.60. Test: 2.59 → 4.57 / 4.63. 0 wrong answers everywhere.
- **Recommendation:** **safe** (`m0.10_g0.50`), since it's a near-tie with a lower risk of the nadir falling outside the crop.
- **The ablation ran at two margins:** the production crop `m0.50` and the frozen margin `m0.05_g0.50`.

### 3.3 Hardware and storage

- **GPU: L4 (24 GB).** About a quarter to a fifth of an H100's compute-unit rate and about half an A100's. These matchers need 2–6 GB, and the user didn't want to burn H100 credits.
- **Data path: Drive → Drive.** Uploading from the laptop ran at about 1.2 MB/s (the VM is in the US, 460 ms RTT), so the 44 GB of maps would have taken hours. Copying from the team's shared Drive folder runs at about 270 MB/s.
- **Derived data is rebuilt, not uploaded.** The tile pyramid is rebuilt on Colab and verified **byte-identical** to the laptop's by sha256 (`colab/manifest.json`). Weights are downloaded and then saved back to Drive.
- **Everything generated lives on Drive** (`MyDrive/socialdivine/`): per-frame caches written atomically, frozen choices, test CSVs, logs, the derived pyramid and weights. Losing a runtime costs only about 10 minutes of setup.
- **Resuming takes one cell** in any new Colab runtime:
  ```python
  from google.colab import drive; drive.mount('/content/drive')
  !nohup bash /content/drive/MyDrive/socialdivine/code/resume.sh > /content/drive/MyDrive/socialdivine/logs/resume.log 2>&1 &
  ```
  Every step skips finished work.

### 3.4 Parallelism

- **One uncapped process wastes the machine.** It spins all 12 vCPUs in thread contention: 1,150% CPU, 3.3 s/frame, and the GPU idles at 8–30%.
- **Capped jobs instead.** `colab/run_parallel.sh` runs independent jobs, one per (arm, margin, setting), as a pool of **5 workers × 2 CPU threads**, heaviest first. The GPU stayed at 93–100% and throughput was about 58–62 frame-runs per minute.

### 3.5 Arms that were added beyond T1–T3

| arm | why |
|---|---|
| T2b | Separates the "MINIMA weights" explanation from the "LightGlue config" one: official weights, adaptive off, filter threshold, fp32 |
| T4 | Oracle crop centred on the truth: the ceiling of the matcher |
| T5 | RANSAC threshold and model: proves or rules out the geometry step |
| T6 | Query upsampling / matching resolution: tests the finding that sharper is worse |
| T7 | DISK, ALIKED and SIFT with LightGlue: SuperPoint-specific or all sparse detectors? |
| T8 | XoFTR, detector-free and built for visible ↔ thermal |
| T9 | Query preprocessing: polarity inversion, CLAHE |

The full descriptions are in the README arm index.

---

## 4. Problems along the way, and fixes

| problem | fix |
|---|---|
| `pkill -f` with a pattern contained in its own command line killed my own shell | Kill explicit PIDs, excluding the current shell and its parent |
| A nested heredoc ran Colab bootstrap lines on the laptop with empty variables (all failed harmlessly; nothing was created) | Write files with the editor tool; move inline Python into separate scripts |
| A phase-2 "wait for phase 1" loop matched itself in `pgrep` and died with the ssh session | `setsid nohup` with a PID-based wait; later replaced by the job pool |
| ssh shells on Colab saw no GPU | `LD_LIBRARY_PATH=/usr/lib64-nvidia` in bootstrap and `env.sh` |
| New runtimes registered as `colab-gpu-1`, `-2`; one "GPU" host was still the old CPU VM | Check uptime and `tailscale status`; `COLAB_HOST` override in the scripts |
| Uploading from the laptop was far too slow (about 1.2 MB/s) | Drive→Drive copy, plus rebuilding the derived data on Colab |
| A single process spinning on all cores kept the GPU under 30% | Parallel pool with capped threads |
| The renderer check hit a broadcast error | Elementwise haversine distance |
| The satellite↔satellite easy pairs found no pairs | Sample inside the bounding-box overlap of the two scenes |
| The notebook overlay carried 27 MB of imagery outputs | `.ipynb` excluded from the code overlay |
| On 2026-11-29 the `colab-gpu` hostname didn't resolve, then Tailscale SSH asked for a browser check | Connect by Tailscale IP; the user approved the check link |

---

## 5. Answers we reached

All points are on the scale +10 / +6 / +3 / 0 / −20 (error ≤ 1σ / 2σ / 4σ / 8σ / beyond 8σ), with 0 for no answer. They are the mean over 320 test frames at k = 32 with the first_accepted rule. Details and tables are in [FIXES.md](FIXES.md).

**Do we match at 256 × 256?**
- No. `TILE_PX = 256` is only the coarse tile size.
- The fine stage matches a 960 px satellite crop against the 320 × 256 thermal frame upsampled 1.3–1.5× (403–478 px).
- LightGlue is normally used at about 1,024 px, which is the *worst* setting here.

**Is it the code?**
- No. Every matcher passes the easy pairs:
  - self-warp lands within 0.1 px (about 350 inliers);
  - drone ↔ drone gives about 60 inliers;
  - satellite 2023 ↔ 2024 gives about 750 inliers.

**Is it SuperPoint or LightGlue?**
- **The root is SuperPoint's descriptor across modalities.** Its nearest-neighbour precision is **7%** for thermal ↔ optical, against 71% thermal ↔ thermal and 97% for the same image.
- **LightGlue helps on a small crop** (MNN −0.26, SuperGlue a tie at +0.13). **It collapses on the big production crop**: about 5 matches on the true tile, while SuperGlue keeps 39.
- **Replacing SuperPoint with DISK** is the only significant win: **+0.51** [+0.12, +0.89], with 0 wrong answers.

**Is it RANSAC?**
- No. Threshold and model changes are within ±0.1.

**MINIMA's SuperPoint vs LightGlue:**
- MINIMA froze SuperPoint and fine-tuned only LightGlue. Our SuperPoint outputs are identical under MINIMA and the official weights.
- So its cross-modal training never reached the descriptor, where the information is lost.

**The resolution logic in one line:**
- Match at the scale where the heat image is natively sharp. Upsampling adds blur, not detail, and a sharper satellite crop shows detail the heat image lacks.
- A tighter crop means fewer look-alike distractors for the matcher.
- `m0.20_g0.50` = a border of 0.2 tile-widths around the drone footprint (production uses 0.5), drawn at the same metres per pixel as the 0.5 crop.

**Baseline vs current choice vs best arm (test):**

| setup | real retrieval | oracle (true tile given) |
|---|---|---|
| Baseline: MINIMA-LG, m0.50, threshold 30 | **2.62** (20% at +10, 68% no answer) | 2.43 |
| Current choice: MINIMA-LG, `m0.05_g0.50`, threshold 30 | **4.66** | 4.68 |
| DISK-LG, `m0.05_g0.50`, threshold 30 | **5.45** (41% at +10, 32% no answer, 0 wrong) | 5.37 |

- **Coarse retrieval isn't the limit:** oracle ≈ real.
- **Remaining loss for DISK-LG:**
  - about 3.2 points from no-answer frames, concentrated at **≥ 1,200 m altitude** (31% of test frames, 2.45 points, 34% answered);
  - about 1.3 points from imprecise answers (+6 / +3).

**Can we fine-tune SuperPoint on satellite imagery alone?**
- **Not with satellite-only self-supervision.** That teaches viewpoint invariance, which already works (97%), not modality invariance.
- **It works if one side of each training pair looks thermal.** Generate thermal-looking images from *our own Cartosat scenes*, with either a translator trained on public satellite–thermal pairs (STGL/TGM, Boson-nighttime) or heavy intensity augmentation (MIFNet-style). The ground truth comes free from the warp, so no drone images are needed.
- **Train the descriptor first** (contrastive loss), **then retrain LightGlue**, because LightGlue weights are tied to one descriptor.
- **Use DISK as the base.** It already wins untrained.
- **Gate every training run on the funnel's descriptor-NN precision** before running the full protocol.

**Correction adopted in the plan.** Retraining SuperPoint on MINIMA's data alone isn't the full fix:
- the order must be descriptor first, then LightGlue;
- MINIMA's synthetic infrared comes from ground-level photos (MegaDepth), not aerial imagery, so our own satellite scenes are the better source;
- MegaDepth-Syn *is* downloadable (Hugging Face, Apache-2.0), so it can serve as extra data.

**Literature reviewed:**
- MINIMA;
- MatchAnything (Apache-2.0 ELoFTR weights; trained with visible ↔ thermal synthesis; not yet tested by us);
- AnyMatch;
- STGL / STHN / UASTHN and the Boson-nighttime dataset;
- MIFNet; XPoint; SAMF (abstract only).

FIXES.md section 2 explains each one plainly.

---

## 6. Agreed next steps

1. Freeze and test the **DISK-LG production candidate**: crop `m0.20_g0.50` or `m0.10_g0.50`, query ×1.0, LightGlue adaptive off, threshold 30. Check its **Jetson latency** (87 ms vs 51 ms per candidate on the L4).
2. Add **MatchAnything-ELoFTR** (plus MINIMA-RoMa / MINIMA-LoFTR) as arms.
3. **Diagnose the ≥ 1,200 m frames**, worth about +1.1 points if that band reaches 6 points.
4. Build a **refinement pass** (re-match on a tight crop around the accepted estimate), worth up to about +0.7.
5. **Training track:** DISK descriptor fine-tune on synthetic thermal from our Cartosat scenes, then LightGlue retraining, gated by descriptor-NN precision on tune.
6. Confirm the **competition rules** on external data and pre-trained weights, and the **licences** of DISK and ALIKED.

---

## 7. Standing rules (apply to anyone continuing)

- **No git writes by the assistant.** It prepares changes and gives the exact commands to run.
- **Laptop-first code.** Edit on the laptop and sync to Colab/remotes; never edit on the remote.
- **Self-contained folders.** No imports across tool folders, beyond the documented `sys.path` use of `fine_sweep/`.
- **Results handling.** Raw results are git-ignored. Useful results go in the tracked RESULTS.md. No competition imagery in git, and notebook outputs are stripped.
- **No laptop smoke tests** while the laptop is in use. Heavy work runs on Colab.
- **The 500 drone frames are for tune and test only, never for training.**
- **The Jetson stays in 15 W mode**, with no `jetson_clocks`.
