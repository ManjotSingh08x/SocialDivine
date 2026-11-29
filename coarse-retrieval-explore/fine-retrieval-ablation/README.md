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

> For agents and teammates picking this up: read *Status*, then *Connecting*, then *The plan*. Every step has a command, and every result has a file. Nothing here needs the H100 or kratos.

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
