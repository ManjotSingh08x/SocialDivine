# Fine-Retrieval Cascade Integration (`fine_ret_cascade_integration`)

Self-contained integration, ablation, and held-out evaluation suite combining:
- **Official Kornia DISK (`epipolar` weights)** + trained **`lg_disk_epipolar_v1`** LightGlue weights (zero adapter overhead on Jetson),
- **Verified inference and precision upgrades** (`10%` satellite crop padding, half-precision `fp16`, full 9-layer LightGlue ablation, and single-candidate `5%` tight-crop nadir precision refinement), and
- **Jetson-viable fallback cascades** strictly bounded to **at most `4` fallback candidates (`fallback_k ≤ 4`)** whenever Stage 1 evaluates `16` coarse candidates normally, using `coarse-retrieval-explore/fine_retrieval_exp/cascade.py`.

All experimental results, metric tables, and plots are recorded separately in [`RESULTS.md`](RESULTS.md). Raw per-run JSON logs and generated PNG figures live inside `results/` (gitignored).

---

## 1. Directory Layout

```text
fine_ret_cascade_integration/
├── README.md                  # Architecture, ablation design, configurations, and usage guide (this file)
├── RESULTS.md                 # Separate living results report with table explanations and plot links
├── .gitignore                 # Ignores results/, __pycache__/, *.pyc
├── common.py                  # Shared self-contained bridge wrapping fine_retrieval_exp/cascade.py, caching, refinement, Jetson latency model, and plotting
├── parallel_sync.py           # Multi-worker parallel caching, frame sharding, portable checkpoint status, and Google Drive push/pull
├── frozen/                    # Immutable frozen manifest(s) with canonical SHA-256 checksums for held-out test-320
├── results/                   # [GITIGNORED] tune/ & test320/ JSON outputs, logs, and plots/*.png
├── ablations/
│   └── run_ablations.py       # Single-variable ablations A1–A7 (strictly on the 180-frame tuning split)
└── tests/
    ├── run_configs.py         # End-to-end configuration runner (T0–T5 on tune, freeze-manifest, single-shot test320-frozen)
    └── test_integration.py    # Pure-Python pytest verification suite
```

---

## 2. Pipeline Architecture & Logical Flow

### 2.1 Shared Query Preparation, Cropping & Geometric Verification
1. **Thermal Query Preparation:** Each raw single-channel thermal drone frame is lens-undistorted using camera intrinsics and distortion parameters, contrast-stretched between the 2nd and 98th percentiles into `[0, 1]`, and projected onto a flat ground plane at the drone's above-ground altitude (`AGL`) using onboard IMU orientation (`yaw`, `pitch`, `roll`) so **north points straight up** at the drone's native ground sampling distance (metres per pixel). The drone's nadir ground pixel inside this north-up image is tracked mathematically.
2. **Candidate Satellite Cropping:** Upstream coarse visual retrieval produces an ordered list of candidate ground coordinates on the Cartosat-3 satellite map. Each drone frame is evaluated across two held-out coarse-retrieval candidate lists (`360` evaluation runs on the `180`-frame tuning split; `640` evaluation runs on the `320`-frame held-out test split). Each candidate satellite patch covers the drone's ground footprint plus a padding border (`10%` of one `256`-pixel retrieval tile per side for our fine stage, vs `50%` in the production baseline), capped so the crop's long side never exceeds `960` pixels.
3. **Feature Extraction & Attention Matching:** Keypoints (`2,048` max) and descriptors are extracted once for the query and once per candidate satellite crop, then matched by LightGlue across up to **9 self- and cross-attention transformer layers** (testing adaptive early layer exit ON vs OFF in `A2`).
4. **Geometric Verification & Five Acceptance Checks:** Matches within `3` pixels of an invalid border mask are dropped, and an **8-degree-of-freedom projective homography** is fitted via OpenCV `USAC_MAGSAC` (`3.0`-pixel tolerance, up to `10,000` iterations, `0.9999` confidence). The tracked nadir pixel is projected into the satellite crop to estimate latitude and longitude. A candidate is accepted only if all five checks pass:
   1. Verified MAGSAC inlier count meets or exceeds the model's inlier threshold.
   2. Estimated homography scale factor lies inside `[0.7, 1.4]`.
   3. Residual rotation relative to north-up lies within `±30°`.
   4. Projected drone nadir falls inside the satellite crop bounds.
   5. Estimated ground position lies within `5,500 m` of the coarse search center.

### 2.2 Staged Fail-Fast Cascade Flow (`stage1_k = 16`, `fallback_k ≤ 4`)

```mermaid
flowchart TD
    Q["Raw Thermal Frame + IMU (yaw, pitch, roll, alt)"] --> P["Lens Undistort + 2-98% Stretch + North-Up Ground Projection"]
    P --> C["Coarse Retrieval Top-16 Candidates (Rank-Ordered)"]
    C --> S1["T1 / Stage 1: DISK epipolar + lg_disk_epipolar_v1 (1.0x query, 10% padding, 2048 kp, fp16, first accepted in top 16)"]
    S1 -- "Accepted (~82-85%)" --> REF["T2 / Precision Refinement: Single 5% Tight Satellite Crop at First-Pass Nadir (T1 1.0x matcher & 5 gates)"]
    REF --> OUT["Final Position Estimate"]
    S1 -- "All 16 Rejected (~15-18%)" --> BR{"Fallback Configuration"}
    BR -- "T3 / T4 path" --> S2["Stage 2 (Zero Extra RAM, k2 <= 4): Same DISK epipolar + lg_disk_epipolar_v1 (1.5x upsampled query, all 9 layers, fp16, top 4 only)"]
    S2 -- "Accepted" --> OUT2["Stage-2 Answer"]
    S2 -- "All 4 Rejected (T4)" --> S3["Stage 3 (Cross-Paradigm, k3 = 4): Detector-Free XoFTR fp16 on Top-4 Only (max geometrically valid inliers + valid-competitor ratio gate)"]
    BR -- "T5 path (skips 1.5x)" --> S3
    S3 -- "Accepted" --> OUT3["Stage-3 XoFTR Answer"]
    S3 -- "Rejected" --> REJ["Abstain cleanly (0 pts instead of risking -20 pts)"]
```

- **Stage 1 (`first_accepted`, top `16`):** Checks candidates in coarse-retrieval rank order and stops on the first accepted candidate; fallback stages are never invoked for accepted frames (`0 ms` fallback cost).
- **Zero-Cost Stage-1 Pure-Logic Post-Check (`T2b`, `0 ms` GPU, `0 MB` RAM):** Runs only when all `16` Stage-1 candidates miss the primary threshold, inspecting the already-computed `16` results in memory before invoking any fallback matcher:
  1. _`B_INSIDE` rescue (`fail == 8` and `inliers >= 100`):_ Rescues tilted high-altitude frames that pass scale, rotation, prior, and high-inlier checks where the projected nadir falls slightly outside the satellite tile boundary.
  2. _Ratio-gated lower threshold (`t2 = 40`, `r2 = 2.0`):_ Accepts the highest geometrically valid candidate (`(fail & ~1) == 0`) with `inliers >= 40` only when it beats the second-best valid candidate by at least `2.0×`.
- **Inlier-Ranked Top-4 Fallback Ordering (`inlier_top4` vs `coarse_top4`):** When all Stage-1 checks fail, fallback stages (`1.5×`, `XoFTR`, and `ALIKED`) compare selecting top-`4` candidates by coarse retrieval rank (`coarse_top4`) against sorting the `16` already-evaluated candidates by **descending Stage-1 inlier count, tie-broken by coarse retrieval rank** (`inlier_top4`), strictly preserving `fallback_k ≤ 4`.
- **Stage 2 (`first_accepted`, top `k2 ≤ 4`, zero extra GPU RAM):** Runs only when all `16` Stage-1 candidates and post-checks fail, reusing the exact same `DISK epipolar + lg_disk_epipolar_v1` weights already in memory at `1.5×` finer query resolution. `A5` isolates `1.5×` at `T1`'s own adaptive depth setting alongside full 9 layers (plus `1.0×` full 9 layers when `T1` uses adaptive early exit) so upsampling and depth are never confounded, and applies the same no-GT-in-top-`k2` distractor stress test and 5-fold frame-level CV required of `A6`/`A7`.
- **Stage 3 (`XoFTR`, top `4`, valid-competitor ratio gate + optional half-tile spatial deduplication):** Runs only when earlier stages reject all candidates. Evaluates detector-free `XoFTR` (`autocast_fp16`) on strictly the selected top `4` candidates, selects the highest-inlier geometrically valid candidate `j` (passing all four non-inlier geometric checks, finite coordinates, and `inliers >= thr`), and accepts it only if `inliers[j] / max(1.0, max_other_geometrically_valid_inliers) >= min_ratio`. `A6` also ablates a **half-tile spatially deduplicated** ratio variant (`min_sep_m = 128 × max(alt, 100) / cam_fx`, half of one `256`-pixel retrieval tile at frame ground scale) that excludes overlapping valid candidates agreeing on the same ground location (`dist ≤ min_sep_m`) from `runner_up` so doubly-confirmed overlapping tiles are not falsely rejected.
- **Finite-sample uncertainty reporting (`95%` Clopper–Pearson upper bound):** Every no-GT-in-top-`k` distractor stress test (`A5`, `A6`, `A7`, and `test-320`) reports the exact one-sided `95%` Clopper–Pearson upper confidence bound alongside the raw `wrong / N` count (e.g., `0 / 38` corresponds to a `95%` upper bound of `≤ 7.6%`), rather than treating `0 / N` on a small sample as proof of a `0%` true error rate.
- **Second-pass tight-crop precision refinement (`T2`):** For accepted Stage-1 answers, renders a single `5%`-padded satellite crop centered directly on the first-pass predicted drone nadir at `1.0×` resolution, re-runs the `T1` matcher and all 5 geometric checks, and replaces the first-pass estimate only if the refit passes.

---

## 3. Consistent Naming Scheme: Ablations (`A1`–`A7`) & Configurations (`T0`–`T5`)

### 3.1 Single-Variable Ablation Studies (`ablations/run_ablations.py`, Tuning Split Only)
All ablations sweep all `13` standard inlier thresholds (`15, 20, 25, 30, 40, 60, 80, 100, 120, 150, 180, 220, 260`) strictly on the `180`-frame tuning split (`360` runs):

| Ablation ID | Variable Isolated | Sweep / Evaluation Design | Promotion Criterion |
|---|---|---|---|
| **`A1`** | `lg_disk_epipolar_v1` checkpoint (`67%` vs `100%` vs `best.pt`) & primary inlier cutoff | Verifies `67%` (`200k` pairs) vs `100%` (`300k` pairs) across all `13` inlier cutoffs at deployment `k = 16` (plus `fp32` `k = 32` parity check against the `6.553` milestone reference). | Highest competition score at `wrong ≤ 0.5%` (preferring `0.00%` wrong on a flat `thr ± 20` plateau). |
| **`A2`** | LightGlue early exit (all 9 layers) & `fp16` precision | Runs adaptive early exit ON vs OFF in `fp16` on **both** `67%` and `100%` checkpoints, plus `fp32` vs `fp16` parity check on `67%`. | Adopt `fp16` if within `0.025` pts of `fp32`; adopt full 9 layers if it improves or preserves safe score & verified true-point inlier coverage without adding wrong answers. |
| **`A3`** | Keypoint localization on `A1`/`A2` winner | Integer DISK heatmap maxima (`subpixel=False`) vs `3 × 3` parabolic sub-pixel refinement (`subpixel=True`). | Adopt `subpixel=True` only if it improves safe score or `≤ 1σ` precision with `0` extra wrong answers. |
| **`A4`** | Tight-crop nadir precision refinement (`5%` padding) | Offline sweep of `refine_thr ∈ {30, 60, 80, 100}` and `subpixel ∈ {False, True}` on Stage-1 winners (plus Stage-2/3 refit check). | Promote to `T2` if `Δ > 0` with `0` new severe wrong answers across at least two adjacent `refine_thr` values. |
| **`A4b`** | Zero-cost Stage-1 pure-logic post-check (`0 ms`, `0 MB`) | Sweeps `B_INSIDE` rescue (`fail == 8`, `inliers ∈ {80, 100, 120}`) and ratio-gated lower threshold (`t ∈ {35, 40, 50} × r ∈ {1.8, 2.0, 2.5}`) over existing `k = 16` Stage-1 results with 5-fold frame-level CV. | Promote to `T2b` if `Δ > 0`, `0` new severe wrong answers, neighbor-stable, and 5-fold CV `OOF > base` with `0` new OOF wrong answers. |
| **`A5`** | Zero-RAM same-model `1.5×` fallback (`k2 ≤ 4`, decoupled from depth) | Isolates pure `1.5×` at `T1`'s own adaptive setting (`up15_sameadapt`), depth-only (`1.0×` 9-layer), and combined `1.5×` + 9-layer (`up15_s3`), comparing `coarse_top4` vs `inlier_top4` strictly over `k2 ∈ {2, 4}` × `t2 ∈ {60, 80, 100, 120}` with the **exact same no-GT-in-top-`k2` distractor stress test (plus `95%` Clopper–Pearson upper bound) and 5-fold CV** as `A6`/`A7` (plus diagnostic `k2 ∈ {8, 16}`). | Promote to `T3` only if (1) `0` severe wrong acceptances on no-GT-in-top-`k2` distractors (reported with `95%` upper bound), (2) `Δ > 0` with `0` new severe wrong answers across `≥ 2` adjacent `t2` values, (3) 5-fold CV `OOF > base` with `0` new OOF wrong answers, and (4) Orin NX worst-case latency `< 10.0 s`. |
| **`A6`** | Top-4 ratio-gated `XoFTR` fallback (ordering × half-tile spatial dedup, `T5` & `T4`) | Compares **`coarse_top4`** vs **`inlier_top4`** × **standard ratio vs half-tile spatially-deduplicated ratio** (`min_sep_m = half retrieval tile`, excluding overlapping agreeing tiles from `runner_up`) across `fallback_thr ∈ {25, 30, 35}` × `min_ratio ∈ {1.3, 1.4, 1.5}` on both `T2b + XoFTR` (`T5`) and `T3 + XoFTR` (`T4`), with no-GT-in-top-4 distractor stress test (`95%` Clopper–Pearson upper bound) and 5-fold CV. | Promote only if (1) `0` severe wrong acceptances on no-GT-in-top-4 distractors (reported with `95%` upper bound), (2) gain holds across neighboring `(thr, ratio)` pairs, and (3) 5-fold CV `OOF > base` with `0` new OOF wrong answers. |
| **`A7`** | Official `ALIKED` top-4 fallback (`k = 4`, `10%` padding, `fp16`) | Compares **`coarse_top4`** vs **`inlier_top4`** on official `ALIKED + ALIKED-LightGlue` (`thr ∈ {30, 40, 60, 80}`, both `first_accepted` and valid-competitor ratio gating `min_ratio ∈ {1.3, 1.4, 1.5}`), with the same distractor stress test (`95%` Clopper–Pearson upper bound) and 5-fold CV. | Reported diagnostically in `RESULTS.md`; admitted as optional `T6` only if it passes all zero-wrong distractor and 5-fold CV gates cleanly. |

**Table explanation:**
- *Ablation ID*: Single-variable ablation code (`A1`–`A7`).
- *Variable Isolated*: The single component varied while holding all other pipeline settings fixed.
- *Sweep / Evaluation Design*: Exact parameter grid and strict `fallback_k ≤ 4` budget evaluated on the `180`-frame tuning split.
- *Promotion Criterion*: Pre-committed deterministic rule preventing overfitting before touching `test-320`.

### 3.2 End-to-End Pipeline Configuration Tests (`tests/run_configs.py`)

| Test ID | Alias | Pipeline Composition | Purpose in Comparison |
|---|---|---|---|
| **`T0a` / `T0b` / `T0c`** | Baselines | `T0a`: Production `SuperPoint + LightGlue` (`50%` padding, `1.5×`, `t = 30`); `T0b`: Same-margin `SuperPoint + LightGlue` (`10%` padding, `t = 30`); `T0c`: Official `DISK (depth) + Official LightGlue` (`10%` padding, `1.0×`, `t = 20`). | Reference baselines on identical frames and coarse candidate lists. |
| **`T1`** | Config A | Standalone `DISK epipolar + lg_disk_epipolar_v1` (`k = 16`, `10%` padding, `1.0×`, `2,048` kp, `fp16`, winning `A1`–`A3` choices). | Lightest single-model Jetson configuration; isolates primary-matcher gains. |
| **`T2`** | Config B | `T1` + single-candidate `5%` tight-crop nadir precision refinement (`A4`). | Measures precision (`≤ 1σ`) gain at `+1` candidate latency and zero extra RAM. |
| **`T2b`** | Config B+ | `T2` + zero-cost Stage-1 pure-logic post-check (`B_INSIDE` rescue + ratio-gated lower threshold over existing `k = 16` results, `A4b`, `0 ms`, `0 MB`). | Measures free recall rescues before invoking any fallback matcher. |
| **`T3`** | Config C | `T2b` + zero-RAM same-model `1.5×` full-9-layer fallback strictly on top `k2 ≤ 4` candidates (`A5`, `coarse_top4` vs `inlier_top4`). | Measures pure zero-extra-RAM recall recovery under the `fallback_k ≤ 4` cap. |
| **`T4`** | Config D | `T3` + top-4 ratio-gated detector-free `XoFTR` fallback (`A6`, `coarse_top4` vs `inlier_top4`, enabled only if both `T3` and `A6` pass promotion). | Full 3-stage stack testing additive benefit of `1.5×` top-4 ahead of `XoFTR` top-4. |
| **`T5`** | Config E | `T2b` + top-4 ratio-gated detector-free `XoFTR` fallback directly (**skipping Stage 2 `1.5×` completely**, `coarse_top4` vs `inlier_top4`). | Isolates the standalone accuracy and latency effect of `XoFTR` top-4 fallback on its own (`T5 vs T2b`, `T5 vs T3`, `T4 vs T5`). |

**Table explanation:**
- *Test ID / Alias*: Standardized configuration identifier (`T0a`–`T5`) and Config A–E mapping.
- *Pipeline Composition*: Exact active stages and candidate budgets.
- *Purpose in Comparison*: What hypothesis each configuration isolates in the tuning and single-shot held-out test evaluations.

---

## 4. Calibrated Jetson Orin NX 15 W Latency & Memory Budget (`fallback_k ≤ 4`)

Anchored to Orin NX 15 W measurements in `coarse-retrieval-explore/fine_match_candidates/RESULTS_splg_breakdown.md` and `fmc_settings.py`:
- Fixed per-frame overhead (`p0_cls` coarse retrieval + `north_up` query prep + query feature extraction): `t_fixed = 0.0065 + 0.070 = 0.0765 s`.
- Per-candidate constants: `t_s1 = 0.350 s` (adaptive ON) or `0.370 s` (adaptive OFF, 9 layers), `t_ref = t_s1`, `t_s2 = 0.400 s` (`1.5×` full 9 layers), `t_s3 = 0.709 s` (`XoFTR fp16` fresh crop) or `0.561 s` (reusing Stage-1 crops), `t_aliked = 0.350 s`.
- **Worst-case missed-frame latency (vs `24.0 s` Orin NX deadline, at `t_s1 = 0.370 s`):**
  - `T1`: **`5.99 s`** (`~49 MB` weights / `~600 MB` peak RAM)
  - `T2` (worst-case rank-16 hit + refit): **`6.36 s`** (`0 MB` extra RAM)
  - `T3` (`16` Stage-1 + `4` Stage-2 `1.5×`): **`7.59 s`** (`0 MB` extra RAM)
  - `T5` (`16` Stage-1 + `4` Stage-3 `XoFTR`, skipping `1.5×`): **`8.83 s`** fresh / **`8.24 s`** reused crops (`+43 MB` weights / `~1.15 GB` peak RAM)
  - `T4` (`16` Stage-1 + `4` Stage-2 `1.5×` + `4` Stage-3 `XoFTR`): **`10.43 s`** fresh / **`9.84 s`** reused crops (`~1.15 GB` peak RAM)

---

## 5. How to Run (Anti-Overfitting Workflow)

```bash
# Required environment variables (adjust REPO to your checkout path)
export REPO=~/social/SocialDivine
export PY=$REPO/.venv/bin/python
export CRE_ROOT=$REPO/coarse-retrieval-explore
export CRE_SAT=$REPO/refdata/satellite/cartosat3_pan
export CRE_DRONE=$REPO/refdata/drone/d1
export CRE_PROCESSED=$CRE_ROOT/processed_data
export SD_XOFTR_REPO=$REPO/submission/code/XoFTR
export SD_XOFTR_CKPT=$REPO/refdata/jetson_models/xoftr/weights_xoftr_640.ckpt
export PYTHONPATH=$REPO:$REPO/fine_ret_cascade_integration:$CRE_ROOT:$CRE_ROOT/fine_retrieval_exp:$CRE_ROOT/fine_sweep:$CRE_ROOT/fine-retrieval-ablation

# 1. Run unit tests
cd "$REPO"
"$PY" -m pytest coarse-retrieval-explore/fine_retrieval_exp/tests/test_cascade.py \
                fine_ret_cascade_integration/tests/test_integration.py -v

# 2. Run strictly tuning-only ablations (A1–A7), then T0–T5 tuning evaluation + 5 plots + RESULTS.md
cd "$REPO/fine_ret_cascade_integration"
"$PY" -u ablations/run_ablations.py
"$PY" -u tests/run_configs.py tune

# 3. Inspect RESULTS.md and results/tune/plots/*.png, then freeze manifest (with canonical SHA-256)
"$PY" -u tests/run_configs.py freeze-manifest

# 4. Single-shot held-out test-320 evaluation (refuses to run without --allow-test and valid manifest SHA-256)
"$PY" -u tests/run_configs.py test320-frozen \
  --manifest frozen/merged_test320_manifest.json --allow-test
```
