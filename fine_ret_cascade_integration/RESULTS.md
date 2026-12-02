# Fine Retrieval Cascade Integration — Experimental Results

This report tracks all tuning ablations (`A1`–`A7`), tuning configuration evaluations (`T0`–`T5`),
and single-shot frozen held-out `test-320` evaluations. All competition scores are reported on the
official **`[-20.0, +10.0]`** scale (`+10` within `1σ`, `+6` within `2σ`, `+3` within `4σ`,
`0` unanswered or `4–8σ`, `-20` severe wrong answer beyond `8σ`).

Every table is followed by a plain-English **Table explanation**.

---

## 1. Tuning Split (`180` Frames = `360` Evaluation Runs)

### 1.1 Ablations `A1`–`A3`: `67% > 100%` Verification, Full 9-Layer LightGlue, `fp16` Parity & Sub-Pixel Keypoints

- **`fp32` Parity Check (`k = 32`, threshold `80` on `ckpt_p67.pt`):** `6.564` vs reference `6.553` (absolute difference `0.0110 ≤ 0.025` — **PASS**).
- **Half-Precision (`fp16`) Parity (`k = 16`, `ckpt_p67.pt`):** `fp16 − fp32 = -0.050` pts (triggered honest `fp32` check on the `A2` winner).
- **Winner `fp32` vs `fp16` Check (`MP_epip_p100_s3_fp32`):** `fp32 (6.656) − fp16 = +0.012` pts (`adopt_fp32=False` — `fp16` confirmed lossless on the winning checkpoint).
- **`67%` vs `100%` Training Progress Verification (`k = 16`):**
  - Adaptive Early-Exit ON: `p67 − p100 = -0.092` pts safe (`-0.092` pts at zero wrong).
  - Full 9 Layers (Adaptive OFF): `p67 − p100 = -0.075` pts safe (`-0.075` pts at zero wrong).
- **Locked Primary Matcher (`T1`):** checkpoint `p100`, `adaptive=False`, `fp16=True`, `subpixel=False`, inlier cutoff `= 80`.

| Variant (Stage 1, Top `16` Candidates) | Safe Inlier Cutoff | Avg Score (`[-20, +10]`) | Zero-Wrong Score | Answered (%) | Within `1σ` (%) | Severe Wrong `>8σ` (%) | True-Point Inlier Coverage (`≥1` inlier `≤12` px) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p67` (`fp32`, adaptive ON) | `40` | **6.561** | `6.561` (`t=40`) | 83.61% | 45.28% | 0.00% (0) | 150/175 (85.7%) |
| `p67` (`fp16`, adaptive ON) | `40` | **6.511** | `6.511` (`t=40`) | 83.06% | 45.28% | 0.00% (0) | 150/175 (85.7%) |
| `p100` (`fp16`, adaptive ON) | `60` | **6.603** | `6.603` (`t=60`) | 84.17% | 46.11% | 0.00% (0) | 150/175 (85.7%) |
| `best.pt` (`fp16`, adaptive ON) | `60` | **6.603** | `6.603` (`t=60`) | 84.17% | 46.11% | 0.00% (0) | 150/175 (85.7%) |
| `p67` (`fp16`, full 9 layers) | `60` | **6.569** | `6.569` (`t=60`) | 83.33% | 46.11% | 0.00% (0) | 151/175 (86.3%) |
| `p100` (`fp16`, full 9 layers) | `80` | **6.644** | `6.644` (`t=80`) | 84.17% | 46.94% | 0.00% (0) | 151/175 (86.3%) |
| `best.pt` (`fp16`, full 9 layers) | `80` | **6.644** | `6.644` (`t=80`) | 84.17% | 46.94% | 0.00% (0) | 151/175 (86.3%) |
| `A1/A2` Winner + Sub-pixel (`A3`) | `60` | **6.628** | `6.628` (`t=60`) | 84.72% | 46.11% | 0.00% (0) | 151/175 (86.3%) |

**Table explanation:**
- _Variant_: Epipolar-trained checkpoint (`p67`, `p100`, or `best.pt`), numerical precision (`fp32` vs `fp16`), LightGlue depth setting (adaptive early-exit ON vs full 9 layers), and sub-pixel peak localization (`A3`).
- _Safe Inlier Cutoff_: Minimum verified homography inliers maximizing tuning score while keeping severe wrong answers `≤ 0.5%`.
- _Avg Score (`[-20, +10]`)_: Mean competition points across all `360` tuning runs.
- _Zero-Wrong Score_: Best competition score achievable with strictly `0` severe wrong answers (`> 8σ`).
- _Answered (%)_ / _Within `1σ` (%)_ / _Severe Wrong `>8σ` (%)_: Share of tuning runs accepted, accurate within `1σ`, or penalized `-20` beyond `8σ`.
- _True-Point Inlier Coverage_: Percentage of paired tuning frames (`175` frames where ground truth exists in the coarse union) achieving at least `1` geometrically verified homography inlier within `12` pixels of ground truth.

### 1.2 Ablations `A4`, `A4b`, `A5`–`A7`: Nadir Refinement, Zero-Cost Stage-1 Post-Check, `1.5×` Fallback (`k2 ≤ 4`), `XoFTR` Top-4 & Official `ALIKED` Top-4

- **`A4` (`5%` Tight-Crop Nadir Refinement):** Promoted = `True` (selected `subpixel=False`, `refine_thr=60`, refine stages = `['stage1', 'stage2_up15', 'stage3_xoftr']`).
- **`A4b` (Zero-Cost Stage-1 Pure-Logic Post-Check over Existing `k = 16` Results, `0 ms`, `0 MB`):** Promoted = `True` (`B_INSIDE` rescue = `True` at `≥80` inliers; ratio-gated lower threshold = `False` at `t=40, r=2.0`; 5-fold CV OOF delta = `+0.000`, new wrong = `0`).

| `A4b` Pure-Logic Post-Check Variant (`0 ms` GPU) | Avg Score | Delta vs `T2` | Rescues (`B_INSIDE` / Low-Ratio) | Answered (%) | Severe Wrong `>8σ` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `B_INSIDE` rescue only (`fail == 8`, `≥80` inliers) | 6.714 | +0.061 | 3 / 0 | 85.00% | 0 (0.00%) |
| `B_INSIDE` rescue only (`fail == 8`, `≥100` inliers) | 6.686 | +0.033 | 2 / 0 | 84.72% | 0 (0.00%) |
| `B_INSIDE` rescue only (`fail == 8`, `≥120` inliers) | 6.686 | +0.033 | 2 / 0 | 84.72% | 0 (0.00%) |
| Low-threshold ratio gate only (`t40_r2.0`) | 6.653 | +0.000 | 0 / 0 | 84.17% | 0 (0.00%) |
| Joint `B_INSIDE` + low-threshold ratio (`t40_r2.0`) | **6.714** | +0.061 | 3 / 0 | 85.00% | 0 (0.00%) |
| Low-threshold ratio gate only (`t40_r2.5`) | 6.653 | +0.000 | 0 / 0 | 84.17% | 0 (0.00%) |
| Joint `B_INSIDE` + low-threshold ratio (`t40_r2.5`) | **6.714** | +0.061 | 3 / 0 | 85.00% | 0 (0.00%) |
| Low-threshold ratio gate only (`t50_r2.0`) | 6.653 | +0.000 | 0 / 0 | 84.17% | 0 (0.00%) |
| Joint `B_INSIDE` + low-threshold ratio (`t50_r2.0`) | **6.714** | +0.061 | 3 / 0 | 85.00% | 0 (0.00%) |

**Table explanation:**
- _`A4b` Pure-Logic Post-Check Variant_: Zero-latency checks applied only when all `16` Stage-1 candidates miss the primary cutoff (`B_INSIDE` rescues `fail == 8` high-inlier matches near tile edges; low-threshold ratio accepts unambiguous matches beating the 2nd-best valid candidate by `≥ r`).
- _Avg Score_ / _Delta vs `T2`_: Mean tuning score and point gain over `T2` at `0 ms` extra GPU time.
- _Rescues (`B_INSIDE` / Low-Ratio)_: Count of missed runs resolved by each post-check rule.
- _Answered (%)_ / _Severe Wrong `>8σ`_: Coverage and total `-20` severe errors across all `360` tuning runs.

- **`A5` (`1.5×` Fallback Decoupled from 9-Layer Depth, Strict Cap `k2 ≤ 4`, Distractor Test + 5-Fold CV):** Promoted = `True` (selected `variant=up15_s3`, `rank_mode=coarse_top4`, `k2=4`, `t2=80`).

| `A5` Variant, Scope & Ordering | `k2` | `t2` | Avg Score (Delta vs `T2b`) | Stage-2 Rescues | Severe Wrong | Distractor Test (`Wrong / Total`, `95% UB`) | 5-Fold CV OOF Delta | Worst-Case Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Deploy `up15_s3` (`coarse_top4`) | `4` | `60` | 6.886 (+0.172) | 7 | 0 (0.00%) | **0 / 89** (`≤ 3.3%`) | +0.144 (PASS) | `7.60 s` |
| Deploy `up15_s3` (`coarse_top4`) | `4` | `80` | 6.886 (+0.172) | 7 | 0 (0.00%) | **0 / 89** (`≤ 3.3%`) | +0.144 (PASS) | `7.60 s` |
| Deploy `up15_s3` (`coarse_top4`) | `4` | `100` | 6.858 (+0.144) | 6 | 0 (0.00%) | **0 / 89** (`≤ 3.3%`) | +0.144 (PASS) | `7.60 s` |
| Deploy `up15_s3` (`inlier_top4`) | `4` | `60` | 6.869 (+0.155) | 6 | 0 (0.00%) | **0 / 77** (`≤ 3.8%`) | +0.128 (PASS) | `7.60 s` |
| Deploy `up15_s3` (`inlier_top4`) | `4` | `80` | 6.869 (+0.155) | 6 | 0 (0.00%) | **0 / 77** (`≤ 3.8%`) | +0.128 (PASS) | `7.60 s` |
| Deploy `up15_s3` (`inlier_top4`) | `4` | `100` | 6.842 (+0.128) | 5 | 0 (0.00%) | **0 / 77** (`≤ 3.8%`) | +0.128 (PASS) | `7.60 s` |
| Diagnostic Only (`k2 > 4`, not eligible) | `8` | `80` | 6.919 (+0.205) | 9 | 0 (0.00%) | — | — | `9.20 s` |
| Diagnostic Only (`k2 > 4`, not eligible) | `16` | `80` | 6.919 (+0.205) | 9 | 0 (0.00%) | — | — | `12.40 s` |
| Diagnostic Only (`k2 > 4`, not eligible) | `16` | `100` | 6.892 (+0.178) | 8 | 0 (0.00%) | — | — | `12.40 s` |

**Table explanation:**
- _`A5` Variant, Scope & Ordering_: Isolates pure `1.5×` upsampling at `T1`'s adaptive setting (`up15_sameadapt`), depth-only (`up10_s3_depth_only`), and combined `1.5×` + 9 layers (`up15_s3`), comparing `coarse_top4` vs `inlier_top4` at `k2 ≤ 4` alongside diagnostic-only `k2 ∈ {8, 16}`.
- _`k2` / `t2`_: Maximum candidates evaluated by Stage 2 and minimum verified inliers required to accept.
- _Avg Score (Delta vs `T2b`)_ / _Stage-2 Rescues_ / _Severe Wrong_: Mean tuning score, net point change, Stage-2 rescues, and `-20` wrong count.
- _Distractor Test (`Wrong / Total`, `95% UB`)_: Severe wrong acceptances on no-GT-in-top-`k2` runs together with the exact one-sided `95%` Clopper–Pearson upper confidence bound (note: `0 / N` does not prove a `0%` true error rate; for small `N`, the `95%` upper bound quantifies the remaining uncertainty).
- _5-Fold CV OOF Delta_: Out-of-fold score gain under deterministic `frame_index % 5` cross-validation (exact same promotion rigor as `A6`/`A7`).
- _Worst-Case Latency_: Calibrated Orin NX 15 W worst-case latency (`< 10.0 s` promotion cap).

#### `A6` (Top-4 Bug-Fixed `XoFTR`: Ordering × Half-Tile Spatial Dedup) & `A7` (Top-4 Official `ALIKED`): Distractor Stress Test (`95% UB`) & 5-Fold CV

| Fallback Branch, Ordering & Spatial Dedup | Mode & Selected Setting | Tune Avg Score (Delta vs Base) | Distractor Stress Test (`Wrong / Any / Total`, `95% Wrong UB`) | 5-Fold CV Out-of-Fold Score (Delta / New Wrong) | Promoted? |
| --- | --- | ---: | ---: | ---: | :---: |
| `A6` — `T5` (`T2b + XoFTR`, skips `1.5×`, `coarse_top4_dedup0`) | `ratio_gated` `t25_r1.3` | 6.714 (+0.000) | **0** / 9 / 89 (`95% UB ≤ 3.3%`) | 6.714 (+0.000 / +0 wr) | NO |
| `A6` — `T5` (`T2b + XoFTR`, skips `1.5×`, `coarse_top4_dedup1`) | `ratio_gated` `t25_r1.3` | 6.714 (+0.000) | **0** / 10 / 89 (`95% UB ≤ 3.3%`) | 6.714 (+0.000 / +0 wr) | NO |
| `A6` — `T5` (`T2b + XoFTR`, skips `1.5×`, `inlier_top4_dedup0`) | `ratio_gated` `t25_r1.3` | 6.714 (+0.000) | **0** / 9 / 77 (`95% UB ≤ 3.8%`) | 6.714 (+0.000 / +0 wr) | NO |
| `A6` — `T5` (`T2b + XoFTR`, skips `1.5×`, `inlier_top4_dedup1`) | `ratio_gated` `t25_r1.3` | 6.714 (+0.000) | **0** / 10 / 77 (`95% UB ≤ 3.8%`) | 6.714 (+0.000 / +0 wr) | NO |
| `A6` — `T4` (`T3 + XoFTR`, full 3-stage, `coarse_top4_dedup0`) | `ratio_gated` `t25_r1.3` | 6.886 (+0.000) | **0** / 9 / 89 (`95% UB ≤ 3.3%`) | 6.886 (+0.000 / +0 wr) | NO |
| `A6` — `T4` (`T3 + XoFTR`, full 3-stage, `coarse_top4_dedup1`) | `ratio_gated` `t25_r1.3` | 6.886 (+0.000) | **0** / 10 / 89 (`95% UB ≤ 3.3%`) | 6.886 (+0.000 / +0 wr) | NO |
| `A6` — `T4` (`T3 + XoFTR`, full 3-stage, `inlier_top4_dedup0`) | `ratio_gated` `t25_r1.3` | 6.886 (+0.000) | **0** / 9 / 77 (`95% UB ≤ 3.8%`) | 6.886 (+0.000 / +0 wr) | NO |
| `A6` — `T4` (`T3 + XoFTR`, full 3-stage, `inlier_top4_dedup1`) | `ratio_gated` `t25_r1.3` | 6.886 (+0.000) | **0** / 10 / 77 (`95% UB ≤ 3.8%`) | 6.886 (+0.000 / +0 wr) | NO |
| `A7` — Official `ALIKED` atop `T2b` (`coarse_top4`, first accepted) | `first_accepted` `t30` | 6.714 (+0.000) | **0** / 20 / 89 (`95% UB ≤ 3.3%`) | 6.714 (+0.000 / +0 wr) | NO |
| `A7` — Official `ALIKED` atop `T2b` (`coarse_top4`, ratio gated) | `ratio_gated` `t30_r1.3` | 6.714 (+0.000) | **0** / 17 / 89 (`95% UB ≤ 3.3%`) | 6.714 (+0.000 / +0 wr) | NO |
| `A7` — Official `ALIKED` atop `T2b` (`inlier_top4`, first accepted) | `first_accepted` `t30` | 6.714 (+0.000) | **0** / 21 / 77 (`95% UB ≤ 3.8%`) | 6.714 (+0.000 / +0 wr) | NO |
| `A7` — Official `ALIKED` atop `T2b` (`inlier_top4`, ratio gated) | `ratio_gated` `t30_r1.3` | 6.714 (+0.000) | **0** / 18 / 77 (`95% UB ≤ 3.8%`) | 6.714 (+0.000 / +0 wr) | NO |

**Table explanation:**
- _Fallback Branch, Ordering & Spatial Dedup_: Upstream base, top-4 matcher (`XoFTR` or `ALIKED`), candidate ordering (`coarse_top4` vs `inlier_top4`), and whether overlapping valid candidates agreeing within half a retrieval tile (`dedup1`) are excluded from the ratio runner-up (`dedup0` = standard valid-competitor ratio).
- _Mode & Selected Setting_: Selection rule (`ratio_gated` vs `first_accepted`) and chosen `(inlier cutoff, min ratio)`.
- _Tune Avg Score (Delta vs Base)_: Full-tuning competition score and net point gain over the upstream base.
- _Distractor Stress Test (`Wrong / Any / Total`, `95% Wrong UB`)_: Count of severe wrong acceptances (`> 8σ`), total acceptances, total no-GT-in-top-4 runs, and the **exact one-sided `95%` Clopper–Pearson upper bound** on the true severe wrong rate (acknowledging finite-sample uncertainty rather than treating `0 / N` as proof of `0%` error).
- _5-Fold CV Out-of-Fold Score_: Deterministic `frame_index % 5` frame-level out-of-fold cross-validation score, net gain over upstream base, and net new wrong answers (hard gate: positive delta and `≤ 0` new wrong answers).
- _Promoted?_: Whether all three anti-overfitting promotion gates (zero distractor wrong, neighbor stability, and 5-fold CV) passed.

### 1.3 End-to-End Tuning Configuration Comparison (`T0`–`T5`)

| Config | Plain-English Pipeline | Avg Score (`[-20, +10]`) | Delta vs `T0a` | Delta vs `T0c` | Answered (%) | Within `1σ` (%) | Severe Wrong `>8σ` (%) | `<300 m` | `300–800 m` | `800–1,200 m` | `≥1,200 m` | Orin NX Mean / Worst Latency | Freeze Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`T0a`** | SuperPoint + MINIMA-LightGlue (50% pad) | **2.756** | +0.000 | -2.419 | 33.06% | 21.39% | 0.00% (0) | 4.60 | 3.21 | 2.58 | 0.62 | 3.99 s / 5.68 s | Baseline |
| **`T0b`** | SuperPoint + MINIMA-LightGlue (10% pad) | **3.719** | +0.963 | -1.456 | 45.00% | 27.78% | 0.00% (0) | 6.01 | 4.73 | 2.88 | 0.88 | 3.35 s / 5.68 s | Baseline |
| **`T0c`** | Official DISK + LightGlue (10% pad) | **5.175** | +2.419 | +0.000 | 66.39% | 35.83% | 0.00% (0) | 6.50 | 7.53 | 3.90 | 2.03 | 2.25 s / 5.68 s | Baseline |
| **`T1`** | Epipolar DISK + LG (Stage 1) | **6.644** | +3.888 | +1.469 | 84.17% | 46.94% | 0.00% (0) | 7.52 | 7.98 | 5.67 | 4.86 | 1.50 s / 6.00 s | **Promoted** |
| **`T2`** | T1 + 5% Tight-Crop Nadir Refinement | **6.653** | +3.897 | +1.478 | 84.17% | 46.94% | 0.00% (0) | 7.56 | 7.93 | 5.88 | 4.81 | 1.81 s / 6.00 s | **Promoted** |
| **`T2b`** | T2 + Zero-Cost Stage-1 Post-Check (B_INSIDE + Ratio) | **6.714** | +3.958 | +1.539 | 85.00% | 47.22% | 0.00% (0) | 7.66 | 7.93 | 5.88 | 4.92 | 1.81 s / 6.00 s | **Promoted** |
| **`T3`** | T2b + 1.5x 9-Layer Fallback (k<=4) [coarse_top4] | **6.897** | +4.141 | +1.722 | 86.94% | 48.89% | 0.00% (0) | 7.66 | 7.93 | 6.29 | 5.37 | 2.04 s / 7.60 s | **Promoted** |
| **`T5`** | T2b + Top-4 XoFTR Fallback (No 1.5x) [inlier_top4] | **6.714** | +3.958 | +1.539 | 85.00% | 47.22% | 0.00% (0) | 7.66 | 7.93 | 5.88 | 4.92 | 2.23 s / 8.83 s | Skipped (gate failed) |
| **`T4`** | T3 + Top-4 XoFTR Fallback (Full 3-Stage) [inlier_top4] | **6.897** | +4.141 | +1.722 | 86.94% | 48.89% | 0.00% (0) | 7.66 | 7.93 | 6.29 | 5.37 | 2.41 s / 10.43 s | Skipped (gate failed) |

**Table explanation:**
- _Config / Plain-English Pipeline_: Standardized test configuration code and exact sequence of matching, refinement, and fallback stages.
- _Avg Score (`[-20, +10]`)_: Mean competition score across all `360` tuning runs.
- _Delta vs `T0a` / Delta vs `T0c`_: Direct point gain over production `SuperPoint + MINIMA-LightGlue` (`T0a`) and official `DISK + LightGlue` (`T0c`).
- _Answered (%) / Within `1σ` (%) / Severe Wrong `>8σ` (%)_: Coverage, high-precision localization rate, and `-20` severe error rate.
- _`<300 m` .. `≥1,200 m`_: Mean competition score broken down across the four drone altitude bands.
- _Orin NX Mean / Worst Latency_: Calibrated Jetson Orin NX 15 W amortized mean and worst-case missed-frame latency against the `24.0 s` deadline.
- _Freeze Status_: Whether the configuration passed its pre-committed tuning promotion gate for inclusion in the frozen held-out `test-320` manifest.

### 1.4 Tuning Diagnostic Plots

- [Inlier Threshold Curves (`tune`)](results/tune/plots/plot_inlier_threshold_curves.png)
- [Altitude Band Scores (`tune`)](results/tune/plots/plot_altitude_band_scores.png)
- [Verified True-Point Inlier Coverage (`tune`)](results/tune/plots/plot_verified_inlier_coverage.png)
- [5-Segment Stage Waterfall & Jetson Latency Frontier (`tune`)](results/tune/plots/plot_stage_waterfall_and_latency.png)
- [XoFTR Valid-Competitor Ratio Separation (`tune`)](results/tune/plots/plot_xoftr_ratio_separation.png)

---

## 2. Single-Shot Frozen Held-Out `test-320` Evaluation (`320` Frames = `640` Runs)

- **Frozen Manifest:** `frozen/merged_test320_manifest.json` (`manifest_sha256 = 3c5d338bf547a97b...`)
- **Evaluated UTC:** `2026-12-02T03:09:40.534847+00:00`

### 2.1 Held-Out `test-320` Configuration Comparison

| Config | Plain-English Pipeline | Avg Score (`[-20, +10]`) | Delta vs `T0a` | Delta vs `T0c` | Answered (%) | Within `1σ` (%) | Severe Wrong `>8σ` (%) | Med Error (m) | `<300 m` | `300–800 m` | `800–1,200 m` | `≥1,200 m` | Orin NX Mean / Worst / RAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`T0a`** | SuperPoint + MINIMA-LG (50% pad) | **2.623** | +0.000 | -2.769 | 31.72% | 20.47% | 0.00% (0) | 8.5 | 3.61 | 4.08 | 2.10 | 0.42 | 4.04 s / 5.68 s / 600 MB |
| **`T0b`** | SuperPoint + MINIMA-LG (10% pad) | **3.408** | +0.785 | -1.984 | 41.41% | 26.72% | 0.00% (0) | 8.5 | 4.57 | 5.34 | 2.30 | 0.75 | 3.51 s / 5.68 s / 600 MB |
| **`T0c`** | Official DISK + LG (10% pad) | **5.392** | +2.769 | +0.000 | 67.81% | 39.53% | 0.00% (0) | 10.3 | 5.61 | 8.11 | 4.45 | 2.29 | 2.18 s / 5.68 s / 600 MB |
| **`T1`** | Epipolar DISK + LG (Stage 1) | **6.412** | +3.789 | +1.020 | 81.41% | 46.72% | 0.16% (1) | 11.8 | 6.67 | 8.29 | 6.03 | 4.09 | 1.62 s / 6.00 s / 600 MB |
| **`T2`** | T1 + 5% Tight-Crop Nadir Refinement | **6.428** | +3.805 | +1.036 | 81.41% | 47.34% | 0.16% (1) | 11.2 | 6.62 | 8.26 | 6.12 | 4.16 | 1.92 s / 6.00 s / 600 MB |
| **`T2b`** | T2 + Zero-Cost Stage-1 Post-Check (B_INSIDE + Ratio) | **6.483** | +3.860 | +1.091 | 83.75% | 47.81% | 0.47% (3) | 11.9 | 6.34 | 8.26 | 6.28 | 4.45 | 1.92 s / 6.00 s / 600 MB |
| **`T3`** | T2b + 1.5x 9-Layer Fallback (k<=4) [coarse_top4] | **6.536** | +3.913 | +1.144 | 84.53% | 47.97% | 0.47% (3) | 12.0 | 6.34 | 8.26 | 6.28 | 4.63 | 2.18 s / 7.60 s / 600 MB |

**Table explanation:**
- _Config / Plain-English Pipeline_: Frozen baseline or promoted configuration evaluated once on the held-out `320`-frame test split.
- _Avg Score (`[-20, +10]`) / Delta vs `T0a` / Delta vs `T0c`_: Unbiased held-out competition score and gains over `SuperPoint + MINIMA-LightGlue` (`T0a`) and official `DISK + LightGlue` (`T0c`).
- _Answered (%) / Within `1σ` (%) / Severe Wrong `>8σ` (%) / Med Error (m)_: Coverage, tight-accuracy rate, severe penalty rate, and median localization error on answered runs.
- _`<300 m` .. `≥1,200 m`_: Held-out mean competition score per drone altitude band.
- _Orin NX Mean / Worst / RAM_: Calibrated Jetson Orin NX 15 W amortized mean latency, worst-case latency, and estimated peak unified RAM footprint.

### 2.2 Paired Frame-Level Bootstrap `95%` Confidence Intervals (`test-320`, `2,000` Resamples)

| Comparison (`A vs B`) | Mean Score Difference (`A − B`) | `95%` Confidence Interval | Probability `A ≥ B` |
| --- | ---: | ---: | ---: |
| **`T1` vs `T0a`** | +3.789 | `[+3.284, +4.266]` | 100.0% |
| **`T1` vs `T0c`** | +1.020 | `[+0.681, +1.359]` | 100.0% |
| **`T2` vs `T1`** | +0.016 | `[-0.042, +0.075]` | 71.5% |
| **`T2` vs `T0a`** | +3.805 | `[+3.303, +4.277]` | 100.0% |
| **`T2b` vs `T2`** | +0.055 | `[-0.113, +0.195]` | 78.5% |
| **`T2b` vs `T1`** | +0.070 | `[-0.097, +0.223]` | 81.9% |
| **`T3` vs `T2b`** | +0.053 | `[+0.000, +0.122]` | 100.0% |
| **`T3` vs `T2`** | +0.108 | `[-0.072, +0.263]` | 90.1% |

**Table explanation:**
- _Comparison (`A vs B`)_: Pairwise upgrade comparison computed on identical frames (each frame's score is averaged across its two coarse candidate lists before resampling).
- _Mean Score Difference (`A − B`)_: Observed held-out point improvement of configuration `A` over `B`.
- _`95%` Confidence Interval_: Non-parametric percentile `95%` interval across `2,000` frame-level bootstrap resamples (`seed = 42`); intervals strictly above `0.000` indicate statistically reliable gains.
- _Probability `A ≥ B`_: Fraction of bootstrap resamples in which `A` matched or outperformed `B`.

### 2.3 Verified True-Point Inlier Coverage on Held-Out `test-320`

| Matcher (True-Tile Ground-Truth Funnel) | Overall (`≥1` inlier `≤12` px) | `<300 m` | `300–800 m` | `800–1,200 m` | `≥1,200 m` | Median True Inliers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T0a: SuperPoint + MINIMA-LG (50% pad) | 123/307 (**40.1%**) | 49.1% | 55.8% | 50.0% | 10.6% | 0.0 |
| T0c: Official DISK + LG (10% pad) | 237/307 (**77.2%**) | 86.8% | 97.5% | 77.5% | 45.7% | 198.0 |
| T1: MP_epip_p100_s3_fp16 | 267/307 (**87.0%**) | 96.2% | 100.0% | 90.0% | 63.8% | 469.0 |

**Table explanation:**
- _Matcher_: Primary fine matcher evaluated on the true ground-truth satellite tile of every paired `test-320` frame.
- _Overall (`≥1` inlier `≤12` px)_: Fraction of paired `test-320` frames achieving at least one geometrically verified homography inlier within `12` pixels of the true projection.
- _`<300 m` .. `≥1,200 m`_: Per-altitude verified true-point inlier coverage.
- _Median True Inliers_: Median count of verified true-point inliers per paired frame.

### 2.4 Held-Out `test-320` Diagnostic Plots

- [Inlier Threshold Curves (`test-320`)](results/test320/plots/plot_inlier_threshold_curves.png)
- [Altitude Band Scores (`test-320`)](results/test320/plots/plot_altitude_band_scores.png)
- [Verified True-Point Inlier Coverage (`test-320`)](results/test320/plots/plot_verified_inlier_coverage.png)
- [5-Segment Stage Waterfall & Jetson Latency Frontier (`test-320`)](results/test320/plots/plot_stage_waterfall_and_latency.png)
- [XoFTR Valid-Competitor Ratio Separation (`test-320`)](results/test320/plots/plot_xoftr_ratio_separation.png)

---

## 3. `T6`: Calibrated 6-DoF PnP + Open-Source Copernicus GLO-30 DEM (Frozen Single-Shot Held-Out `test-320`)

- **Frozen `T6` Manifest:** `frozen/t6_pnp_dem_test320_manifest.json` (`manifest_sha256 = 612599ced3118b7264028f15954b1af580315711a9a12a6dedb02c4b2167f2e2`)
- **DEM Source:** Copernicus GLO-30 (`30 m` COG, `N27 E071`, public AWS Open Data, EGM2008; flight-area terrain `159.0–225.5 m`, median `194.2 m` matching `alt_takeoff_pt_dem = 191 m`).
- **Method (`pnp_pose.py`):** Analytically inverts `query.north_up()` + `resize_query()` back to exact undistorted `320×256` thermal sensor pixels (cancelling IMU `yaw`/`pitch`/`roll`/`alt` errors), maps `T3`'s verified satellite inliers to 3D local NED `(N, E, -(z_dem − z_ref))`, and solves 6-DoF pose (`cv2.solvePnPRansac` + `cv2.solvePnPRefineLM`, gated by reprojection error `≤ 2.5` px, relative altitude diff `≤ 25%`, rotation diff `≤ 15°`, shift `≤ 200 m`). Zero extra GPU time, `0 MB` extra GPU RAM, `3.64 ms` CPU per answered run.

### 3.1 Tuning (`180` Frames = `360` Runs) & Held-Out `test-320` (`320` Frames = `640` Runs) Results

| Config | Plain-English Pipeline | Tune Avg (`360`) | Held-Out `test-320` Avg (`640`) | `test-320` Δ vs `T3` (`95%` CI) | `test-320` Δ vs `T0a` | `test-320` Δ vs `T0c` | `test-320` `≤ 1σ` (`+10`) | `test-320` Med Err (m) | `test-320` Severe Wrong | `<300 m` | `300–800 m` | `800–1,200 m` | `≥1,200 m` | Tilt `> 10°` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T0a` | SuperPoint + MINIMA-LG (`50%` pad) | `2.756` | `2.623` | `-3.913` | `+0.000` | `-2.769` | `20.47%` | `8.50` | `0.00% (0)` | `3.61` | `4.08` | `2.10` | `0.42` | — |
| `T0c` | Official DISK + LG (`10%` pad) | `5.175` | `5.392` | `-1.144` | `+2.769` | `+0.000` | `39.53%` | `10.30` | `0.00% (0)` | `5.61` | `8.11` | `4.45` | `2.29` | — |
| `T3` | Epipolar `p100` 9L + `5%` Refit + `B_INSIDE` + `1.5×` (`k2=4`) | `6.897` | `6.536` | `+0.000` | `+3.913` | `+1.144` | `47.97%` | `12.00` | `0.47% (3)` | `6.34` | `8.26` | `6.28` | **`4.63`** | `4.53` |
| `T6_flat` | `T3` + 6-DoF PnP Flat (`z = 0`, no DEM, gated) | `7.192` | `6.972` | `+0.436` `[+0.155, +0.708]` | `+4.349` | `+1.580` | `55.00%` | `10.17` | `0.47% (3)` | `6.80` | `8.88` | `7.28` | `4.60` | `5.72` |
| **`T6`** | **`T3` + 6-DoF PnP + Copernicus GLO-30 DEM (Gated)** | **`7.603`** | **`7.148`** | **`+0.612` `[+0.312, +0.902]`** | **`+4.525`** | **`+1.756`** | **`59.06%`** | **`8.37`** | **`0.47% (3)`** | **`7.43`** | **`9.26`** | **`7.35`** | `4.29` | **`6.01`** |
| `T6_map` | `T3` + Huber MAP-PnP + Copernicus GLO-30 DEM (`σZ=25m, σT=10°`) | `7.603` | `7.139` | `+0.603` `[+0.298, +0.894]` | `+4.516` | `+1.747` | `59.06%` | `8.47` | `0.47% (3)` | `7.43` | `9.29` | `7.35` | `4.22` | `6.04` |

**Table explanation:**
- _Config / Plain-English Pipeline_: Frozen baseline (`T0a`, `T0c`, `T3`) and frozen 6-DoF PnP variants (`T6_flat` DEM control, primary `T6` gated LM PnP + Copernicus GLO-30 DEM, and `T6_map` Huber MAP-PnP + DEM).
- _Tune Avg / Held-Out `test-320` Avg / `test-320` Δ vs `T3`_: Mean competition score on `[-20, +10]` across `360` tuning runs and `640` single-shot held-out runs, with `2,000`-resample paired frame-level bootstrap `95%` CIs (`P(T6 ≥ T3) = 100.0%`; pure DEM contribution `T6 − T6_flat = +0.177`, `P = 95.25%`).
- _`≤ 1σ` / Med Err / Severe Wrong_: `T6` increased `+10` accuracy by `+11.09%` (`47.97% → 59.06%`), cut median localization error by `30.2%` (`12.00 m → 8.37 m`), and introduced `0` new severe errors (`3 / 640`).
- _Altitude Bands & Tilt `> 10°`_: `T6` gained **`> +1.00` pt in every band below `1,200 m`** (`<300 m: +1.09`, `300–800 m: +1.00` to **`9.26`**, `800–1,200 m: +1.07`) and **`+1.48` pts on oblique `> 10°` tilt frames (`4.53 → 6.01`)**. At `≥ 1,200 m` (`4.63 → 4.29`), flat-terrain relief/altitude ratio is `< 3%`, where pure 6-DoF PnP has mild tilt–translation noise (a clean future ablation is applying `T6` PnP up to `1,200 m` or regularizing high-altitude tilt).


---

## 4. `T7`: Self-Supervised Boresight Free-Z MAP-PnP + Ratio `B_INSIDE` + Flat-Field `1.5×` Fallback (Frozen Single-Shot Held-Out `test-320`)

- **Frozen `T7` Manifest:** `frozen/t7_test320_manifest.json` (`manifest_sha256 = f48b9bde772ff043a0aa5aecb6c984454fff9c72fc15f9e1171d41ace1891492`)
- **Promoted Components Over `T6` (`run_t7_pipeline.py`):**
  - `B2`: Self-supervised camera-to-IMU boresight (`+0.5751°` pitch, `-0.2702°` roll, calibrated strictly on `tune < 1,200 m` with zero GT) + Free-Z 6-DoF Huber MAP-PnP (`inv_sigma_tilt = 1500 px/rad`, yaw `10×` looser).
  - `B4`: `0 ms` ratio-gated `B_INSIDE` post-check (`top1 / top2 ≥ 2.0`).
  - `B3`: `0 MB` extra RAM Stage-2b Gaussian flat-field (`sigmaX = 31`) + CLAHE (`2.5`) `1.5×` top-4 fallback (`thr = 60`, `+1.60 s` worst case → `9.20 s ≪ 24.0 s`).
- **Caveat:** `T7`'s boresight (`+0.5751°, -0.2702°`) is specific to the Pokhran UAV's physical camera mount and degrades on a differently mounted unseen drone; `T7` also retained `T6`'s `3 / 640` severe `-20` wrong answers.

| Config | Plain-English Pipeline | Tune Avg (`360`) | Held-Out `test-320` Avg (`640`) | `test-320` Δ vs `T6` (`95%` CI) | `test-320` `≤ 1σ` (`+10`) | `test-320` Med Err (m) | `test-320` Severe Wrong | `<300 m` | `300–800 m` | `800–1,200 m` | `≥1,200 m` | Orin NX Fine Worst |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T6` | `T3` + unconstrained 6-DoF PnP + GLO-30 DEM | `7.603` | `7.148` | `+0.000` | `59.06%` | `8.37` | `0.47% (3)` | `7.43` | `9.26` | `7.35` | `4.29` | `7.61 s` |
| `T7_pose` | `T6` + Boresight Free-Z MAP-PnP (`B2`) + Ratio `B_INSIDE` (`B4`) | `7.906` | `7.447` | `+0.299` `[+0.127, +0.473]` | `64.06%` | `8.65` | `0.47% (3)` | `7.28` | `9.41` | `7.69` | `5.03` | `7.61 s` |
| **`T7`** | **`T7_pose` + Gaussian Flat-Field/CLAHE `1.5×` Fallback (`B3`, `k≤4`)** | **`7.939`** | **`7.519`** | **`+0.371` `[+0.186, +0.567]`** | **`64.69%`** | **`8.66`** | `0.47% (3)` | `7.28` | **`9.41`** | **`7.69`** | **`5.26`** | **`9.20 s`** |

**Table explanation:**
- _Config / Plain-English Pipeline_: Frozen `T6` anchor compared against `T7_pose` (`B2 + B4`) and full `T7` (`+ B3`).
- _Tune Avg / Held-Out `test-320` Avg / Δ vs `T6`_: `T7` improved `≥ 1,200 m` by `+0.97` pts (`4.29 → 5.26`, `P(T7 ≥ T6) = 100.0%`), but still kept `3 / 640` severe `-20` errors and relied on Pokhran-specific boresight.

---

## 5. `T8`, `T9`, and `T10`: Satellite-on-DEM Perspective Projection, 3D Sanity Veto & Modular Deployment Tiers (Frozen Single-Shot Held-Out `test-320`)

- **Frozen Manifest:** `frozen/t8_t9_t10_test320_manifest.json` (`manifest_sha256 = 26bb1267c67adf74a6a4703cd56843803307d0230343fafa3ece3304debeb5d6`)
- **Model & RAM Invariant:** **ONE single `49 MB` fp16 Epipolar `DISK + 9-layer LightGlue`** instance (`ckpt_p100.pt`, `SHA-256 = 0cb435ea...`, `0 MB` extra neural weights, zero retraining, zero altitude-conditioned thresholds) on untouched `OrigCoarse` (`H_heldout + I_heldout`).
- **Code Modules:** `thermal_preproc.py`, `render_compare_pnp.py`, `cascade_v2_engine.py`, `analysis/run_t8_t9_t10_pipeline.py`, verified by `tests/test_t8_t9_t10.py`.

### 5.1 Architectural Choice Matrix Across `T8`, `T9`, and `T10`

| Tier | Target Role | Drone / Pokhran Hardcodes? | Fallback Stages | Satellite-on-DEM Projection | 3D Verification Bounds (Stage-1 Veto / Fallback) |
| --- | --- | :---: | --- | --- | --- |
| **`T8`** | **Conservative / Unseen-Drone Safe / Fastest** | **NONE** (`0°` boresight, `1.0×` zoom, soft `600` tilt guide, datum-free WGS84) | `1×` clean `1.5×` glow-removed fallback (`k=4`, `thr=60`) | `1.5×` (`480×384`) + `12×12` stratification (no `2.0×` polish) | Loose S1 veto (`80` pts, `2.0 px`, `40m+20%`); very loose fallback (`100` pts, `2.0/2.2 px`, `5/16` grid, `10°` IMU, `50m+25%` baro) |
| **`T9`** | **Balanced Generalizable High-Accuracy (Unseen-Drone Safe)** | **NONE** (`0°` boresight, `1.0×` zoom, soft `600` tilt guide, datum-free WGS84) | `0.65×` zoom-out (`k_ff=10, k_raw=4`) + `#17–#20` tail (`1.0×`) | `1.5×` verify + **`2.0×` (`640×512`) polish** on accepted locks + `12×12` stratification | Loose S1 veto (`80` pts, `2.0 px`, `40m+20%`); moderate fallback (`170` pts, `1.52/1.65 px`, `6/16` grid, **`7.0°` IMU**, `35m+15%` baro) |
| **`T10`** | **Max Accuracy (Full `Lab-V9` w/ Pokhran Calibration & 4-Corner Shift)** | **YES** (Pokhran self-sup `0.9758×` zoom, `+0.525°/-0.212°` boresight, stiff `1500/2000`) | `0.65×` zoom-out + `#17–#20` tail + **4-corner shifted** `0.65×` (`k=6`) & `1.5×` (`k=7`) | `1.5×` verify + **`2.0×` (`640×512`) polish** on accepted locks + `12×12` stratification | Tight Pokhran S1 veto (`120` pts, `1.65 px`, `25m+10%`) & fallback (`200` pts, `1.48/1.60 px`, `7/16` grid, `4.5°` IMU, `25m+10%` baro) |

**Table explanation:**
- _Tier / Target Role / Drone Hardcodes_: `T8` and `T9` eliminate every Pokhran drone-mount and focal-length assumption (making them directly deployable on an unseen evaluation UAV), while `T10` preserves the full `Lab-V9` accuracy ceiling.
- _Fallback Stages / Satellite-on-DEM Projection / 3D Verification Bounds_: Exact per-tier feature switches frozen in `frozen/t8_t9_t10_test320_manifest.json`.

### 5.2 Tuning (`180` Frames = `360` Runs) & `100`-Run Refilled Hard Distractor Stress Test

| Tier | Tune Avg (`360` runs) | Tune Answered | Tune `+10` (`≤ 1σ`) | Tune Med Err (m) | Tune Severe Wrong | `100`-Run Distractor FP (`95%` UB) | Orin NX Fine Mean / Max | Orin NX E2E Mean / Max (incl. `s0` DSMAC) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`T8`** | **`8.147`** | `86.7%` (`312`) | `73.9%` | `6.87` | **`0 (0.00%)`** | **`0 / 100`** (`≤ 2.95%`) | `2.33 s / 7.85 s` (`8.35 s` dist) | `9.40 s / 20.06 s` |
| **`T9`** | **`8.386`** | `90.6%` (`326`) | `74.4%` | `7.14` | **`0 (0.00%)`** | **`0 / 100`** (`≤ 2.95%`) | `3.24 s / 13.87 s` (`12.04 s` dist) | `10.31 s / 21.65 s` |
| **`T10`** | **`8.983`** | `93.1%` (`335`) | `85.0%` | `6.12` | **`0 (0.00%)`** | **`0 / 100`** (`≤ 2.95%`) | `4.30 s / 23.67 s` (`23.15 s` dist) | `11.37 s / 33.79 s` |

**Table explanation:**
- _Tune Avg / Severe Wrong / `100`-Run Distractor FP_: All three tiers passed the strict pre-freeze gate of **`0 / 360` severe wrong on `tune`** and **`0 / 100` false positives** (`100` unique frames with all near-truth tiles `≤ 1.5 × tile_m` stripped and refilled to `22` far distractors).
- _Orin NX Fine / E2E_: `T8` and `T9` both stay **cleanly under `30.0 s` End-to-End** (`20.06 s` and `21.65 s` max!) even with unmodified `s0` CPU DSMAC rendering.

### 5.3 Single-Shot Frozen Held-Out `test-320` Progression (`T0a → T3 → T6 → T7 → T8 → T9 → T10`, `640` Runs)

| Config | Plain-English Summary | Held-Out `test-320` Avg (`640`) | Δ vs `T6` (`95%` CI) | Δ vs `T7` (`95%` CI) | Answered | `≤ 1σ` (`+10`) | Med Err (m) | Severe Wrong (`> 8σ`) | `<300 m` | `300–800 m` | `800–1,200 m` | `≥1,200 m` | Orin NX Fine Mean / Max | Orin NX E2E Max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T0a` | SuperPoint + MINIMA-LG (`50%` pad) | `2.623` | `-4.525` | `-4.896` | `31.7%` | `20.5%` | `8.50` | `0 (0.00%)` | `3.61` | `4.08` | `2.10` | `0.42` | `4.04 s / 5.68 s` | — |
| `T0c` | Official DISK + LG (`10%` pad) | `5.392` | `-1.756` | `-2.127` | `67.8%` | `39.5%` | `10.30` | `0 (0.00%)` | `5.61` | `8.11` | `4.45` | `2.29` | `2.18 s / 5.68 s` | — |
| `T3` | Epipolar `p100` 9L + `5%` + `B_INSIDE` + `1.5×` | `6.536` | `-0.612` | `-0.983` | `84.5%` | `48.0%` | `12.00` | `3 (0.47%)` | `6.34` | `8.26` | `6.28` | `4.63` | `2.18 s / 7.60 s` | — |
| `T6` | `T3` + Unconstrained 6-DoF PnP + DEM | `7.148` | `+0.000` | `-0.371` | `84.5%` | `59.1%` | `8.37` | `3 (0.47%)` | `7.43` | `9.26` | `7.35` | `4.29` | `2.18 s / 7.61 s` | — |
| `T7` | `T6` + Pokhran Boresight MAP-PnP + `1.5×` FF | `7.519` | `+0.371` | `+0.000` | `84.8%` | `64.7%` | `8.66` | `3 (0.47%)` | `7.28` | `9.41` | `7.69` | `5.26` | `2.25 s / 9.20 s` | — |
| **`T8`** | **Zero-Drone-Assump. Fast + `1.5×` Sat-on-DEM + Veto** | **`7.739`** | **`+0.591`** `[+0.331, +0.869]` | **`+0.220`** `[-0.013, +0.463]` | `84.2%` | `68.0%` | `7.72` | **`0 (0.00%)`** | `7.49` | `9.67` | `7.95` | `5.42` | **`2.47 s / 9.05 s`** | **`20.06 s`** |
| **`T9`** | **Zero-Drone-Assump. + `0.65×` + Tail + `2.0×` Polish** | **`7.891`** | **`+0.742`** `[+0.452, +1.045]` | **`+0.372`** `[+0.098, +0.642]` | `86.6%` | `68.1%` | `8.21` | **`0 (0.00%)`** | `7.46` | `9.59` | `7.73` | **`6.13`** | **`3.41 s / 12.73 s`** | **`23.36 s`** |
| **`T10`** | **Full `Lab-V9` (Pokhran Calib + 4-Corner Shift)** | **`8.450`** | **`+1.302`** `[+1.006, +1.638]` | **`+0.931`** `[+0.658, +1.228]` | **`90.3%`** | **`76.2%`** | **`7.39`** | **`0 (0.00%)`** | **`7.56`** | **`9.74`** | **`8.70`** | **`7.31`** | **`4.84 s / 23.46 s`** | `35.47 s` |

**Table explanation:**
- _Held-Out `test-320` Avg / Δ vs `T6` / Δ vs `T7`_: Strictly monotonic single-shot generalization across the entire ladder (`T0a 2.623 → T0c 5.392 → T3 6.536 → T6 7.148 → T7 7.519 → T8 7.739 → T9 7.891 → T10 8.450`), with `2,000`-resample frame-paired bootstrap `95%` CIs (`P(T8 ≥ T6) = 100.0%`, `P(T8 ≥ T7) = 96.7%`, `P(T9 ≥ T7) = 99.55%`, `P(T10 ≥ T9) = 100.0%`).
- _Severe Wrong (`> 8σ`)_: **Every single new tier (`T8`, `T9`, `T10`) achieved `0 / 640 (0.00%)` severe wrong answers**, completely eliminating `T3`/`T6`/`T7`'s `3` `-20` failures.
- _Deployment Takeaway_: **`T8` (`7.739`, `0` wrong, `9.05 s` fine / `20.06 s` E2E max)** and **`T9` (`7.891`, `0` wrong, `12.73 s` fine / `23.36 s` E2E max)** both beat `T7` *without* any Pokhran drone-mount or lens-zoom hardcodes and finish cleanly inside the `30 s` End-to-End Jetson Orin NX budget; **`T10` (`8.450`, `0` wrong, `23.46 s` fine max)** represents the upper accuracy ceiling when airframe calibration and 4-corner shifted search are enabled.
