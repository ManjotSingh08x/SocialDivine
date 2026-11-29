# Fine-retrieval ablation: results

Protocol, arms and how to reproduce: [README.md](README.md). Raw caches are in `results/` (git-ignored, mirrored to Drive).

## Inputs we match (resolution check)

| item | value |
|---|---|
| drone frame | **320 × 256, uint16 thermal** (raw 19.7k–22.1k), north-up warped |
| satellite | Cartosat-3 panchromatic (optical), 4 scenes |
| `TILE_PX = 256` | coarse map-tile size only; **not** the matching size |
| crop at margin 0.5 (production) | always capped at **960 px** long side (`MATCH_LONG_SIDE`); g_m median 3.1 m/px |
| query at margin 0.5 | resized to **403–478 px** long side (5–95 %), a **1.3–1.5× upsample** of the 320 px frame |
| crop / query at margin 0.1 | 632–851 px / 510–681 px (query upsampled 1.6–2.1×) |
| SuperPoint keypoints | query 236–705 (median 386); crop about 1,900 of the 2,048 cap |
| usual SP+LG setting | LightGlue trained and evaluated at about **1024 px long side** on both images; SuperPoint trained on 240 × 320 crops |

So production matches a small, upsampled thermal query (~440 px) against a large, sharp optical crop (960 px) that holds about 4× the query's keypoints.

## Crop-margin tune

**Setup**
- MINIMA-LG, 2048 keypoints, renderer s4_512.
- 180 tune frames, 11 configs, all complete, 0 failures (laptop RTX 3050, deterministic).
- Objective: mean points, `first_accepted`, H_heldout@32 + I_heldout@32.
- `mX` is crop margin X tiles with the native resolution, so g_m follows the margin. `mX_g0.50` keeps the resolution of margin 0.5. `m0.50_g0.10` is the production crop at margin 0.1's finer resolution.

| config | points | ≤1σ | ≤4σ | >8σ | answered | true tile accepted | true-tile inliers (median) | ms / cand | g_m median |
|---|---|---|---|---|---|---|---|---|---|
| **m0.50 (baseline)** | 2.93 | .225 | .353 | 0 | .353 | .319 | 0 | 74 | 3.12 |
| m0.30 | 2.97 | .203 | .381 | 0 | .381 | .367 | 0 | 75 | 2.45 |
| m0.20 | 3.05 | .228 | .372 | 0 | .372 | .372 | 0 | 73 | 2.30 |
| m0.15 | 3.50 | .264 | .422 | 0 | .422 | .422 | 0 | 67 | 2.30 |
| m0.10 | 3.88 | .289 | .469 | 0 | .469 | .469 | 21 | 60 | 2.30 |
| m0.05 | 3.93 | .283 | .483 | 0 | .483 | .483 | 27.5 | 54 | 2.30 |
| m0.00 | 4.13 | .300 | .508 | 0 | .508 | .508 | 33 | 48 | 2.30 |
| **m0.05_g0.50 (best)** | **4.67** | .331 | **.583** | 0 | .583 | .583 | 46 | **34** | 3.12 |
| **m0.10_g0.50 (safe)** | 4.60 | .314 | .583 | 0 | .583 | .583 | 45.5 | 37 | 3.12 |
| m0.20_g0.50 | 4.48 | .322 | .553 | 0 | .553 | .553 | 42.5 | 45 | 3.12 |
| m0.50_g0.10 | 0.77 | .056 | .094 | 0 | .094 | .092 | 0 | 125 | 2.30 |

**Points by altitude group**

| group (frames) | m0.50 | m0.10 | m0.10_g0.50 | m0.05_g0.50 |
|---|---|---|---|---|
| < 300 m (49) | 4.74 | 5.93 | 6.79 | 6.83 |
| 300–800 m (55) | 3.55 | 5.25 | 6.40 | 6.45 |
| 800–1200 m (24) | 2.50 | 3.21 | 2.79 | 2.67 |
| ≥ 1200 m (52) | 0.75 | 0.81 | 1.46 | 1.68 |

**Frozen on tune** (`../fine_sweep/frozen/margin_minimalg2048.json`)
- baseline **m0.50**;
- safe **m0.10_g0.50** (the largest margin within 0.15 points of best);
- best **m0.05_g0.50**.
- No per-altitude schedule: in 5-fold CV the schedule scores 4.71 vs 4.67 for one global setting, below the 0.10 gain required.

**Reading**
1. **No setting ever gave a wrong answer** (>8σ = 0 everywhere). Every loss is "no answer", so the problem is recall, not false accepts.
2. **The gain is less map, not more pixels.**
   - At the same resolution, a smaller crop raises points 2.93 → 4.67 and true-tile accepts 32 % → 58 %.
   - Finer resolution on the same crop collapses to 0.77.
   - The native small margins, which are also finer, are worse than their held-resolution versions.
   - So matching finer, which means upsampling the 320 px thermal query more, hurts.
3. **The crop's keypoints swamp the query's.**
   - The crop has about 1,900 keypoints against about 420 on the query. Cutting the crop to about 780 lets LightGlue match.
   - The cost: rejections caused only by the nadir falling outside the crop rise to 3.1 % (best) and 2.2 % (safe).
4. **High altitude (≥ 1200 m) stays poor** at every margin (≤ 1.7 points). That's the main target of the matcher ablation.
5. **Latency per candidate halves** (74 → 34 ms) with the smaller crop.

**Transitions m0.50 → m0.05_g0.50** (frame × coarse list, 360):
- 85 no-answer cases become answers (37 of them ≤ 1σ);
- 3 move from ≤ 1σ to 1–4σ;
- 2 move from 1–4σ to no answer;
- none become wrong answers.

## Crop-margin test (320 frames, once)

Frozen settings scored once. Test points are the tuning objective (mean over H/I_heldout@32, rule `first_accepted`); the tables are in `../fine_sweep/RESULTS.md#crop-margin`.

| variant | setting | tune points | **test points** | test ≤4σ | test >8σ | ms / cand |
|---|---|---|---|---|---|---|
| baseline | m0.50 | 2.93 | **2.59** | .31 | 0 | 78–93 |
| safe | m0.10_g0.50 | 4.60 | **4.63** | .57 | 0 | 40–47 |
| best | m0.05_g0.50 | 4.67 | **4.57** | .57 | 0 | 38–45 |

- The tune gain transfers to test: +2.0 points per frame, still no wrong answers.
- Safe and best are within noise. **Safe (m0.10_g0.50) is the recommended production setting.**
- At ≥ 1200 m the test score is still only 1.5–1.7 points.

## Renderer check (s0 exact vs s4_512 mosaic, 40 tune frames at m0.05_g0.50)

| measure | value |
|---|---|
| candidates | 1,438 |
| accept flips | 5 |
| \|Δ inliers\| median / p90 / max | 0 / 4 / 40 |
| true-tile \|Δ inliers\| median | 2 |
| position difference when both accept, median | 0.6 m |
| render ms, s0 vs s4_512 | 15.2 vs 20.5 |

The mosaic renderer doesn't reduce accuracy.

## T3 easy pairs (smoke)

*Small sample on laptop CPU, a smoke test only; superseded by the n = 50 Colab runs in [Matcher ablation](#matcher-ablation).*
- Medians per pair.
- "GT-consistent" means within 3 px of the exact ground truth.
- `ok30` is the share of pairs with ≥ 30 RANSAC inliers.
- `h_err` is the error of the fitted homography at the nadir, in px.

| pairs | matcher | pairs | query kp | crop kp | repeatability | desc-NN precision | matches | GT-consistent | inliers | ok30 | h_err px |
|---|---|---|---|---|---|---|---|---|---|---|---|
| satellite self-warp | MINIMA-LG | 3 | 686 | 2048 | .53 | .99 | 376 | 359 | 359 | 1.0 | 0.09 |
| self-warp, query degraded to 320 px + upsampled | MINIMA-LG | 3 | 411 | 2048 | .62 | .89 | 277 | 250 | 249 | 1.0 | 0.18 |
| self-warp, degraded | SP + MNN | 3 | 411 | 2048 | .62 | .89 | 304 | 218 | 220 | 1.0 | 0.21 |
| drone ↔ drone (thermal, overlapping tune frames) | MINIMA-LG | 5 | 340 | 269 | .27 | .75 | 104 | 38 | 93 | 1.0 | 2.3 |
| drone ↔ drone | official SP-LG | 5 | 340 | 269 | .27 | .75 | 114 | 38 | 105 | 1.0 | 1.9 |
| drone ↔ drone | SP + MNN | 5 | 340 | 269 | .27 | .75 | 134 | 38 | 107 | 1.0 | 2.2 |
| satellite 2023 ↔ 2024 (same place) | MINIMA-LG | 4 | 2028 | 2048 | .29 | .32 | 767 | 523 | 527 | 1.0 | 0.86 |
| satellite 2023 ↔ 2024 | SP + MNN | 4 | 2028 | 2048 | .29 | .34 | 775 | 143 | 176 | 1.0 | 0.77 |

**Early reading (to be confirmed at n = 50)**
- The code, the masks, the coordinates and the ground-truth maths are correct: self-warp lands within 0.1–0.2 px.
- The 320 px resolution loss alone does not break matching on optical imagery.
- SuperPoint + LightGlue matches thermal ↔ thermal: about 100 inliers. The metadata ground truth there is good to about 2 px, which is why fewer matches count as GT-consistent at 3 px.
- Temporal change between satellite dates is no problem either.
- So the failure is specific to **thermal ↔ optical**, the modality gap. The funnel on real pairs (A0, T1, T2) will show whether it is lost at detection (repeatability) or description (descriptor-NN precision).

## Matcher ablation

**Run:** Colab L4, 2026-11-28 22:06 → 2026-11-29 07:03 UTC, 0 failed frames.
- 15 arms × 2 crop margins (`m0.50` production crop, `m0.05_g0.50` frozen margin), on 180 tune frames.
- Selection on tune only, frozen in `frozen/ablate_<arm>_<margin>.json`. Test (320) run once per (arm, margin).
- Raw files: `results/` here (git-ignored) and `MyDrive/socialdivine/results/ablation/`.
- Objective: mean points, first_accepted rule, H_heldout + I_heldout @32.
- Arm meanings: see the arm index in README.md. Settings: s0/s1 are the arm's settings in `ablate.py ARMS`; tN = min_inliers threshold.

### Easy pairs (T3, n = 50 per kind; medians)

| pairs | matcher | matches | inliers | ≥30 inliers | h_err px | repeatability @6 px (chance) | desc-NN precision @6 px |
|---|---|---|---|---|---|---|---|
| satellite self-warp | all four | 357–426 | 327–350 | 100% | 0.07–0.10 | .66 (.23) | **.97** |
| self-warp, query degraded to 320 px + upsampled | all four | 229–253 | 195–220 | 100% | 0.12–0.15 | .80 (.23) | .93 |
| drone ↔ drone (thermal, overlapping) | all four | 64–88 | 59–68 | 76–80% | 2.4–2.7 | .52 (.32) | **.71** |
| satellite 2023 ↔ 2024 | MINIMA-LG / SP-LG / SuperGlue | 931–998 | 740–759 | 100% | 1.1 | .56 (.23) | .49 |
| satellite 2023 ↔ 2024 | SP + MNN | 857 | 445 | 100% | 1.1 | .56 (.23) | .49 |

- **The pipeline is not buggy:** self-warp lands at 0.1 px.
- **None of these is the cause on its own:** downsampling to 320 px, thermal ↔ thermal, or temporal change.

### Stage funnel on the true tile (tune, medians, `m0.05_g0.50` unless stated)

**Why the 12 px column.** The metadata ground truth is only good to about 5 px: `h_err` is 5.2 px even for accepted homographies. So the 12 px columns are the fair ones, and 3 px under-counts.

| arm | crop kp | matches | GT-consistent @12 | RANSAC inliers | GT-consistent inliers @12 | desc-NN precision @6 |
|---|---|---|---|---|---|---|
| A0 MINIMA-LG | 849 | 86 | 55 | 51 | 37 | **.077** |
| A0 MINIMA-LG @ m0.50 | 2048 | **5** | 1 | **0** | 0 | .063 |
| T1 SP + MNN (plain) | 849 | 127 | 20 | 19 | 14 | .077 |
| T2 SP + SuperGlue | 849 | 83 | 54 | 46 | 34 | .077 |
| T2 SP + SuperGlue @ m0.50 | 2048 | 39 | 20 | 15 | 11 | .063 |
| T6 no upsample (×1.0) | 694 | 69 | 49 | 44 | 33 | .077 |
| T6 both ~2048 px ("LG standard") | 2048 | 141 | **7** | 32 | 2 | **.012** |
| T9 polarity inverted | 849 | 82 | 46 | 38 | 22 | .019 |
| T9 CLAHE | 990 | 110 | 72 | 66 | 45 | .098 |
| T7 SIFT + LG | – | 176 | 88 | 111 | 74 | – |
| T7 ALIKED + LG | – | 159 | 92 | 112 | 77 | – |
| **T7 DISK + LG** | – | **455** | **232** | **347** | **188** | – |
| T8 XoFTR | – | 423 | 55 | 45 | 36 | – |

- SuperPoint's descriptor nearest-neighbour precision across thermal ↔ optical is **0.06–0.08**. Compare 0.97 on self-warp, 0.71 on thermal ↔ thermal and 0.49 across satellite dates.
- SuperPoint's keypoints repeat only slightly above chance (.40 vs .34 at 6 px).
- LightGlue's context still turns this into about 55 correct matches on a small crop. With 2,048 crop keypoints at m0.50, MINIMA-LG collapses to about 5 matches, while SuperGlue keeps 39 and plain MNN keeps 160 (mostly wrong).
- RANSAC receives few correct matches, so it is not where the signal is lost.

### Test (320 frames, once): points @32

`production` = A0 at threshold 30. `production_tuned` = A0 with its tuned threshold (4.945 at the frozen margin, 2.955 at m0.50). Swap effect = arm best − production_tuned. Wrong = share with error > 8σ (best variant).

| arm | what changes | m0.50 default / best | m0.05_g0.50 default / safe / best | swap effect @ m0.05 | wrong |
|---|---|---|---|---|---|
| A0 | MINIMA-LG (production) | 2.62 / 2.96 | 4.66 / 5.08 / 4.95 | 0 | 0.9% |
| T1 | LG → mutual NN | 1.61 / 4.31 | 2.23 / 4.68 / 4.68 | −0.26 | 0 |
| T2 | LG → SuperGlue | 3.28 / 4.46 | 4.45 / 5.08 / 5.08 | +0.13 | 0.6% |
| T2b official | MINIMA → official SP-LG weights | 2.46 / 3.61 | 4.12 / 4.66 / 4.93 | −0.02 | 0.5% |
| T2b noadapt | LG adaptive depth/width off | 3.09 / 3.39 | 4.71 / 5.18 / 5.07 | +0.12 | 1.2% |
| T2b filter | filter threshold 0.01 | 2.66 / 3.37 | 4.65 / 4.95 / 4.84 | −0.11 | 2.0% |
| T2b fp32 | fp32 instead of fp16 | 2.63 / 3.05 | 4.64 / 4.98 / 4.89 | −0.06 | 1.1% |
| T5 px | RANSAC 6 / 10 px | 2.80 / 3.06 | 4.90 / 4.93 / 4.99 | +0.04 | 0.9% |
| T5 method | RANSAC / 4-DoF affine | 2.59 / 3.11 | 4.59 / 4.91 / 5.02 | +0.07 | 0.6% |
| T6 | query upsample 1.0 / 0.75 / ~2048 px | 2.45 / 2.97 | 4.51 / 5.07 / **5.20** | +0.25 | 0 |
| T7 SIFT | SP → SIFT (+LG) | 1.34 / 1.68 | 4.73 / 4.73 / 4.78 | −0.17 | 0.3% |
| T7 ALIKED | SP → ALIKED (+LG) | **4.35 / 5.18** | 4.96 / 5.15 / 5.08 | +0.13 | 1.1% |
| **T7 DISK** | **SP → DISK (+LG)** | 4.31 / 4.75 | **5.45** / 5.40 / **5.45** | **+0.51** | **0** |
| T8 | detector-free XoFTR | 2.07 / 2.24 | 3.81 / 3.81 / 3.80 | −1.15 | 0.5% |
| T9 | invert / CLAHE query | 1.38 / 3.06 | 4.11 / 4.77 / 4.91 | −0.04 | 0 |

**Paired bootstrap on test against A0 production_tuned at m0.05_g0.50** (4,000 resamples):

| arm | Δ points | 95% CI | frames gained / lost |
|---|---|---|---|
| T7 DISK best (thr 30) | **+0.51** | **[+0.12, +0.89]** | 48 / 26 |
| T6 upsample 1.0 | +0.25 | [−0.02, +0.55] | 22 / 17 |
| T2b noadapt safe | +0.24 | [+0.02, +0.47] | 23 / 13 |
| T7 ALIKED @ m0.50 best | +0.23 | [−0.18, +0.67] | 45 / 41 |
| T2 SuperGlue | +0.13 | [−0.25, +0.52] | 38 / 29 |
| T1 MNN | −0.26 | [−0.65, +0.14] | 34 / 51 |
| T8 XoFTR | −1.15 | [−1.67, −0.62] | 36 / 90 |

### Margin regrid for the two best arms (tune only, 11 crops)

| arm | best crop (tune points) | m0.05_g0.50 | m0.50 |
|---|---|---|---|
| DISK + LG | m0.20_g0.50 (5.48), then m0.10_g0.50 (5.35) | 5.26 | 4.22 |
| ALIKED + LG | m0.15 (5.40), then m0.10 (5.34) | 4.88 | 4.51 |

- Both prefer a slightly larger crop than MINIMA-LG does: 0.15–0.20 against 0.05.
- These crops have **not** been run on test.

### Conclusions

1. **Not the code, not RANSAC, not the matching resolution.**
   - Easy pairs pass, with self-warp at 0.1 px.
   - RANSAC threshold and model change ≤ 0.1 points.
   - Matching at "standard" ~2048 px is the worst setting: descriptor precision 0.012.
2. **The weak link is the SuperPoint descriptor across thermal ↔ optical (the modality gap).**
   - Its NN precision is 0.07, against 0.71 thermal ↔ thermal and 0.97 for the same image.
   - Swapping SuperPoint for DISK is the only change that clearly beats production on test: +0.51 [+0.12, +0.89]. It does so at the default threshold 30 with 0 wrong answers, and about 4× more correct true-tile inliers (188 vs 37).
3. **LightGlue is not the bottleneck on a small crop; it is the bottleneck on a big one.**
   - On a small crop, MNN is worse (T1 −0.26) and SuperGlue is only a tie (T2 +0.13, CI spans 0). LG's context is what rescues SuperPoint's weak descriptors.
   - On the 960 px production crop, MINIMA-LG collapses (5 matches), while SuperGlue (+1.5), MNN (+1.35) and ALIKED/DISK-LG (+2.2 / +1.8) do not.
   - The margin fix (smaller crop) and a detector swap both remove that collapse.
4. **Weights and config, upsampling, preprocessing:**
   - MINIMA vs official weights is a wash at the frozen margin. The official weights are better at m0.50 (+0.65).
   - Disabling LG adaptive depth/width and not upsampling the query are small, borderline gains (+0.24, +0.25).
   - Inverting polarity hurts. CLAHE adds inliers but not points.
5. **Dense or detector-free XoFTR is worse** (−1.15). Dense matching alone is not the fix.
6. **Thresholds:** tuned thresholds below 30 (8–15) buy recall but bring 0.5–2% wrong answers. DISK needs no such trade.

### Recommended next steps

- Try **DISK + LG at m0.20_g0.50 / m0.10_g0.50**, frozen from the regrid, as a new production candidate. It needs one test run, plus a Jetson latency check: DISK is about 87 ms per candidate on the L4 vs 51 ms for MINIMA-LG.
- Combine it with query upsample 1.0 and LG non-adaptive.
- Test a thermal-trained or cross-modal descriptor (e.g. MINIMA's other matchers, or a DISK fine-tune) as the next lever.
