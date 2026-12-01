# Fine-retrieval sweep: which fine matcher localises the UAV frame (Pokhran test split, 320 frames)

## 1. What was run

- **Coarse candidate lists (k ∈ {16, 32, 48, 64}):**
  - `H_heldout`: CAEVL + CNN-VLAD → DSMAC → CFOG/RIFT;
  - `I_heldout`: CAEVL → DSMAC → CFOG/RIFT;
  - `oracle`: the true tile plus k−1 random cuts at least one tile away. This is an upper bound for fine matching on its own.
- **Fine matchers (zero-shot):**
  - XoFTR (640, fp16);
  - SuperPoint + LightGlue at 2048 / 4096 keypoints;
  - SuperPoint + **MINIMA** LightGlue at 2048 / 4096 keypoints.
  - STHN and UASTHN were also run; they were then dropped (§6).
- **Pipeline per candidate:**
  - render a map crop (mosaic renderer `s4_512`) and match it;
  - fit a homography with MAGSAC (RANSAC);
  - accept with the shipped rules: inliers ≥ 40 for XoFTR, ≥ 30 for the LightGlue variants; scale 0.7–1.4; |rotation| ≤ 30°; UAV nadir inside the crop; within 5.5 km of the prior.
- **Frame answer:**
  - `first_accepted`: the first accepted candidate in coarse order;
  - `max_inliers`: the accepted candidate with the most inliers.
- **Scoring (problem statement):**
  - σ = hypot(8, 3·max(alt, 100)/f);
  - points: +10 within 1σ, +6 within 2σ, +3 within 4σ, 0 within 8σ, −20 beyond 8σ, 0 for no answer;
  - **correct tile** = the chosen candidate lies within half a tile of the true footprint centre.
- **Protocol:**
  - nothing was tuned, so only the test split was scored;
  - latency was measured on an NVIDIA H100 NVL shared with other users' jobs, not the Orin;
  - raw per-pair and per-frame data are under `results/`, git-ignored;
  - visual check in [`../fusion_sweep/outliers.ipynb`](../fusion_sweep/outliers.ipynb), section 5; glossary in [`../EXPERIMENTS.md`](../EXPERIMENTS.md).

## 2. Headline

**SuperPoint + MINIMA LightGlue (2048 kp), rule `first_accepted`, scores +2.64 points per frame** at I_heldout k=32. H_heldout k=32 gives +2.65, and the maximum is +2.66 at I_heldout k=48/64.

| metric (I_heldout k=32) | value |
|---|---|
| frames answered | 31% |
| correct tile | 30% |
| answered with a different tile | 1% |
| within 1σ / 2σ / 4σ | 21% / 28% / 31% |
| median error (answered frames) | 0.76σ (8.3 m) |
| matcher time per candidate (p50) | 62 ms |

| matcher (I_heldout k=32, better rule) | mean points | correct tile | different tile | matcher ms p50 |
|---|---|---|---|---|
| MINIMA-LG 2048 | **+2.64** | 0.30 | 0.01 | 62 |
| MINIMA-LG 4096 | +2.62 | 0.29 | 0.03 | 64 |
| SP+LG 2048 | +2.52 | 0.21 | 0.11 | 70 |
| SP+LG 4096 | +2.43 | 0.21 | 0.10 | 70 |
| XoFTR | +2.10 | 0.14 | 0.12 | 170 |

## 3. Key findings

1. **The fine stage is the bottleneck, not coarse retrieval.**
   - Coarse retrieval puts the true tile in the list 93–96% of the time.
   - With the oracle list, where it's always there, the best matcher still scores the same +2.64.
   - The LightGlue matchers accept only 28–33% of frames even when given the true tile.
2. **k barely matters.** From 16 to 64, MINIMA-LG gains at most +0.05. SP+LG gains up to +0.12 and XoFTR up to +0.33, both still below MINIMA-LG.
3. **`first_accepted` vs `max_inliers`.**
   - For the LightGlue variants, `first_accepted` gives far fewer "different tile" answers (1–6% against 4–12%) at the same answer rate, because the coarse order is a strong prior. XoFTR: 6–10% against 10–16%.
   - On points it wins for MINIMA-LG; for plain SP+LG the two rules are within ±0.03.
4. **Altitude** (MINIMA-LG 2048, I_heldout k=32):

   | altitude band | correct tile | within 1σ |
   |---|---|---|
   | < 150 m | 0.30 | 0.17 |
   | 150–300 m | 0.50 | 0.34 |
   | 300–500 m | 0.44 | 0.40 |
   | 500–800 m | 0.44 | 0.35 |
   | 800–1200 m | 0.30 | 0.12 |
   | ≥ 1200 m | 0.05 | 0.01 |

   It works best from 150 to 800 m and almost never above 1200 m, where each tile is 2.3–4.6 km wide.

## 4. Hard extra candidates: they are neighbours, not confusions

Adding candidates raises the tile-level "different tile" rate, for example XoFTR `max_inliers` from 10% to 15% between k=16 and k=64. The generated "Neighbour analysis" table below breaks down every accepted candidate:

- **No keypoint matcher ever accepted a candidate more than 1.5 tiles from the truth**, whether from the retrieval lists or from the oracle's random negatives. Count: 0.
- **Every accepted "different tile" is an overlapping neighbour within 1.3 tiles (all under 1.5).** It localises the UAV within 4σ: MINIMA-LG and SP+LG 100%, XoFTR 99.3%. No accepted answer at all is beyond 8σ.
- **So these answers score positive points.** Examples:
  - MINIMA-LG first_accepted: 5 such answers at I_heldout k=64, +38 points;
  - SP+LG first_accepted: 18 answers, +127 points.
- The tile-hit metric therefore **understates** the matchers. Extra candidates cost latency, not correctness.

You can check this frame by frame in the notebook's section 5: its location map shows each estimate against 1σ / 4σ / 8σ / 10σ circles.

## 5. Remaining issues

| issue | evidence |
|---|---|
| **Missed accepts (the main loss)** | The matchers abstain on about 69% of frames (oracle included). The points are here. |
| **Crop placement (minor)** | In a few frames (about 5, MINIMA-LG 2048, `first_accepted`, I_heldout), the list's true-tile candidate got a median of 6.5 inliers against 49 for the neighbour that was chosen. Overall, a crop centred on the true footprint gets about as many inliers as the chosen neighbour (median 61 against 58), so placement matters only occasionally. |
| **Redundant matching** | 134–168 accepted neighbours per matcher (retrieval lists, k ≤ 64). Overlapping candidates are matched one by one, which wastes about 60–170 ms each. |
| **High altitude (≥ 1200 m)** | Correct tile 5%, within 1σ 1%. Matching fails at 9–18 m/px with 2.3–4.6 km tiles. |

## 6. Dropped: STHN and UASTHN

- **STHN** has no inlier gate. It accepts distant look-alikes, scores −8.3 points per frame, and its median error is 17σ.
- **UASTHN:**
  - Without rejection it scores −3.5.
  - With an uncertainty gate chosen on 155 of the 180 tune frames, it reaches +1.9 to +2.0 at k=32 (1.4–2.1 across k).
  - Before gating it accepted 1,306 distant candidates (more than 1.5 tiles away) across the I_heldout and H_heldout lists.
- **Cost:** both are 6–9× slower than LightGlue (409 / 571 ms per candidate).
- **Status:** removed from the default jobs. The code and their measured rows are kept for reference.

## 7. How to fix it: techniques and literature

| fix | idea | literature |
|---|---|---|
| **Position consensus across overlapping candidates** | Neighbours that localise the same spot agree; look-alikes do not. Cluster the estimated positions (radius about 1σ) and accept on summed inliers or ≥ 2 agreeing candidates. The per-candidate inlier gate can then drop for more recall, without admitting distant false positives. | HLoc (Sarlin et al., CVPR 2019); InLoc (Taira et al., CVPR 2018); Patch-NetVLAD (Hausler et al., CVPR 2021) |
| **Clustered / footprint-centred crops** | Merge candidates whose crops overlap by more than 50% into one larger crop centred on the cluster, and match once. This removes the redundant matches and covers the occasional badly placed crop; the mosaic renderer already holds the union. Grow the margin with altitude. | HLoc's clustering of retrieved images |
| **Stronger cross-modal matchers** | Use on the top 2–4 clusters only, because of latency. | MINIMA's dense variants, MINIMA-RoMa / LoFTR (Jiang et al., CVPR 2025); MatchAnything (He et al., 2025); RoMa (Edstedt et al., CVPR 2024); Efficient LoFTR (Wang et al., CVPR 2024); GIM (Shen et al., ICLR 2024) |
| **Modality-bridging inputs** | CLAHE, contrast inversion, or matching on CFOG / phase-congruency maps. Our GPU code for these already exists in `fusion_sweep/handcrafted_*`. | – |
| **Learned verification** | Replace the fixed inlier count with a small accept model fitted on the tune split (inliers, inlier ratio, scale, rotation, consensus count). | learned correspondence filtering: Yi et al., "Learning to Find Good Correspondences" (CVPR 2018); OANet (Zhang et al., ICCV 2019); NG-RANSAC (Brachmann & Rother, ICCV 2019). Robust estimation: MAGSAC++ (Barath et al., CVPR 2020) |
| **Hard-negative-aware training** | Fine-tune LightGlue / MINIMA on thermal↔PAN pairs, with hard negatives mined from our own coarse lists. For retrieval, push look-alikes down the list. | NetVLAD (Arandjelović et al., CVPR 2016); Sample4Geo (Deuser et al., ICCV 2023); STGL (Xiao et al., IROS 2023); CosPlace (Berton et al., CVPR 2022); EigenPlaces (Berton et al., ICCV 2023) |

**Suggested order:**
1. Consensus. It needs only a tune-split run of MINIMA-LG and SP+LG, then offline scoring.
2. Clustered crops.
3. A zero-shot screen of the stronger matchers on Oracle@16.
4. Fine-tuning, only if those plateau.

Any threshold is chosen on the 180 tune frames, and the test split is scored once.

## 8. Caveats

- The H100 was shared, so absolute latencies are noisy. None of this has been timed on the Orin.
- The "different tile" counts use the strict tile-hit rule. Use the position-based columns (within 4σ / beyond 8σ) for the real error rate.
- The UASTHN threshold came from 155 of the 180 tune frames (the run was stopped).

<!-- generated by fine_sweep/report.py below this line; edit only the summary above -->

## Definitions

- sigma = hypot(8, 3 * max(alt, 100) / cam_fx) metres. Points per frame: error <= 1 sigma +10, <= 2 sigma +6, <= 4 sigma +3, <= 8 sigma 0, > 8 sigma -20, no answer 0. `mean_points` is the mean over all frames.
- correct tile: the chosen candidate lies within tile/2 of the true footprint centre. `correct tile` and `accept` are fractions of all frames; `false accept` = answered with a wrong tile.
- Rules: `max_inliers` = answer with the candidate having the most inliers; `first_accepted` = first candidate (in coarse rank order) passing the inlier gate.
- Error percentiles (`err sigma`) are over answered frames only, in units of sigma.
- Coarse: `H_heldout`, `I_heldout` = retrieval candidates (top k); `oracle` = true tile always among candidates (upper bound for fine matching alone).
- Frames: 320. Latency source: matcher=main_run;render=timing_run (matcher ms from the main run, render ms from the inline timing run). Machine: NVIDIA H100 NVL (shared, not the Orin).

## Main table

One table per coarse method at k=32 (best rule per matcher by mean_points, sorted by mean_points), then a k-sweep table of the best 3 matchers per coarse method (mean points / correct tile per k).

### H_heldout, k=32

| matcher | rule | accept | correct tile | false accept | <=1 sigma | <=2 sigma | <=4 sigma | err sigma p50 | mean points |
|---|---|---|---|---|---|---|---|---|---|
| SuperPoint + MINIMA LightGlue (2048 kp) | first_accepted | 0.312 | 0.300 | 0.013 | 0.216 | 0.284 | 0.312 | 0.765 | 2.653 |
| SuperPoint + MINIMA LightGlue (4096 kp) | first_accepted | 0.312 | 0.291 | 0.022 | 0.209 | 0.272 | 0.312 | 0.841 | 2.591 |
| SuperPoint + LightGlue (2048 kp) | max_inliers | 0.303 | 0.200 | 0.103 | 0.181 | 0.259 | 0.303 | 0.842 | 2.413 |
| SuperPoint + LightGlue (4096 kp) | max_inliers = first_accepted | 0.303 | 0.275 | 0.028 | 0.178 | 0.259 | 0.303 | 0.879 | 2.400 |
| XoFTR (640, fp16) | max_inliers | 0.259 | 0.128 | 0.131 | 0.166 | 0.225 | 0.259 | 0.864 | 2.116 |

### I_heldout, k=32

| matcher | rule | accept | correct tile | false accept | <=1 sigma | <=2 sigma | <=4 sigma | err sigma p50 | mean points |
|---|---|---|---|---|---|---|---|---|---|
| SuperPoint + MINIMA LightGlue (2048 kp) | first_accepted | 0.312 | 0.300 | 0.013 | 0.212 | 0.284 | 0.312 | 0.758 | 2.641 |
| SuperPoint + MINIMA LightGlue (4096 kp) | first_accepted | 0.316 | 0.291 | 0.025 | 0.209 | 0.278 | 0.316 | 0.843 | 2.619 |
| SuperPoint + LightGlue (2048 kp) | max_inliers | 0.312 | 0.206 | 0.106 | 0.191 | 0.272 | 0.312 | 0.823 | 2.516 |
| SuperPoint + LightGlue (4096 kp) | max_inliers | 0.309 | 0.212 | 0.097 | 0.178 | 0.263 | 0.309 | 0.832 | 2.428 |
| XoFTR (640, fp16) | max_inliers | 0.266 | 0.144 | 0.122 | 0.156 | 0.228 | 0.263 | 0.907 | 2.097 |

### oracle, k=32

| matcher | rule | accept | correct tile | false accept | <=1 sigma | <=2 sigma | <=4 sigma | err sigma p50 | mean points |
|---|---|---|---|---|---|---|---|---|---|
| SuperPoint + MINIMA LightGlue (4096 kp) | first_accepted | 0.325 | 0.312 | 0.013 | 0.197 | 0.294 | 0.325 | 0.818 | 2.644 |
| SuperPoint + MINIMA LightGlue (2048 kp) | first_accepted | 0.325 | 0.316 | 0.009 | 0.194 | 0.291 | 0.325 | 0.830 | 2.622 |
| SuperPoint + LightGlue (4096 kp) | max_inliers = first_accepted | 0.281 | 0.266 | 0.016 | 0.169 | 0.247 | 0.281 | 0.846 | 2.259 |
| SuperPoint + LightGlue (2048 kp) | max_inliers | 0.275 | 0.275 | 0.000 | 0.175 | 0.237 | 0.275 | 0.798 | 2.237 |
| XoFTR (640, fp16) | max_inliers = first_accepted | 0.147 | 0.138 | 0.009 | 0.094 | 0.128 | 0.147 | 0.900 | 1.200 |

### k-sweep, H_heldout (top 3 at k=32)

| matcher | mean pts k=16 | mean pts k=32 | mean pts k=48 | mean pts k=64 | correct tile k=16 | correct tile k=32 | correct tile k=48 | correct tile k=64 |
|---|---|---|---|---|---|---|---|---|
| SuperPoint + MINIMA LightGlue (2048 kp) | 2.653 | 2.653 | 2.653 | 2.653 | 0.300 | 0.300 | 0.300 | 0.300 |
| SuperPoint + MINIMA LightGlue (4096 kp) | 2.591 | 2.591 | 2.591 | 2.591 | 0.291 | 0.291 | 0.291 | 0.291 |
| SuperPoint + LightGlue (2048 kp) | 2.394 | 2.413 | 2.444 | 2.475 | 0.203 | 0.200 | 0.200 | 0.197 |

### k-sweep, I_heldout (top 3 at k=32)

| matcher | mean pts k=16 | mean pts k=32 | mean pts k=48 | mean pts k=64 | correct tile k=16 | correct tile k=32 | correct tile k=48 | correct tile k=64 |
|---|---|---|---|---|---|---|---|---|
| SuperPoint + MINIMA LightGlue (2048 kp) | 2.641 | 2.641 | 2.659 | 2.659 | 0.300 | 0.300 | 0.300 | 0.300 |
| SuperPoint + MINIMA LightGlue (4096 kp) | 2.591 | 2.619 | 2.638 | 2.638 | 0.291 | 0.291 | 0.291 | 0.291 |
| SuperPoint + LightGlue (2048 kp) | 2.425 | 2.516 | 2.516 | 2.547 | 0.209 | 0.206 | 0.203 | 0.200 |

### k-sweep, oracle (top 3 at k=32)

| matcher | mean pts k=16 | mean pts k=32 | mean pts k=48 | mean pts k=64 | correct tile k=16 | correct tile k=32 | correct tile k=48 | correct tile k=64 |
|---|---|---|---|---|---|---|---|---|
| SuperPoint + MINIMA LightGlue (4096 kp) | 2.644 | 2.644 | 2.644 | 2.644 | 0.309 | 0.312 | 0.309 | 0.306 |
| SuperPoint + MINIMA LightGlue (2048 kp) | 2.622 | 2.622 | 2.622 | 2.622 | 0.312 | 0.316 | 0.312 | 0.312 |
| SuperPoint + LightGlue (4096 kp) | 2.259 | 2.259 | 2.259 | 2.259 | 0.263 | 0.266 | 0.263 | 0.259 |

## Rule comparison

All rules per matcher at I_heldout, k=32. `unc thr` = frozen unc_sigma threshold, `reject` = fraction of answers dropped by the gate (reject rules only).

| matcher | rule | accept | correct tile | false accept | <=1 sigma | err sigma p50 | mean points | unc thr | reject |
|---|---|---|---|---|---|---|---|---|---|
| XoFTR (640, fp16) | first_accepted | 0.266 | 0.184 | 0.081 | 0.153 | 0.907 | 2.084 | - | - |
| XoFTR (640, fp16) | max_inliers | 0.266 | 0.144 | 0.122 | 0.156 | 0.907 | 2.097 | - | - |
| SuperPoint + LightGlue (2048 kp) | first_accepted | 0.312 | 0.259 | 0.053 | 0.188 | 0.836 | 2.484 | - | - |
| SuperPoint + LightGlue (2048 kp) | max_inliers | 0.312 | 0.206 | 0.106 | 0.191 | 0.823 | 2.516 | - | - |
| SuperPoint + LightGlue (4096 kp) | first_accepted | 0.309 | 0.275 | 0.034 | 0.178 | 0.885 | 2.419 | - | - |
| SuperPoint + LightGlue (4096 kp) | max_inliers | 0.309 | 0.212 | 0.097 | 0.178 | 0.832 | 2.428 | - | - |
| SuperPoint + MINIMA LightGlue (2048 kp) | first_accepted | 0.312 | 0.300 | 0.013 | 0.212 | 0.758 | 2.641 | - | - |
| SuperPoint + MINIMA LightGlue (2048 kp) | max_inliers | 0.312 | 0.263 | 0.050 | 0.209 | 0.758 | 2.619 | - | - |
| SuperPoint + MINIMA LightGlue (4096 kp) | first_accepted | 0.316 | 0.291 | 0.025 | 0.209 | 0.843 | 2.619 | - | - |
| SuperPoint + MINIMA LightGlue (4096 kp) | max_inliers | 0.316 | 0.244 | 0.072 | 0.203 | 0.843 | 2.594 | - | - |

## Coarse vs oracle

Best rule per cell (mean_points). If oracle >> I_heldout/H_heldout the bottleneck is coarse retrieval; if oracle is also low, fine matching is the bottleneck. Cells: mean points / correct tile.

| matcher | coarse | k=16 | k=32 | k=48 | k=64 | coarse R@k (k=16..64) |
|---|---|---|---|---|---|---|
| XoFTR (640, fp16) | H_heldout | 1.975 / 0.134 | 2.116 / 0.128 | 2.178 / 0.119 | 2.250 / 0.119 | 0.931 / 0.947 / 0.950 / 0.950 |
| XoFTR (640, fp16) | I_heldout | 1.966 / 0.147 | 2.097 / 0.144 | 2.159 / 0.138 | 2.294 / 0.134 | 0.941 / 0.956 / 0.956 / 0.956 |
| XoFTR (640, fp16) | oracle | 1.181 / 0.138 | 1.200 / 0.138 | 1.250 / 0.131 | 1.250 / 0.134 | 1.000 / 1.000 / 1.000 / 1.000 |
| SuperPoint + LightGlue (2048 kp) | H_heldout | 2.394 / 0.203 | 2.413 / 0.200 | 2.444 / 0.200 | 2.475 / 0.197 | 0.931 / 0.947 / 0.950 / 0.950 |
| SuperPoint + LightGlue (2048 kp) | I_heldout | 2.425 / 0.209 | 2.516 / 0.206 | 2.516 / 0.203 | 2.547 / 0.200 | 0.941 / 0.956 / 0.956 / 0.956 |
| SuperPoint + LightGlue (2048 kp) | oracle | 2.237 / 0.275 | 2.237 / 0.275 | 2.237 / 0.275 | 2.237 / 0.275 | 1.000 / 1.000 / 1.000 / 1.000 |
| SuperPoint + LightGlue (4096 kp) | H_heldout | 2.362 / 0.275 | 2.400 / 0.275 | 2.400 / 0.275 | 2.419 / 0.275 | 0.931 / 0.947 / 0.950 / 0.950 |
| SuperPoint + LightGlue (4096 kp) | I_heldout | 2.409 / 0.222 | 2.428 / 0.212 | 2.428 / 0.206 | 2.438 / 0.275 | 0.941 / 0.956 / 0.956 / 0.956 |
| SuperPoint + LightGlue (4096 kp) | oracle | 2.259 / 0.263 | 2.259 / 0.266 | 2.259 / 0.263 | 2.259 / 0.259 | 1.000 / 1.000 / 1.000 / 1.000 |
| SuperPoint + MINIMA LightGlue (2048 kp) | H_heldout | 2.653 / 0.300 | 2.653 / 0.300 | 2.653 / 0.300 | 2.653 / 0.300 | 0.931 / 0.947 / 0.950 / 0.950 |
| SuperPoint + MINIMA LightGlue (2048 kp) | I_heldout | 2.641 / 0.300 | 2.641 / 0.300 | 2.659 / 0.300 | 2.659 / 0.300 | 0.941 / 0.956 / 0.956 / 0.956 |
| SuperPoint + MINIMA LightGlue (2048 kp) | oracle | 2.622 / 0.312 | 2.622 / 0.316 | 2.622 / 0.312 | 2.622 / 0.312 | 1.000 / 1.000 / 1.000 / 1.000 |
| SuperPoint + MINIMA LightGlue (4096 kp) | H_heldout | 2.591 / 0.291 | 2.591 / 0.291 | 2.591 / 0.291 | 2.591 / 0.291 | 0.931 / 0.947 / 0.950 / 0.950 |
| SuperPoint + MINIMA LightGlue (4096 kp) | I_heldout | 2.591 / 0.291 | 2.619 / 0.291 | 2.638 / 0.291 | 2.638 / 0.291 | 0.941 / 0.956 / 0.956 / 0.956 |
| SuperPoint + MINIMA LightGlue (4096 kp) | oracle | 2.644 / 0.309 | 2.644 / 0.312 | 2.644 / 0.309 | 2.644 / 0.306 | 1.000 / 1.000 / 1.000 / 1.000 |

## Altitude bands

Top 3 configurations per retrieval coarse method (by mean_points; only the best k is kept per matcher and rule): correct tile / fraction <= 1 sigma per altitude band (m).

### H_heldout

| configuration | mean points | tile lt150 | tile 150-300 | tile 300-500 | tile 500-800 | tile 800-1200 | tile ge1200 | <=1s lt150 | <=1s 150-300 | <=1s 300-500 | <=1s 500-800 | <=1s 800-1200 | <=1s ge1200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SuperPoint + MINIMA LightGlue (2048 kp), first_accepted, k=16 | 2.653 | 0.304 | 0.500 | 0.440 | 0.437 | 0.300 | 0.051 | 0.174 | 0.342 | 0.400 | 0.352 | 0.150 | 0.010 |
| SuperPoint + MINIMA LightGlue (4096 kp), first_accepted, k=16 | 2.591 | 0.348 | 0.500 | 0.400 | 0.423 | 0.275 | 0.051 | 0.261 | 0.342 | 0.360 | 0.352 | 0.125 | 0.000 |
| SuperPoint + LightGlue (2048 kp), max_inliers, k=64 | 2.475 | 0.217 | 0.421 | 0.480 | 0.197 | 0.100 | 0.000 | 0.130 | 0.342 | 0.560 | 0.183 | 0.075 | 0.000 |

### I_heldout

| configuration | mean points | tile lt150 | tile 150-300 | tile 300-500 | tile 500-800 | tile 800-1200 | tile ge1200 | <=1s lt150 | <=1s 150-300 | <=1s 300-500 | <=1s 500-800 | <=1s 800-1200 | <=1s ge1200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SuperPoint + MINIMA LightGlue (2048 kp), first_accepted, k=48 | 2.659 | 0.304 | 0.500 | 0.440 | 0.437 | 0.300 | 0.051 | 0.174 | 0.342 | 0.400 | 0.352 | 0.125 | 0.010 |
| SuperPoint + MINIMA LightGlue (4096 kp), first_accepted, k=48 | 2.638 | 0.348 | 0.500 | 0.400 | 0.423 | 0.275 | 0.051 | 0.261 | 0.342 | 0.360 | 0.352 | 0.125 | 0.000 |
| SuperPoint + LightGlue (2048 kp), max_inliers, k=64 | 2.547 | 0.217 | 0.421 | 0.460 | 0.211 | 0.125 | 0.000 | 0.130 | 0.368 | 0.580 | 0.183 | 0.075 | 0.000 |

## Latency

Per candidate (ms, p50/p90 from the main/timing runs), taken from the I_heldout k=32 row per matcher (first row if absent); matcher ms varies slightly between rows, and render ms depends strongly on k because mosaic tiles are cached in blocks. Per frame matcher ms at k=16/32/64 (I_heldout, p50/p90).

| matcher | matcher p50 | matcher p90 | feat p50 | match p50 | ransac p50 | render p50 | render p90 | per-frame k=16 | k=32 | k=64 |
|---|---|---|---|---|---|---|---|---|---|---|
| XoFTR (640, fp16) | 170.4 | 200.2 | 0.0 | 164.4 | 6.3 | 8.6 | 80.5 | 2816.9 / 3233.8 | 5323.2 / 6114.4 | 8596.2 / 11995.4 |
| SuperPoint + LightGlue (2048 kp) | 69.7 | 103.7 | 28.6 | 40.5 | 0.8 | 8.1 | 70.2 | 1119.1 / 1605.3 | 2118.0 / 3025.7 | 3896.6 / 5672.5 |
| SuperPoint + LightGlue (4096 kp) | 70.2 | 101.7 | 28.6 | 41.1 | 0.7 | 8.5 | 69.1 | 1130.3 / 1548.9 | 2124.3 / 2996.9 | 4005.1 / 5680.9 |
| SuperPoint + MINIMA LightGlue (2048 kp) | 62.3 | 91.1 | 28.5 | 33.6 | 0.5 | 8.5 | 66.8 | 1001.5 / 1390.7 | 1883.7 / 2627.5 | 3455.8 / 4936.4 |
| SuperPoint + MINIMA LightGlue (4096 kp) | 63.5 | 93.0 | 29.3 | 34.7 | 0.4 | 8.1 | 64.9 | 1003.8 / 1433.5 | 1872.4 / 2743.4 | 3552.3 / 5355.9 |

## Dropped matchers

STHN and UASTHN were dropped from the sweep: no inlier gate / they accept distant look-alikes; 6-9x slower than LightGlue. Best row each at I_heldout, k=32 (for reference only).

| matcher | rule | accept | correct tile | false accept | <=1 sigma | mean points | matcher ms p50 |
|---|---|---|---|---|---|---|---|
| STHN (two-stage, no inlier gate) | max_inliers = first_accepted | 1.000 | 0.769 | 0.231 | 0.203 | -8.294 | 409.3 |
| UASTHN (CropTTA uncertainty) | min_unc_reject | 0.331 | 0.275 | 0.056 | 0.141 | 1.950 | 571.2 |

Frozen UASTHN unc_sigma thresholds (inf = no rejection): first_accepted/H_heldout/k=16: 1.055; first_accepted/H_heldout/k=32: 1.222; first_accepted/H_heldout/k=48: 0.773; first_accepted/H_heldout/k=64: 0.787; first_accepted/I_heldout/k=16: 1.628; first_accepted/I_heldout/k=32: 1.685; first_accepted/I_heldout/k=48: 1.115; first_accepted/I_heldout/k=64: 1.115; first_accepted/oracle/k=16: 0.583; first_accepted/oracle/k=32: 0.441; first_accepted/oracle/k=48: 0.480; first_accepted/oracle/k=64: 0.378; min_unc/H_heldout/k=16: 0.873; min_unc/H_heldout/k=32: 1.000; min_unc/H_heldout/k=48: 0.797; min_unc/H_heldout/k=64: 0.772; min_unc/I_heldout/k=16: 0.868; min_unc/I_heldout/k=32: 0.878; min_unc/I_heldout/k=48: 0.881; min_unc/I_heldout/k=64: 0.881; min_unc/oracle/k=16: 0.918; min_unc/oracle/k=32: 0.961; min_unc/oracle/k=48: 0.988; min_unc/oracle/k=64: 0.988.

## Neighbour analysis

Accepted candidates only, per matcher and candidate list (`retrieval` = in the I_heldout or H_heldout list; `oracle` = in the oracle list). `hit` = candidate within half a tile of the true footprint centre; `neighbour` = accepted non-hit within 1.5 tile of the true footprint centre; `far` = accepted beyond 1.5 tile. Fractions are of the group (`<=4s` = err_sigma <= 4, `>8s` = err_sigma > 8).

| matcher | list | hit n | hit <=4s | hit >8s | neighbour n | neighbour <=4s | neighbour >8s | far n | far <=4s | far >8s |
|---|---|---|---|---|---|---|---|---|---|---|
| XoFTR (640, fp16) | retrieval | 79 | 1.000 | 0.000 | 134 | 0.993 | 0.000 | 0 | - | - |
| XoFTR (640, fp16) | oracle | 45 | 1.000 | 0.000 | 11 | 1.000 | 0.000 | 0 | - | - |
| SuperPoint + LightGlue (2048 kp) | retrieval | 130 | 1.000 | 0.000 | 168 | 1.000 | 0.000 | 0 | - | - |
| SuperPoint + LightGlue (2048 kp) | oracle | 88 | 1.000 | 0.000 | 8 | 1.000 | 0.000 | 0 | - | - |
| SuperPoint + LightGlue (4096 kp) | retrieval | 137 | 1.000 | 0.000 | 164 | 1.000 | 0.000 | 0 | - | - |
| SuperPoint + LightGlue (4096 kp) | oracle | 90 | 1.000 | 0.000 | 10 | 1.000 | 0.000 | 0 | - | - |
| SuperPoint + MINIMA LightGlue (2048 kp) | retrieval | 136 | 1.000 | 0.000 | 144 | 1.000 | 0.000 | 0 | - | - |
| SuperPoint + MINIMA LightGlue (2048 kp) | oracle | 104 | 1.000 | 0.000 | 7 | 1.000 | 0.000 | 0 | - | - |
| SuperPoint + MINIMA LightGlue (4096 kp) | retrieval | 130 | 1.000 | 0.000 | 146 | 1.000 | 0.000 | 0 | - | - |
| SuperPoint + MINIMA LightGlue (4096 kp) | oracle | 104 | 1.000 | 0.000 | 8 | 1.000 | 0.000 | 0 | - | - |


## Crop margin

**Setup**
- Tool: `margin_sweep.py`, MINIMA-LG 2048, renderer s4_512, laptop RTX 3050 (deterministic).
- Tuned on the 180 tune frames over 11 settings. Frozen in `frozen/margin_minimalg2048.json`, then the 320 test frames were scored once.
- The full tune tables, the resolution facts and the reading are in [`../fine-retrieval-ablation/RESULTS.md`](../fine-retrieval-ablation/RESULTS.md#crop-margin-tune).

| variant (frozen on tune) | setting | tune points | **test points** | test ≤1σ | test ≤4σ | test >8σ | test answered | ms / cand |
|---|---|---|---|---|---|---|---|---|
| baseline | m0.50 (production) | 2.93 | **2.59** | .20 | .31 | 0 | .31 | 78–93 |
| safe | m0.10_g0.50 | 4.60 | **4.63** | .34 | .57 | 0 | .57 | 40–47 |
| best | m0.05_g0.50 | 4.67 | **4.57** | .34 | .57 | 0 | .57 | 38–45 |

- Test points are the tuning objective: mean over H_heldout@32 and I_heldout@32, rule `first_accepted`.
- Per list at @32: baseline 2.60 / 2.57, safe 4.56 / 4.70, best 4.52 / 4.62 (H / I).

**Test points by altitude group (@32)**

| group | baseline | safe | best |
|---|---|---|---|
| < 300 m | 3.69 | 6.15 | 5.93 |
| 300–800 m | 4.00 | 6.95 | 6.73 |
| 800–1200 m | 2.12 | 3.04 | 2.95 |
| ≥ 1200 m | 0.35 | 1.45 | 1.71 |

**Reading**
- **The gain holds on test:** +2.0 points per frame, and answers within 4σ go from 31 % to 57 %.
- **Still no wrong answers:** >8σ is 0 for all three settings.
- **Frames gained and lost** (I_heldout@32): best gains 87 and loses 5; safe gains 89 and loses 6.
- **Safe vs best:** they are within noise (4.63 vs 4.57). Safe keeps a larger crop, so the nadir falls outside the crop less often. **Recommendation: safe (m0.10_g0.50).**
- **Matching resolution stays at production.** The crop gets smaller; g_m is computed as if the margin were 0.5.
- **Latency:** time per candidate halves.

**Renderer check** (40 tune frames at m0.05_g0.50, exact s0 vs mosaic s4_512, 1,438 candidates):
- 5 accept flips;
- |Δ inliers| median 0, p90 4;
- true-tile |Δ inliers| median 2;
- position difference when both accept: median 0.6 m.

The mosaic renderer doesn't cost accuracy. At this small crop, s0 renders faster (15 vs 20 ms).

**Next:** the root cause of the remaining failures (a thermal ↔ optical matcher issue) is studied in [`../fine-retrieval-ablation/`](../fine-retrieval-ablation/README.md).
