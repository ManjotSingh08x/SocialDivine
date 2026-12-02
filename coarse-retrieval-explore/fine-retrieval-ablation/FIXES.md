# FIXES.md: why fine matching fails and how to fix it

This is the team's working document for fixing the fine stage, the step that turns a coarse "the drone is somewhere in this tile" guess into an exact position.
- It explains the problem from scratch, with the background theory and literature in plain words.
- It gives the measured results with exact numbers and the current baseline configuration, step by step.
- It lays out the proposed configuration as a menu of choices, with the metric that decides each one.
- It ends with the experiments to run next, and their caveats.

Where the numbers come from:
- The ablation run on Colab (L4), 2026-11-28/29.
- The earlier crop-margin study on the laptop.

Raw tables are in [RESULTS.md](RESULTS.md); how to run or resume everything is in [README.md](README.md). All numbers here are measured unless marked *hypothesis* or *to verify*.

---

## Contents

1. [The problem](#1-the-problem)
2. [Background: the techniques, explained plainly](#2-background-the-techniques-explained-plainly)
3. [How we measure](#3-how-we-measure)
4. [The current baseline, step by step](#4-the-current-baseline-step-by-step)
5. [Results: where it fails and why](#5-results-where-it-fails-and-why)
6. [How cropping and resolution work, intuitively](#6-how-cropping-and-resolution-work-intuitively)
7. [Conclusions](#7-conclusions)
8. [The proposed setup: choices per stage](#8-the-proposed-setup-choices-per-stage)
9. [Next experiments, techniques and caveats](#9-next-experiments-techniques-and-caveats)
10. [Glossary](#10-glossary)
11. [References](#11-references)

---

## 1. The problem

**The task.** A drone flies over an area and takes pictures with a downward-looking **thermal camera**. Each picture is a 320 × 256 pixel, 16-bit heat image. We must say where the drone is, using only:
- the frame and its flight metadata (altitude, heading, camera intrinsics);
- a **satellite map**: Cartosat-3 panchromatic, a sharp, black-and-white, visible-light image.

Scoring is per frame, and wrong answers are punished hard (section 3). In the final evaluation **no drone images are provided for training**: whatever we learn has to come from the satellite maps and from public data.

**The pipeline has two stages:**
1. **Coarse retrieval.** The map is cut into tiles of 256 × 256 px. A global image descriptor ranks the tiles by similarity to the drone frame, giving a short list of candidates (top 16 or 32).
2. **Fine matching.** For each candidate, in rank order:
   - cut a satellite crop around it;
   - find matching points between the drone frame and the crop;
   - fit a geometric transform (a homography) and check that it is plausible.

   The first candidate that passes gives the answer.

**What goes wrong.** On most failed frames the fine matcher finds **almost no matches on the true tile**: a median of 0 RANSAC inliers with the production crop. The frame then gets no answer and scores 0.

The coarse stage is *not* the problem. If we hand the fine stage the true tile directly (an "oracle"), the score barely changes (section 5.1).

**The question this work answers:** is the failure in
- the keypoint detector/descriptor (SuperPoint),
- the matcher (LightGlue),
- the geometry step (RANSAC),
- the crop margin, the resolution,
- or the image modality itself (heat vs visible light)?

---

## 2. Background: the techniques, explained plainly

### 2.1 Feature matching in one paragraph

To align two images, most methods work in three steps:
1. **Detect** distinctive points (*keypoints*) in each image: corners, blobs, edge junctions.
2. **Describe** each keypoint with a vector (a *descriptor*, e.g. 256 numbers) summarising the patch around it, so that the same physical spot gives similar vectors in both images.
3. **Match** keypoints whose descriptors agree, then fit a transform with **RANSAC**: repeatedly pick a few matches at random, fit the transform, count how many other matches agree with it (*inliers*), and keep the best.

Two things are measured along the way:
- **Repeatability:** whether the detector fires on the same physical spots in both images.
- **Descriptor precision:** whether a point's nearest descriptor in the other image is its true partner.

If either is near chance, no matcher downstream can recover much.

### 2.2 Sparse keypoint methods

- **SIFT** (Lowe, 2004). A hand-designed detector and descriptor built on histograms of image gradient directions. Robust to rotation and scale within one modality. Across modalities, gradients often flip sign or vanish (a road can be dark in visible light and bright in thermal), so SIFT breaks there.

- **SuperPoint** (DeTone, Malisiewicz, Rabinovich; Magic Leap, CVPRW 2018). A small CNN that outputs keypoints and 256-d descriptors in one pass, one prediction per 8 × 8 pixel cell.
  - It is trained **self-supervised**: first on synthetic shapes, then on real images (MS-COCO, 240 × 320) with *homographic adaptation*. The same image is warped many ways and the network learns to fire consistently.
  - It never sees a second modality. Its invariance is to viewpoint and lighting within visible-light photos.

- **DISK** (Tyszkiewicz, Fua, Trulls; EPFL, NeurIPS 2020). Keypoints and 128-d descriptors learned with **reinforcement learning (policy gradient)**: the network is rewarded for keypoints that end up correctly matched on real image pairs (MegaDepth, outdoor landmarks with 3D ground truth).
  - Produces many, densely spread keypoints.
  - Trained on real matching outcomes rather than synthetic warps.

- **ALIKED** (Zhao et al., IEEE TIM 2023). A lightweight detector-descriptor with a *sparse deformable descriptor head*: the descriptor samples the image at learned, shape-adaptive offsets around each keypoint, not on a fixed square. Fast and accurate on standard benchmarks.

### 2.3 Matchers (given keypoints and descriptors from both images)

- **Mutual nearest neighbour (MNN).** Match A to B if B is A's closest descriptor *and* A is B's closest. An optional *ratio test* keeps a match only if the best is clearly better than the second best. No learning and no context: it shows the raw quality of the descriptors.

- **SuperGlue** (Sarlin et al., Magic Leap/ETH, CVPR 2020). A graph neural network. Keypoints from both images exchange information through self-attention (within an image) and cross-attention (across images). Matches are then solved jointly as an **optimal transport** problem (Sinkhorn iterations), with a "dustbin" for points that have no partner.
  - Uses *context*: a point can be matched because its neighbours match, even if its own descriptor is ambiguous.
  - The released weights are **non-commercial**, so we use it only as a diagnostic.

- **LightGlue** (Lindenberger, Sarlin, Pollefeys; ETH, ICCV 2023). A faster, more accurate successor to SuperGlue, with the same attention idea plus two adaptive tricks:
  - *Adaptive depth*: it stops after fewer layers when it is already confident.
  - *Adaptive width*: it prunes points that clearly have no partner.

  LightGlue is **trained for one specific descriptor**: there are separate weights for SuperPoint, DISK, ALIKED and SIFT. Changing the descriptor invalidates the matcher's weights.

### 2.4 Detector-free (dense and semi-dense) matchers

These skip keypoint detection and match on a grid of image features, which helps on low-texture images.
- **LoFTR / Efficient LoFTR (ELoFTR, CVPR 2024):** transformer feature matching on a coarse grid, then refined to sub-pixel accuracy.
- **RoMa (CVPR 2024):** dense matching built on frozen DINOv2 foundation-model features. Very robust, but heavy.
- **XoFTR** (Tuzcuoğlu et al., CVPRW 2024): a LoFTR-style matcher built for **visible ↔ thermal**, with masked-image-modelling pre-training and pseudo-thermal augmentation. In this study it scored worse than the production matcher (section 5.3).

### 2.5 Cross-modal training: the literature that matters here

All of these attack the same root problem: there are very few labelled cross-modal image pairs.

- **MINIMA** (Ren et al., CVPR 2025): *Modality Invariant Image Matching*.
  - **Idea:** don't design new networks; scale up the training data instead. A *data engine* takes ordinary RGB matching datasets (MegaDepth etc., which come with ground-truth correspondences) and uses **generative image translation** to render each image in other modalities: infrared, depth, event, normal, sketch, paint. The ground truth carries over unchanged, giving the synthetic dataset **MD-syn**. They report 480 M pairs, 196 scenes, 7 modalities.
  - **Matchers fine-tuned on it:** LightGlue, LoFTR, RoMa and XoFTR variants.
  - **Crucial detail for us:** for MINIMA-LG, **SuperPoint is frozen and only LightGlue is fine-tuned**. The supplement justifies this by saying SuperPoint "has been verified to extract matchable features for cross-modal images". Our measurements show that assumption fails for thermal ↔ optical (section 5.2).
  - **Data:** MegaDepth-Syn is published on Hugging Face (Apache-2.0; configs include MegaDepth-Infrared-Full). Its infrared is synthesised from mostly ground-level photos, not top-down aerial imagery.
  - **Production use:** MINIMA-LG is our current production matcher (`minimalg2048`).

- **MatchAnything** (He et al., ZJU, 2025).
  - **Same philosophy as MINIMA, at larger scale and with more sources:** multi-view datasets, unlabelled videos (pseudo ground truth from frame-to-frame continuity), and synthetic cross-modal pairs from pixel-aligned translation networks, including **visible ↔ thermal**.
  - **Models:** ELoFTR and RoMa are trained on this mixture; one set of weights generalises to more than 8 unseen cross-modal tasks.
  - **Weights:** MatchAnything-ELoFTR is released under **Apache-2.0**, with the same architecture and speed as ELoFTR.
  - **Status here:** not yet tested by us.

- **AnyMatch** (Yang et al., 2026, ECCV 2026 per a survey).
  - **Idea:** turns **single-view photos** into multi-view, multi-modal training pairs. It estimates monocular depth, re-projects the scene to a new virtual camera, fills holes with diffusion inpainting, and translates to other modalities.
  - **Data:** the result is the synthetic dataset Any-syn.
  - **Reported results:** LoFTR, EDM and RoMa fine-tuned on Any-syn improve on multi-modal benchmarks.
  - **Relevance:** shows that you can create training pairs from imagery that has no second view. We have exactly that: single satellite scenes.

- **STGL / STHN** (Xiao et al., IROS 2023 / RA-L 2024). The closest prior work to our task: UAV **thermal** geo-localisation against **satellite** maps.
  - **TGM:** a *Thermal Generative Module* that translates satellite crops into thermal-looking images, trained on a limited set of real satellite–thermal pairs. It is used to create much more training data.
  - **STHN:** estimates the homography directly with a deep network, coarse to fine.
  - **Dataset:** they released **Boson-nighttime** (Hugging Face, gated; Bing imagery under Bing print-rights terms). It has 6 night flights over 33 km² with paired satellite/thermal crops, plus about 80k satellite/generated-thermal pairs.
  - **Follow-up:** UASTHN adds uncertainty estimates.

- **MIFNet** (2025). Learns **modality-invariant keypoint descriptors from a single modality**, with no second-modality data. It uses self-supervision against heavily augmented versions of the same images, plus features from a pre-trained foundation model. This is the "no translator" route.

- **XPoint** (2024). Self-supervised multispectral keypoints (visible ↔ IR/NIR/LWIR), but it needs aligned pairs to make pseudo-labels.

- **SAMF** (2026). A structure-aware matcher for UAV thermal → satellite, with directional/low-frequency structure features and a modality-aware affine remapping. It comes with a Thermal-UAV-Paired benchmark. *We have read only the abstract; results unverified.*

### 2.6 Geometry and acceptance

- **Homography:** a 3 × 3 transform that maps one plane to another; it fits nadir views of mostly flat ground well.
- **RANSAC / MAGSAC:** robust fitting. MAGSAC is a modern variant that weights matches by residual instead of using a hard cut.
- **Acceptance gates:** after fitting, we reject transforms that are implausible: too few inliers, wrong scale, too much rotation, the drone's nadir point outside the crop, or too far from the prior.

---

## 3. How we measure

### 3.1 Scoring

Per frame, the error is the ground distance between our estimate and the truth, measured in units of a per-frame tolerance σ:
- σ = hypot(8 m, 3 · max(altitude, 100 m) / focal_px).
- So σ grows with altitude: about 9 m at 290 m altitude, more higher up.

| error | points |
|---|---|
| ≤ 1σ | **+10** |
| ≤ 2σ | **+6** |
| ≤ 4σ | **+3** |
| ≤ 8σ | 0 |
| > 8σ (wrong answer) | **−20** |
| no answer | 0 |

**The objective** is the mean points over all frames. We use the `first_accepted` rule (walk the candidate list in rank order and take the first accepted candidate), with candidate list size k = 32, averaged over the two coarse-retrieval strategies `H_heldout` and `I_heldout`.
- The maximum is 10.
- One wrong answer costs as much as two perfect answers earn.

### 3.2 Protocol: why the numbers can be trusted

- **Frames:** 500 frames (dataset d1), split by the CAEVL protocol into **180 tune** and **320 test** frames. The altitude bands are spread across both.
- **Tune only:** every knob (threshold, setting, margin) is chosen on the 180 tune frames, and the choice is frozen in a JSON file with a sha256 hash (`frozen/`).
- **Test once:** the 320 test frames are scored once per frozen choice. The code refuses to run test without a frozen file.
- **Three variants per arm:**
  - **arm_default** is the arm at its production threshold.
  - **best** is the highest tune score.
  - **safe** is the most conservative choice within 0.15 points of best.
- **References:**
  - `production` is MINIMA-LG at threshold 30.
  - `production_tuned` is MINIMA-LG at its own tuned threshold.
  - **Swap effect = best − production_tuned**, so an arm only gets credit for the swapped component, not for re-tuning.
- **Noise level:** with 320 frames, differences under about 0.3 points are within noise. Section 5.3 reports paired bootstrap confidence intervals.

### 3.3 The stage funnel: locating the failure

**Ground truth.** For the true-tile candidate, we know where each drone pixel should land in the crop, from the metadata ground truth. That lets us check every stage:

| stage | metric | if it is low, the problem is… |
|---|---|---|
| detection | **repeatability @ε px**: share of drone keypoints with a crop keypoint within ε of the true spot, compared with the same number for randomly placed points (*chance*) | the detector doesn't fire on the same spots |
| description | **descriptor-NN precision @ε**: among repeatable points, how often the nearest descriptor is the true partner | descriptors don't recognise the same spot |
| matching | **GT-consistent matches @ε**: matcher output within ε of the truth | the matcher |
| geometry | GT-consistent RANSAC inliers; homography error at the nadir (`h_err`) | RANSAC or the transform model |

**Which tolerance to read.** The metadata ground truth itself is only good to about **5 px** (`h_err` is about 5 px even on accepted frames). So **read the 12 px columns** for match counts. The 3 px numbers under-count correct matches.

### 3.4 Easy pairs: is the code even right?

Easy pairs are image pairs where we know the answer exactly:
- a satellite crop against a randomly warped copy of itself, also with the copy degraded to the drone's 320 px and upsampled the way production does;
- overlapping drone ↔ drone thermal frames;
- satellite 2023 ↔ satellite 2024 of the same place.

---

## 4. The current baseline, step by step

This is what production does today: MINIMA-LG at the 0.5-tile crop. The constants are taken from `fine_match_candidates/fmc_settings.py`, `fine_sweep/fine_matchers.py` and `fine_match_candidates/matchers.py`.

1. **Coarse retrieval.**
   - Tiles are `TILE_PX = 256` map pixels per side, on a multi-level pyramid.
   - A global descriptor ranks tiles, and the top **k = 16 or 32** become candidates.
   - The two retrieval strategies, `H_heldout` and `I_heldout`, give nearly identical results. The true tile is in the top 32 for 95–96% of test frames.
2. **Query preparation.** Read the 16-bit thermal frame, then:
   - undistort it;
   - **percentile-stretch** it to 8 bits;
   - **warp it north-up** using the heading from metadata;
   - resample it to the matching resolution.
3. **Matching resolution.** `g_m = max(query_gsd / MATCH_UPSAMPLE, crop_extent / MATCH_LONG_SIDE)`, with `MATCH_UPSAMPLE = 1.5` and `MATCH_LONG_SIDE = 960`.
   - In words: match at 1.5× finer than the camera's own ground resolution, unless the crop would then exceed 960 px on its long side.
   - In practice the drone frame is **upsampled 1.3–1.5×**, to 403–478 px on its long side.
4. **Satellite crop.** Take the drone frame's footprint on the ground and add `CROP_MARGIN_TILES = 0.5` tile-widths (0.5 × 256 × the tile level's metres per pixel) on every side. Render it at `g_m`.
   - **The crop is always 960 px on its long side**: the cap bites. The median `g_m` is 3.12 m/px.
5. **Features: SuperPoint.**
   - Up to 2,048 keypoints per image, detection threshold 0.0005, fp16, with invalid map pixels masked out.
   - Typical counts: about 390 on the drone frame, **2,048 on the crop** (the cap).
6. **Matching: LightGlue with MINIMA weights.** Adaptive depth and width on, filter threshold 0.1, fp16.
7. **Geometry.** Homography with MAGSAC (`RANSAC_PX = 3.0`, 10,000 iterations, confidence 0.9999).
8. **Acceptance.** A candidate is accepted only if all of these hold:
   - inliers ≥ **30** (XoFTR: 40);
   - homography scale within **0.7–1.4**;
   - |rotation| ≤ **30°**;
   - the projected nadir falls **inside the crop**;
   - the estimate is ≤ **5.5 km** from the prior.

   Each failed check sets a bit in a failure code: 1 inliers, 2 scale, 4 rotation, 8 inside, 16 prior.
9. **Decision.** `first_accepted`: walk candidates in rank order and answer with the first accepted one; if none passes, give no answer (0 points).

**Baseline test score:** **2.62 points**. Only 32% of frames get an answer, and there are 0 wrong answers. The laptop run scored the same test set at 2.59.

**Current choice from the margin study** (laptop, MINIMA-LG):
- the *same* resolution with a tighter crop: **`m0.05_g0.50`** ("best" on tune) or **`m0.10_g0.50`** ("safe");
- **4.66 points** on Colab test at threshold 30, 0 wrong answers;
- **4.95–5.08** with a tuned threshold.

---

## 5. Results: where it fails and why

### 5.1 The headline: points per setup (test, 320 frames, k = 32, first_accepted)

| setup | mean points | +10 | +6 | +3 | 0 (≈ no answer) | −20 |
|---|---|---|---|---|---|---|
| **Baseline**: MINIMA-LG, crop m0.50, thr 30 | **2.62** | 20.3% | 8.3% | 3.1% | 68.3% | 0% |
| **Current choice**: MINIMA-LG, `m0.05_g0.50`, thr 30 | **4.66** | 35.5% | 15.2% | 6.8% | 42.7% | 0% |
| current choice, threshold tuned to 15 | 5.08 | 38.0% | 18.1% | 7.5% | 36.3% | 0.2% |
| SP + SuperGlue, `m0.05_g0.50`, thr 12 | 5.08 | 38.1% | 18.6% | 9.1% | 33.6% | 0.6% |
| ALIKED + LightGlue, m0.50, thr 8 | 5.18 | 39.9% | 15.8% | 8.3% | 36.1% | 0% |
| **DISK + LightGlue**, `m0.05_g0.50`, thr 30 | **5.45** | 40.9% | 18.6% | 8.1% | 32.4% | 0% |

Percentages are the average of `H_heldout` and `I_heldout`.

**Oracle retrieval** (the true tile handed to the fine stage directly) scores 2.43 for the baseline, 4.68 for the current choice and 5.37 for DISK-LG. That is the same as real retrieval, so **coarse retrieval costs essentially nothing**. All remaining loss is in fine matching.

**Where DISK-LG's missing 4.55 points go:**
- **about 3.2 points:** frames with no answer (32% × 10);
- **about 1.3 points:** answers that land at +6 / +3 instead of +10 (imprecise homographies);
- **0 points:** wrong answers.

### 5.2 The stage funnel on the true tile

Tune frames, medians, crop `m0.05_g0.50` unless stated:

| arm | crop kp | matches | GT-consistent @12 | RANSAC inliers | GT-consistent inliers @12 | descriptor-NN precision @6 |
|---|---|---|---|---|---|---|
| MINIMA-LG (production) | 849 | 86 | 55 | 51 | 37 | **0.077** |
| MINIMA-LG at crop m0.50 | 2,048 | **5** | 1 | **0** | 0 | 0.063 |
| SP + MNN (no context) | 849 | 127 | 20 | 19 | 14 | 0.077 |
| SP + SuperGlue | 849 | 83 | 54 | 46 | 34 | 0.077 |
| SP + SuperGlue at crop m0.50 | 2,048 | 39 | 20 | 15 | 11 | 0.063 |
| no upsampling (×1.0) | 694 | 69 | 49 | 44 | 33 | 0.077 |
| both images ~2,048 px ("LightGlue standard") | 2,048 | 141 | **7** | 32 | 2 | **0.012** |
| query polarity inverted | 849 | 82 | 46 | 38 | 22 | 0.019 |
| query CLAHE | 990 | 110 | 72 | 66 | 45 | 0.098 |
| SIFT + LG | – | 176 | 88 | 111 | 74 | – |
| ALIKED + LG | – | 159 | 92 | 112 | 77 | – |
| **DISK + LG** | – | **455** | **232** | **347** | **188** | – |
| XoFTR | – | 423 | 55 | 45 | 36 | – |

**SuperPoint descriptor precision across settings** (the key comparison):

| image pair | descriptor-NN precision @6 px | repeatability @6 px (chance) |
|---|---|---|
| satellite vs warped copy of itself | **0.97** | 0.66 (0.23) |
| same, copy degraded to 320 px and upsampled | 0.93 | 0.80 (0.23) |
| drone thermal ↔ drone thermal | **0.71** | 0.52 (0.32) |
| satellite 2023 ↔ satellite 2024 | 0.49 | 0.56 (0.23) |
| **drone thermal ↔ satellite optical (our task)** | **0.06–0.08** | 0.40 (0.34) |

**What this means:**
- SuperPoint's keypoints repeat only slightly above chance across modalities.
- Its descriptors point at the right partner **7% of the time**: about 10× worse than thermal ↔ thermal.
- **Most of the information is lost before LightGlue sees anything.**
- LightGlue's attention still recovers about 55 correct matches on a small crop, by using context. With 2,048 crop keypoints at m0.50, MINIMA-LG collapses to about 5 matches, while SuperGlue keeps 39.

### 5.3 Every arm on test (once), points at k = 32

| arm | what is swapped | m0.50 default / best | m0.05_g0.50 default / safe / best | swap effect @ m0.05 | wrong (best) |
|---|---|---|---|---|---|
| A0 | production MINIMA-LG | 2.62 / 2.96 | 4.66 / 5.08 / 4.95 | 0 | 0.9% |
| T1 | LG → mutual NN | 1.61 / 4.31 | 2.23 / 4.68 / 4.68 | −0.26 | 0 |
| T2 | LG → SuperGlue | 3.28 / 4.46 | 4.45 / 5.08 / 5.08 | +0.13 | 0.6% |
| T2b | MINIMA → official SP-LG weights | 2.46 / 3.61 | 4.12 / 4.66 / 4.93 | −0.02 | 0.5% |
| T2b | LG adaptive depth/width off | 3.09 / 3.39 | 4.71 / 5.18 / 5.07 | +0.12 | 1.2% |
| T2b | LG filter threshold 0.1 → 0.01 | 2.66 / 3.37 | 4.65 / 4.95 / 4.84 | −0.11 | 2.0% |
| T2b | fp32 instead of fp16 | 2.63 / 3.05 | 4.64 / 4.98 / 4.89 | −0.06 | 1.1% |
| T5 | RANSAC 6 / 10 px | 2.80 / 3.06 | 4.90 / 4.93 / 4.99 | +0.04 | 0.9% |
| T5 | plain RANSAC / 4-DoF affine | 2.59 / 3.11 | 4.59 / 4.91 / 5.02 | +0.07 | 0.6% |
| T6 | query upsample 1.0 / 0.75 / ~2048 px | 2.45 / 2.97 | 4.51 / 5.07 / **5.20** | +0.25 | 0 |
| T7 | SP → SIFT (+LG) | 1.34 / 1.68 | 4.73 / 4.73 / 4.78 | −0.17 | 0.3% |
| T7 | SP → ALIKED (+LG) | **4.35 / 5.18** | 4.96 / 5.15 / 5.08 | +0.13 | 1.1% |
| **T7** | **SP → DISK (+LG)** | 4.31 / 4.75 | **5.45** / 5.40 / **5.45** | **+0.51** | **0** |
| T8 | detector-free XoFTR | 2.07 / 2.24 | 3.81 / 3.81 / 3.80 | −1.15 | 0.5% |
| T9 | query inverted / CLAHE | 1.38 / 3.06 | 4.11 / 4.77 / 4.91 | −0.04 | 0 |

**Paired bootstrap** against `production_tuned` at `m0.05_g0.50` (4,000 resamples, 320 frames):

| arm | Δ points | 95% CI | frames gained / lost |
|---|---|---|---|
| **DISK-LG best (thr 30)** | **+0.51** | **[+0.12, +0.89]** | 48 / 26 |
| no upsampling (T6) | +0.25 | [−0.02, +0.55] | 22 / 17 |
| LG non-adaptive, safe | +0.24 | [+0.02, +0.47] | 23 / 13 |
| ALIKED-LG at m0.50 | +0.23 | [−0.18, +0.67] | 45 / 41 |
| SuperGlue | +0.13 | [−0.25, +0.52] | 38 / 29 |
| mutual NN | −0.26 | [−0.65, +0.14] | 34 / 51 |
| XoFTR | −1.15 | [−1.67, −0.62] | 36 / 90 |

### 5.4 By altitude: the biggest remaining pot

Test, k = 32:

| altitude | test frames | baseline pts (answered) | current choice pts (answered) | DISK-LG pts (answered) | DISK true-tile inliers (median) |
|---|---|---|---|---|---|
| < 300 m | 61 | 3.69 (45%) | 6.00 (76%) | 5.44 (71%) | 305 |
| 300–800 m | 121 | 4.10 (46%) | 6.86 (80%) | **8.37 (96%)** | 503 |
| 800–1,200 m | 40 | 2.10 (32%) | 2.98 (46%) | 4.00 (61%) | 158 |
| **≥ 1,200 m** | **98** | 0.35 (5%) | 1.79 (22%) | **2.45 (34%)** | **6.5** |

- **300–800 m is nearly solved** with DISK.
- **The ≥ 1,200 m frames (31% of test) are the biggest pot.** Even DISK finds a median of 6.5 inliers on the true tile there. Raising that group from 2.5 to 6 points would add about **+1.1 points overall**.
- DISK is slightly worse than MINIMA-LG below 300 m (5.44 vs 6.00, small n). That's worth checking before replacing MINIMA-LG outright.

### 5.5 The margin studies

**Laptop, MINIMA-LG, 180 tune frames** (points, true-tile accepted):

| crop | points | true tile accepted | true-tile inliers (median) | ms / candidate |
|---|---|---|---|---|
| m0.50 (baseline) | 2.93 | 32% | 0 | 74 |
| m0.10 (sharper) | 3.88 | 47% | 21 | 60 |
| m0.05 (sharper) | 3.93 | 48% | 27.5 | 54 |
| **m0.05_g0.50** | **4.67** | **58%** | 46 | **34** |
| m0.10_g0.50 | 4.60 | 58% | 45.5 | 37 |
| m0.20_g0.50 | 4.48 | 55% | 42.5 | 45 |
| m0.50_g0.10 (baseline crop, drawn sharper) | **0.77** | 9% | 0 | 125 |

**Laptop test (once):** baseline 2.59 → `m0.10_g0.50` 4.63 / `m0.05_g0.50` 4.57, with 0 wrong answers.

**Colab regrid for DISK-LG and ALIKED-LG** (tune only, 11 crops; *not yet run on test*):

| extractor | best crops on tune | m0.05_g0.50 | m0.50 |
|---|---|---|---|
| DISK + LG | **m0.20_g0.50 (5.48)**, m0.10_g0.50 (5.35) | 5.26 | 4.22 |
| ALIKED + LG | **m0.15 (5.40)**, m0.10 (5.34) | 4.88 | 4.51 |

Both prefer a slightly larger crop than MINIMA-LG (0.15–0.20 tiles vs 0.05). Their stronger descriptors tolerate more distractors, and a bigger crop reduces the risk that the drone's nadir falls outside the crop.

### 5.6 Things that are *not* the problem (measured)

- **The code and ground-truth maths are fine.** Self-warp pairs give 330–350 inliers and land within 0.1 px, for every matcher.
- **Low resolution alone is fine.** A satellite crop degraded to 320 px and upsampled still gives about 200 inliers.
- **Thermal imagery alone is fine.** Drone ↔ drone gives about 60 inliers, and 76–80% of pairs reach 30 inliers.
- **Temporal change is fine.** Satellite 2023 ↔ 2024 gives about 750 inliers.
- **RANSAC is not the cause.** Threshold 3/6/10 px and RANSAC/MAGSAC/affine all score within ±0.1 points. A larger threshold gives more inliers, but the same answers.
- **Colab vs laptop parity holds.** 0 acceptance flips over 173 candidates, and inliers differ by at most 4.

---

## 6. How cropping and resolution work, intuitively

**Reading a crop name like `m0.20_g0.50`:**
- **`m0.20` (how much map we cut).** Start with the patch of ground the drone frame should cover. Add a border of **0.2 tile-widths on each side**. A tile is 256 map pixels, so the border is 0.2 × 256 × (metres per pixel of that tile level). Production uses 0.5, so 0.2 is a tighter cut. The border is there because the coarse candidate is only roughly right.
- **`g0.50` (how sharp we draw it).** Render that crop at the **same metres-per-pixel the 0.5-tile crop would use** (median about 3.1 m/px), *not* sharper.
- **Why this matters.** A plain `m0.20` crop is smaller, so under the 960 px cap it would automatically be drawn *sharper* (more pixels per metre). The `_g0.50` suffix separates the two effects: less map, same sharpness. The `_g0.50` versions always win, so **the gain comes from less map, not more pixels.**

**Why "sharper" hurts.**
- The drone frame is a **320 × 256 heat image**: soft, low detail. Production blows it up 1.5×. That adds pixels but no information, so edges become wide, soft ramps, and the detector fires on smeared blobs at slightly wrong places.
- Meanwhile a sharper satellite crop shows detail the heat image simply doesn't have: car-sized texture, roof edges, field furrows. The two images now "describe" different things at each point.
- The measured extreme: drawing both at the "standard" ~2,048 px drops SuperPoint's descriptor precision from 7.7% to **1.2%**, and correct matches from 55 to 7.
- **Rule of thumb:** match at the scale where the *heat image* is natively sharp. Leave the drone frame at about 1× (not upsampled), and draw the satellite at about the same metres per pixel. Measured: upsample 1.0 gives +0.25 points (borderline significant).

**Why "more map" hurts.**
- The matcher must find the drone frame's ~390 keypoints among the crop's keypoints. At m0.50 the crop hits the 2,048-keypoint cap; at m0.05 it has about 850.
- More crop keypoints means more distractors that look alike: with 7% descriptor precision, almost everything looks alike.
- LightGlue's attention gets swamped, and MINIMA-LG's output drops to about 5 matches.
- Fewer distractors let its context reasoning work. That is why the tight crop roughly doubles the score.

**The trade-off.** A crop that is too tight cuts off the true position when the coarse candidate is off-centre. The "nadir outside crop" rejection rises to 3% at m0.05_g0.50. That is why the "safe" choice is m0.10_g0.50, and why DISK, which tolerates distractors better, prefers 0.2.

**About the "256 × 256" question.** We **never match at 256 × 256**. `TILE_PX = 256` is only the coarse map-tile size. The fine stage matches a 960 px crop (production), or a smaller crop at the same metres per pixel, against a drone frame of 400–480 px.

---

## 7. Conclusions

1. **The root cause is the descriptor across the thermal ↔ optical gap, not LightGlue, RANSAC or the code.** SuperPoint's descriptor-NN precision is **0.07** on our pairs, against 0.71 for thermal ↔ thermal. The modality gap destroys most of the information at the feature level.
2. **MINIMA's assumption fails for our case.** MINIMA kept SuperPoint frozen and fine-tuned only LightGlue. The funnel confirms our SuperPoint outputs are identical under MINIMA and the official weights. All of MINIMA's cross-modal training went into the matcher, which can only partly compensate.
3. **LightGlue helps on a small crop and fails on a big one.**
   - On a small crop it *helps*: plain MNN loses 0.26, SuperGlue ties.
   - On the 960 px production crop, MINIMA-LG collapses (5 matches), while SuperGlue (+1.5), ALIKED-LG (+2.2) and DISK-LG (+1.8) do not.
   - Both the tight crop and a better descriptor remove that collapse.
4. **A better off-the-shelf descriptor is the only change that clearly wins.** **DISK + LightGlue: +0.51 points** on test (CI +0.12 to +0.89), with 0 wrong answers, at the default 30-inlier threshold, and about 5× more correct true-tile inliers (188 vs 37). No training was involved.
5. **Matching sharper is harmful. Leave the drone frame at its native scale** (+0.25, borderline), and never use the "standard" ~1,024–2,048 px.
6. **Not causes (each about ±0.1 points or worse):** RANSAC settings, fp16/fp32, the LG filter threshold, query preprocessing (inverting hurts; CLAHE adds inliers but no points) and MINIMA vs official weights at the tight crop.
7. **XoFTR (dense, built for visible ↔ thermal) is clearly worse** (−1.15). "Dense" or "thermal-trained" alone is not the fix; the domain and scale of the training data matter.
8. **Coarse retrieval is not limiting:** oracle ≈ real retrieval.
9. **Remaining loss, ranked:**
   - frames with no answer, concentrated at **≥ 1,200 m**: about 3.2 points;
   - imprecise answers (+6 / +3 instead of +10): about 1.3 points.
10. **Lowering the inlier threshold is a trap.** Thresholds of 8–15 recover answers but bring 0.5–2% wrong answers (−20 each). A better descriptor (DISK) gets more answers at threshold 30 with 0 wrong.

---

## 8. The proposed setup: choices per stage

**How to read this section.** Each line lists the options as `[option A / option B / …]`, the **deciding metric**, the evidence so far, and the current pick.
- Choices are made on the 180 tune frames, frozen, and confirmed on test once.
- **Bold** marks the current recommendation.
- "→ to test" means it hasn't been measured yet.

### 8.1 Pipeline stages

1. **Coarse retrieval:** `[H_heldout / I_heldout] @ [16 / 32]`.
   - *Metric:* truth-in-list rate and the oracle gap.
   - *Evidence:* oracle ≈ real retrieval; truth in the top 32 for 95–96% of frames; H and I within 0.1 points.
   - *Pick:* **keep as is (k = 32)**. Not a priority.

2. **Query preprocessing:** `[percentile stretch / CLAHE / polarity inverted / histogram-matched to crop]`.
   - *Metric:* test points, plus descriptor-NN precision.
   - *Evidence:* inverted −; CLAHE raises inliers (45 vs 37 GT-consistent) but not points (−0.04). Histogram matching not tested.
   - *Pick:* **percentile stretch**. Revisit CLAHE once the descriptor is retrained, since a trained descriptor may use the extra contrast.

3. **Query scale (upsampling):** `[×1.5 (production) / ×1.0 / ×0.75 / altitude-dependent]`.
   - *Metric:* test points, plus GT-consistent matches @12.
   - *Evidence:* ×1.0 gives +0.25 [−0.02, +0.55]; ×0.75 loses matches; "standard ~2,048 px" collapses.
   - *Pick:* **×1.0** → to test together with DISK.

4. **Crop margin (how much map):** `[m0.50 / m0.20_g0.50 / m0.15 / m0.10_g0.50 / m0.05_g0.50 / altitude-dependent]`.
   - *Metric:* tune points per extractor (regrid), with the "nadir outside crop" rejection rate as a guard.
   - *Evidence:* MINIMA-LG best m0.05_g0.50 / safe m0.10_g0.50; DISK-LG best **m0.20_g0.50** (5.48 tune); ALIKED-LG best m0.15 (5.40 tune). A per-altitude schedule didn't help MINIMA-LG (4.678 vs 4.672).
   - *Pick:* **choose per extractor from the regrid**: DISK → m0.20_g0.50 or m0.10_g0.50, → to test.

5. **Crop sharpness (`g`):** `[g0.50 (hold the baseline metres per pixel) / native g (sharper) / g matched to the drone frame's native ground resolution]`.
   - *Metric:* tune points.
   - *Evidence:* g0.50 always beats native-sharp; m0.50_g0.10 collapses to 0.77.
   - *Pick:* **g0.50**. A crop drawn at the drone's native ground resolution (with ×1.0 query) is the principled variant, → to test.

6. **Keypoint extractor:** `[SuperPoint (frozen) / DISK / ALIKED / SIFT / SuperPoint fine-tuned on <cross-modal data> / DISK fine-tuned on <cross-modal data>] × max keypoints [2,048 / 4,096]`.
   - *Metric:* **descriptor-NN precision @6 px on the true tile (tune)** as the fast gate, then GT-consistent inliers @12, then test points.
   - *Evidence:* DISK +0.51 (significant), ALIKED about +0.2, SIFT −; SuperPoint precision 0.07.
   - *Pick:* **DISK** now. **DISK fine-tuned on satellite → synthetic-thermal pairs** next (section 9).

7. **Keypoint matcher:** `[LightGlue (official weights for the chosen extractor) / LightGlue (MINIMA weights; SuperPoint only) / LightGlue retrained on <cross-modal data> for the new descriptor / SuperGlue (diagnostic only, non-commercial) / MNN + ratio test]`, with LightGlue options adaptive `[on / off]` and filter threshold `[0.1 / 0.01]`.
   - *Metric:* GT-consistent matches @12, then test points.
   - *Evidence:* LightGlue beats MNN; SuperGlue ties; adaptive off gives +0.24 [+0.02, +0.47]; filter 0.01 −.
   - *Pick:* **official DISK-LightGlue, adaptive off** → to test. **Retrained LightGlue after any descriptor fine-tune** (required, because LightGlue weights are tied to a descriptor).

8. **Detector-free alternative:** `[none / MatchAnything-ELoFTR / MINIMA-RoMa / MINIMA-LoFTR / XoFTR]`.
   - *Metric:* test points plus **Jetson latency at 15 W**.
   - *Evidence:* XoFTR −1.15; the rest not tested.
   - *Pick:* → to test **MatchAnything-ELoFTR** first (Apache-2.0, trained with visible ↔ thermal synthesis, same speed as ELoFTR).

9. **Geometry:** `[MAGSAC 3 px / 6 px / 10 px / plain RANSAC / 4-DoF affine]`.
   - *Metric:* test points.
   - *Evidence:* all within ±0.1.
   - *Pick:* **MAGSAC 3 px** (no change).

10. **Acceptance threshold:** `[30 (production) / tuned per matcher (8–25) / 60]`, with the gates scale 0.7–1.4, |rot| ≤ 30°, nadir inside, ≤ 5.5 km.
    - *Metric:* test points **and wrong-answer rate (> 8σ) ≤ 0.5%**.
    - *Evidence:* DISK at 30 has 0 wrong; MINIMA-LG at 12–15 has 0.2–0.9% wrong; filter-0.01 tuned has 2%.
    - *Pick:* **30 for DISK**. Never pick a threshold whose wrong rate exceeds about 0.5%.

11. **Candidate rule:** `[first_accepted / max_inliers]`.
    - *Metric:* test points.
    - *Pick:* **first_accepted** (the objective everything was tuned on). max_inliers is also stored in every test CSV, but hasn't been compared systematically yet.

12. **Refinement pass (new):** `[none / re-match once on a tight crop centred on the accepted estimate, at the drone's native ground resolution]`.
    - *Metric:* the share of +10 among answered frames.
    - *Evidence:* about 27% of frames land at +6 / +3, worth up to about +0.7 points.
    - *Pick:* → to build.

13. **Fallback chain (new):** `[single extractor / DISK → ALIKED when nothing is accepted]`.
    - *Metric:* test points, wrong rate and latency.
    - *Evidence:* ALIKED gains 45 and loses 41 frames vs production, so it is partly complementary.
    - *Pick:* → to test, under the latency budget.

### 8.2 The recommended next production candidate (to freeze on tune, then test once)

**DISK (≤ 2,048 kp) + official DISK-LightGlue (adaptive off) · query ×1.0 · crop margin from the 9.1.1 sweep (expected 0.10–0.20; at ×1.5 DISK preferred m0.20_g0.50) · MAGSAC 3 px · inliers ≥ 30 · first_accepted, k = 32**

- Expected around 5.5 points on test, up from 4.66 for the current choice and 2.62 for the baseline.
- Must pass a Jetson latency check: 87 ms per candidate on the L4 vs 51 ms for MINIMA-LG.

---

## 9. Next experiments, techniques and caveats

### 9.1 Do first: cheap, no training (hours each on Colab, same harness)

1. **Freeze the DISK-LG production candidate: query ×1.0, then sweep the margin.** Details in 9.1.1 below.
   - **Run:** fix the query at ×1.0, tune DISK-LG's own settings at one margin, then sweep the crop margin with those settings, on the 180 tune frames.
   - **Then:** pick safe/best margin per the rule below, freeze, test once, Jetson smoke test.
   - **Why:** each piece is individually positive, but the pieces interact (a sharper or bigger crop changes keypoint density), so they must be tuned together. This is the fastest route to about +0.8 over the current choice.

2. **Add the cross-modal pre-trained matchers as arms:** MatchAnything-ELoFTR, MINIMA-RoMa, MINIMA-LoFTR.
   - **Why:** they were trained with visible ↔ thermal synthesis at a much larger scale than XoFTR, and ELoFTR is fast. XoFTR's failure shows "thermal-trained" isn't enough on its own, so this needs measuring, not assuming.
   - **Caveats:** RoMa is likely too slow for the Jetson. Check licences before shipping.

3. **High-altitude study (≥ 1,200 m, 31% of test, 2.45 points with DISK).**
   - **Already ruled out: the 960 px cap and the matching resolution.** From the MINIMA-LG margin sweep (tune, 52 frames in this band):
     - the cap never binds at margins ≤ 0.15 in any band (it binds for 14–21% of frames at m0.20 and all frames at m0.50), so raising or removing it changes nothing at the margins we use;
     - where it does bind, removing it draws the crop *sharper*, which is worse in every band;
     - g_m here is already at its floor, about 5 m/px (drone native about 7.5 m/px). Coarser helps slightly (`_g0.50`: 1.35–1.68 vs 0.73–1.33 native), but going all the way to the drone's GSD (×1.0) did not (test: 1.68 vs 1.79);
     - true-tile inliers are 0 (median) at every margin for MINIMA-LG and 6.5 for DISK. **The limit is the descriptor, not g_m.**
   - **Still open (hypotheses, unverified):** thermal contrast fades with altitude; the scale gate rejects borderline fits.
   - **Then try:** read the ≥ 1,200 m curve of the 9.1.1 chart; an extra coarsening factor for this band only (e.g. g_m = 1.25 × drone GSD) if that curve suggests it; a looser scale gate checked against the wrong-answer rate. The trained descriptor (9.2) is the main hope here.
   - **Why:** lifting this group from 2.5 to 6 points is worth about **+1.1 overall**, the largest single pot.

4. **Refinement pass.**
   - **Run:** after a candidate is accepted, render a tight crop (e.g. m0.05) centred on the estimate, at the drone's native ground resolution, and match again.
   - **Measure:** the shift of +6 / +3 answers to +10.
   - **Why:** imprecise answers cost about 1.3 points, and a second pass only runs once per answered frame, so it costs little latency.

5. **Fallback chain DISK → ALIKED.**
   - **Run:** only when DISK accepts nothing.
   - **Measure:** points, wrong rate and the latency budget (`DEADLINE_S = 24 s`).

### 9.1.1 The DISK-LG sweep: query ×1.0, then the crop margin

**Why ×1.0.** Matching ground resolution is `g_m = max(drone GSD / MATCH_UPSAMPLE, crop extent / 960)`.
- With `MATCH_UPSAMPLE = 1.0`, both images are drawn at the drone's own metres per pixel: the drone frame is not blown up, and the satellite shows no detail the thermal frame can't. This is the "principled variant" of section 8.1 item 5.
- The 960 px term is only a latency/memory cap, not an accuracy requirement. At margins ≤ 0.15 it never binds (measured on the MINIMA-LG sweep), so in practice `g_m = drone GSD`.
- Use the **plain margin configs** (`m0.05`, `m0.10`, …), not the `_g0.50` ones. With ×1.0 a `_g0.50` config computes g_m from the margin-0.5 crop and can end up coarser than the drone wherever the cap binds, which is a different experiment.

**What the margin trades.**
- Crop in pixels ≈ drone frame + a ring of `2 × margin × 256 × (tile m/px ÷ drone m/px)` pixels.
- Too small: the true position falls outside the crop when the coarse candidate is off-centre (the "nadir outside crop" rejection was 3% at m0.05).
- Too big: more look-alike keypoints in the crop. MINIMA-LG collapses at m0.50; DISK tolerates more, which is why it preferred 0.15–0.20 at ×1.5.
- ×1.0 puts fewer pixels (fewer keypoints) into the same ground area, so DISK's best margin may shift slightly larger than at ×1.5. That is why the margin is swept again rather than carried over.

**Step 0: code (small).**
1. New arm in `ablate.py` `ARMS` (plus its `ARM_DOCS` entry), next to `T7_disk`:
   ```python
   "T10_disk_up1": ("lg_disk", [St(ov={"match_upsample": 1.0}),                                   # s0 default
                                St(ov={"match_upsample": 1.0}, kw={"max_kp": 1024}),              # s1 latency
                                St(ov={"match_upsample": 1.0}, kw={"max_kp": 4096}),              # s2 more kp
                                St(ov={"match_upsample": 1.0}, kw={"depth_confidence": -1,
                                                                   "width_confidence": -1})],     # s3 adaptive off
                    "DISK-LG at query x1.0 (g_m = drone GSD); keypoint cap / LG adaptive variants"),
   ```
2. `LightGlue adaptive off` for DISK needs a pass-through: `matchers_extra.LGPkg` builds `LightGlue(features=...)` with defaults. Add `depth_confidence` / `width_confidence` arguments and pass them to `LightGlue(...)`. The `adaptive` / `max_kp` *overrides* can't be used: `live.override_patches` rejects them for non-SuperPoint matchers; `max_kp` already works through `kw`.
3. Optional: add `0.25` to `MARGINS` in `fine_sweep/margin_sweep.py` (about where a correct-tile candidate's full footprint is always inside the crop). `regrid()` loops over every config, so future regrids get slightly longer.

**Step 1: DISK-LG settings at one margin (tune).**
```bash
python ablate.py run    --split tune --arms T10_disk_up1 --margins m0.10
python ablate.py select --arm T10_disk_up1 --margin m0.10
```
- Freeze the setting (keypoint cap, adaptive) from `best`/`safe`. Prefer s1 (1,024 kp) if it is within the safe tolerance, for the Jetson.
- About 1 h on the L4 (4 settings × 180 frames; DISK is about 92 ms per candidate at a small crop).

**Step 2: margin sweep with the frozen setting (tune).** With `S` = the setting index frozen in Step 1 (`select` needs s0 at every margin, and s0 doubles as the reference, so it is always included):
```bash
python ablate.py run --split tune --arms T10_disk_up1 --settings 0,S --margins m0.05,m0.10,m0.15,m0.20,m0.30
for m in m0.05 m0.15 m0.20 m0.30; do python ablate.py select --arm T10_disk_up1 --margin $m; done   # m0.10 selected in Step 1
python ablate.py report --split tune
python plot_margin_bands.py --arm T10_disk_up1 --split tune --setting S --thr 30 --out results/margin_bands_disk_up1_tune.png
```
(The m0.10 runs from Step 1 are reused from the resumable cache.)
- About 1–1.5 h. Resumable.
- `plot_margin_bands.py` draws mean points vs margin, one curve per altitude band plus all frames, with ±1 standard error shading, and writes the numbers to a CSV next to the PNG. The same chart for the existing MINIMA-LG ×1.5 sweep is `results/margin_bands_minimalg2048_tune.png` (made with `--csv ../fine_sweep/results/margin/tune_minimalg2048_frames.csv`); the DISK ×1.5 regrid can be drawn with `--arm T7_disk` once its caches are synced from Drive. Compare per band, especially ≥ 1,200 m.

**Selection rule (decided before looking at the numbers).**
- **best:** highest tune points over the margins (each at its own tune-selected threshold).
- **safe:** the largest margin within `SAFE_TOL` (0.15 points) of best.
- **Guards (all must hold):**
  - "nadir outside crop" ≤ about 2% (`truth_fail_inside` in the frame tables);
  - wrong answers (> 8σ) ≤ 0.5%;
  - `t_ms_per_cand` logged for every margin, for the Jetson budget.
- No per-altitude margin schedule unless it beats the single global margin by ≥ 0.10 points in 5-fold CV on tune (the rule used for MINIMA-LG, where the schedule did not pass).

**Step 3: test once, then the device.**
- `python ablate.py test --arm T10_disk_up1 --margin <chosen>`. Caveat: `test` needs A0 frozen at the same margin (A0 is only selected at `m0.50` and `m0.05_g0.50`). Either run and select A0 on tune at the chosen margin first (~30 min), or skip the A0 reference and run a paired bootstrap directly against `results/test_T7_disk_m0.05_g0.50_frames.csv` (DISK ×1.5, 5.45 points). That needs a small script.
- **Report:** test points with the paired-bootstrap CI against DISK ×1.5 and against production; the per-band table; wrong rate.
- **Jetson smoke run** at 15 W with the frozen margin and keypoint cap: ms per candidate and per frame against `DEADLINE_S`. Say what was and wasn't run on the device.

**Out of scope here.** Training DISK + LightGlue on synthetic thermal pairs (9.2) is a separate workstream. When trained weights arrive, rerun Steps 1–2 with them: the best margin depends on how well the descriptor rejects distractors.

### 9.2 Do next: training a cross-modal descriptor without competition drone images

The goal is to raise descriptor-NN precision on thermal ↔ optical from **0.07** toward the 0.5–0.7 seen within one modality.

**Ordered plan:**

1. **Train the descriptor, then LightGlue, in that order.** LightGlue is trained for one specific descriptor space, so changing the descriptors breaks the current LightGlue weights.
   - **Stage 1:** fine-tune the descriptor head with a **contrastive / descriptor loss** on cross-modal pairs. InfoNCE or a triplet loss over GT correspondences, with hard negatives drawn from the same crop, works well. Keep the detector mostly frozen, or add a repeatability loss so keypoints still land on the same spots.
   - **Stage 2:** retrain LightGlue on the new descriptors, starting from the official weights for that extractor.
   - This is exactly where MINIMA went wrong for us: it did only stage 2, on a frozen SuperPoint.

2. **Prefer DISK as the base over SuperPoint.**
   - Untrained, DISK + LightGlue already beats MINIMA-LG by +0.51, with about 5× more correct inliers.
   - Fine-tuning starts from a better point, and DISK was trained on real matching outcomes.
   - Run SuperPoint as a control arm, so we learn whether the base matters after fine-tuning.

3. **Build the training pairs from our own Cartosat scenes, not MINIMA's data.**
   - **Why not MINIMA's data:** MD-syn's infrared is synthesised from mostly ground-level photos (MegaDepth), not top-down aerial imagery, so its domain differs from ours. It is still usable as extra data, and it is downloadable as MegaDepth-Syn (Apache-2.0).
   - **The recipe:** take a satellite crop, apply a random homography (rotation ±30°, scale 0.7–1.4, mild perspective), and make one side thermal-looking. The ground truth comes free from the warp, so **no drone images are needed**. Two ways to make the thermal-looking side:
     - **(a) A translator, as in STGL's TGM.** Train a satellite → thermal image-to-image network on public paired satellite–thermal UAV data, e.g. **Boson-nighttime** (gated on Hugging Face; Bing imagery under print-rights terms; *check the licence and the competition's external-data rules first*). Alternatively train an unpaired CycleGAN on public aerial thermal imagery.
     - **(b) No translator: heavy intensity augmentation** (MIFNet route): random polarity flips, random non-linear brightness curves, local contrast inversion, downsampling to 320 px then blur, thermal-like noise and vignetting, banding. Cheaper and weaker, but needs no external data at all.
   - **Degrade the thermal side to match deployment:** 320 × 256, then rescale to the matching ground resolution.
   - **Sweeps:**
     - translator `[TGM-style paired / CycleGAN unpaired / augmentation only]`;
     - base `[DISK / SuperPoint]`;
     - frozen detector `[yes / repeatability loss]`;
     - extra data `[ours only / + MegaDepth-Syn infrared]`.

4. **Measure with the funnel before any full run.**
   - **The gate:** descriptor-NN precision on the 180 tune frames' true tiles (now 0.07 for SuperPoint; DISK's value should be computed first as its baseline).
   - If fine-tuning doesn't raise it substantially, retraining LightGlue won't help either, so stop there.
   - Only after the gate passes: full points protocol on tune → freeze → test once.

5. **Keep the evaluation honest.**
   - The 500 drone frames are **validation and test only, never training data**. Not even the tune frames should be used for training: the final evaluation has no drone images, so a model fit on d1 would overstate what we get there.
   - If the team later decides to use d1 for training, it must move to a separate split and the test numbers must be re-baselined.

### 9.3 Caveats to keep in mind

- **Noise:** with 320 test frames, differences under about 0.3 points are within noise. Use the paired bootstrap (section 5.3) before claiming a win. "best" on tune sometimes scores below "safe" on test (selection noise), so prefer safe when they are close.
- **Test once:** never iterate on the 320 test frames. Every new idea is tuned on the 180 tune frames, frozen, then tested once.
- **Wrong answers cost −20:** any change that raises answers by lowering thresholds must report the > 8σ rate. Keep it ≤ 0.5%.
- **Ground-truth noise:** the metadata GT is good to about 5 px at matching resolution. Use the 12 px funnel columns, and don't chase sub-5 px precision in the funnel.
- **Latency and the Jetson:** the device runs at 15 W, with no `jetson_clocks`. DISK and ALIKED need TensorRT/ONNX export checks; ALIKED's deformable convolutions may not export cleanly. MatchAnything-ELoFTR has ELoFTR's cost. RoMa is likely too heavy.
- **Licences:**
  - SuperGlue weights: non-commercial, diagnostic only.
  - MatchAnything-ELoFTR: Apache-2.0.
  - MegaDepth-Syn: Apache-2.0.
  - Boson-nighttime: gated, Bing terms.
  - DISK and ALIKED: *licences to verify* before shipping.
- **Competition rules on external data and pre-trained weights:** confirm that public datasets and pre-trained weights are allowed before investing in training on them.
- **Below 300 m,** DISK scored slightly below MINIMA-LG (5.44 vs 6.00, 61 frames). Check per band before switching outright; a band-dependent extractor is an option.
- **Domain of synthetic thermal:** night-time Boson data and Cartosat daytime optical differ in sensor, season and time of day from our drone. Use heavy augmentation in addition to the translator, and judge only by our tune funnel.

### 9.4 What I would do next, in order

1. Freeze and test the **DISK-LG production candidate** (9.1 item 1, sweep in 9.1.1) and check its **Jetson latency**. This is the highest gain for the least risk.
2. In parallel on Colab: add **MatchAnything-ELoFTR** as an arm, and run the **high-altitude diagnosis**.
3. Build the **refinement pass**, the cheapest route to more +10s.
4. Start the **training track**:
   - augmentation-only DISK descriptor fine-tune on our Cartosat scenes (no external data, fast to set up), gated by the funnel's descriptor-NN precision;
   - then the translator-based version if the rules allow Boson-nighttime;
   - then retrain LightGlue on the new descriptor.
5. Re-run the margin regrid for whichever extractor wins, since the best crop depends on descriptor quality.

---

## 10. Glossary

- **GSD / metres per pixel:** the ground distance covered by one image pixel. Smaller means sharper.
- **Footprint:** the patch of ground the drone frame covers.
- **Nadir:** the ground point directly below the drone.
- **Tile:** a 256 × 256 px piece of the satellite map, the unit of coarse retrieval.
- **Candidate:** a tile the coarse stage proposes. k is how many are tried.
- **Inlier:** a match consistent with the fitted homography (within 3 px).
- **σ (sigma):** the per-frame error tolerance used for scoring; it grows with altitude.
- **Repeatability:** whether the detector fires on the same physical spots in both images.
- **Descriptor-NN precision:** how often a point's nearest descriptor in the other image is its true partner.
- **Oracle:** an experiment that is given the truth for one stage (here, the true tile) to measure the ceiling of the stages after it.
- **arm / swap effect:** one ablation configuration, and its gain over production with production's own threshold re-tuned.
- **tune / test:** the 180 frames used to choose settings, and the 320 frames scored once.

---

## 11. References

- SuperPoint: DeTone, Malisiewicz, Rabinovich, *SuperPoint: Self-Supervised Interest Point Detection and Description*, CVPRW 2018.
- SuperGlue: Sarlin et al., *SuperGlue: Learning Feature Matching with Graph Neural Networks*, CVPR 2020.
- LightGlue: Lindenberger, Sarlin, Pollefeys, *LightGlue: Local Feature Matching at Light Speed*, ICCV 2023.
- DISK: Tyszkiewicz, Fua, Trulls, *DISK: Learning local features with policy gradient*, NeurIPS 2020, [arXiv 2006.13566](https://arxiv.org/abs/2006.13566).
- ALIKED: Zhao et al., *ALIKED: A Lighter Keypoint and Descriptor Extraction Network via Deformable Transformation*, IEEE TIM 2023.
- XoFTR: Tuzcuoğlu et al., *XoFTR: Cross-modal Feature Matching Transformer*, CVPRW 2024.
- Efficient LoFTR: Wang et al., CVPR 2024. RoMa: Edstedt et al., CVPR 2024.
- MINIMA:
  - Ren et al., *MINIMA: Modality Invariant Image Matching*, CVPR 2025, [arXiv 2412.19412](https://arxiv.org/abs/2412.19412);
  - [supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Ren_MINIMA_Modality_Invariant_CVPR_2025_supplemental.pdf) (SuperPoint frozen, LightGlue fine-tuned);
  - [code](https://github.com/LSXI7/MINIMA);
  - [MegaDepth-Syn data](https://huggingface.co/datasets/lsxi77777/MegaDepth-Syn).
- MatchAnything: He et al., *MatchAnything: Universal Cross-Modality Image Matching with Large-Scale Pre-Training*, 2025, [arXiv 2501.07556](https://arxiv.org/abs/2501.07556), [project page](https://zju3dv.github.io/MatchAnything), [ELoFTR weights](https://huggingface.co/zju-community/matchanything_eloftr).
- AnyMatch: Yang et al., *AnyMatch: Supercharging Universal Multi-Modal Image Matching with Large-Scale Single-View Images*, 2026, [arXiv 2606.31077](https://arxiv.org/abs/2606.31077).
- STGL: Xiao et al., *Long-range UAV Thermal Geo-localization with Satellite Imagery*, IROS 2023, [arXiv 2306.02994](https://arxiv.org/abs/2306.02994).
- STHN: Xiao et al., *STHN: Deep Homography Estimation for UAV Thermal Geo-localization with Satellite Imagery*, RA-L 2024, [arXiv 2405.20470](https://arxiv.org/abs/2405.20470), [code](https://github.com/arplaboratory/STHN).
- UASTHN: [arXiv 2502.01035](https://arxiv.org/abs/2502.01035).
- Boson-nighttime dataset: [Hugging Face](https://huggingface.co/datasets/xjh19972/boson-nighttime) (gated).
- MIFNet: *Learning Modality-Invariant Features for Generalizable Multimodal Image Matching*, [arXiv 2501.11299](https://arxiv.org/abs/2501.11299).
- XPoint: [arXiv 2411.07430](https://arxiv.org/abs/2411.07430).
- SAMF: *Structure-Aware Matching for Robust UAV Thermal-to-Satellite Geo-Localization*, [arXiv 2610.12835](https://arxiv.org/abs/2610.12835) (abstract only read).
- Multimodal remote-sensing registration review: [arXiv 2610.11176](https://arxiv.org/abs/2610.11176).
- Self-supervised descriptors with stylisation: Melekhov et al., [arXiv 2110.04773](https://arxiv.org/abs/2110.04773).
