# Coarse retrieval with handcrafted reranking on the Jetson Orin NX: latency and recall

## 1. Question

Does the coarse stage of the localiser fit the 30 s per-image budget on the Jetson Orin NX 16 GB at 15 W, and what does each part cost? The coarse stage covers:

- finding the satellite tile under the UAV image within the 5 km search disc;
- optionally adding DSMAC candidates;
- reranking the candidates with CFOG and RIFT.

The study answers four sub-questions, each with recall (R@k) and timing per altitude band:

1. **Retrieval encoder:** CAEVL + CNN-VLAD, or CAEVL-trained MixVPR?
2. **DSMAC:** what does it add, and can it run on the device?
3. **Candidate images for the reranker:** read precomputed tiles from disk, or render each candidate from the map on the fly?
4. **Matching GSD:** should the reranker match at the frame's exact GSD instead of the nearest tile-level GSD?

## 2. The pipeline being measured

Every step runs online, starting from the raw UAV image and its metadata, exactly as it would on the device.

| # | Stage | What it does | Where it runs |
|---|---|---|---|
| 1 | Query preparation | Undistort the thermal frame and warp it north-up on flat ground at the frame altitude, using the camera intrinsics and attitude. | CPU |
| 2 | Query preview | Resize the north-up frame for each encoder. CAEVL: native aspect at a tile-level GSD (the finest level at or above the frame's preview GSD), padded. MixVPR: squashed to 256×256, at the level nearest the preview GSD. | CPU |
| 3 | Encoder | Canny edges, then the CNN, giving a global descriptor. CAEVL + CNN-VLAD is two descriptors (CAEVL global, plus VLAD over a CAEVL conv map), fused 0.75 / 0.25. MixVPR is a ResNet-50 up to layer 3 plus the MixVPR aggregator. | CPU (Canny) + GPU |
| 4 | Retrieval | Cosine between the query descriptor and every stored tile descriptor inside the search disc (radius 5 km + 0.5 km margin + offset), with descriptors centred by the tune-set query mean and the per-level tile mean. Greedy NMS at half a tile keeps up to 200 candidates. | CPU / GPU |
| 5 | DSMAC (optional) | Render the map square covering the whole search disc at the correlation GSD, then correlate the north-up frame's gradient orientations against it by FFT over every position. Keep the best 200 peaks after NMS at half a tile. | render on CPU, FFT and peaks on GPU |
| 6 | Interleave (with DSMAC) | Alternate the first 8 retrieval candidates with the first 8 DSMAC peaks, then append the rest of the retrieval list. NMS at half a tile. | CPU |
| 7 | Candidate images | Produce a 256×256 image for each of the top 128 candidates (see §3.3). | CPU |
| 8 | CFOG | Nine-orientation gradient channel features. The masked normalised cross-correlation against the query over all shifts, computed by FFT, gives the peak score. | GPU |
| 9 | RIFT | Phase congruency computed on the GPU. FAST keypoints, MIM descriptors, and mutual-nearest-neighbour matching with a translation consensus give the inlier count; these run in 3 CPU worker processes, overlapped with the GPU batches. | GPU + CPU |
| 10 | Fusion | For the top 128, the weighted sum of per-frame z-scores of three signals: pipeline (−log of the retrieval rank), CFOG peak, and RIFT inliers. Candidates are reordered by the fused score. | CPU |

After fusion, the first K candidates go to fine matching (XoFTR), which is not part of this study. Its Orin cost, from an earlier bench, is added at the end to check the 30 s budget.

## 3. What was varied

### 3.1 Retrieval encoder

- **CAEVL + CNN-VLAD:** the CAEVL VICRegL encoder trained without tiles that overlap the dev search discs ("heldout" weights), plus CNN-VLAD over its conv3 map (64 clusters). This was the best retrieval-only configuration so far.
- **CAEVL-MixVPR:** a ResNet-50 + MixVPR model trained with the same CAEVL VICRegL recipe on satellite edge tiles, heldout weights. Its tile descriptor store (184,902 tiles) and query descriptors were built for this study.

### 3.2 DSMAC

- **Off:** the reranker sees the top 128 retrieval candidates.
- **On:** the reranker sees the top 128 of the retrieval list interleaved with DSMAC peaks.
- **Correlation GSD:** max(tile level, 1.6 m/px) or max(tile level, 3.2 m/px). 1.6 m/px was the original setting; 3.2 m/px is what the end-term submission uses.
- **Peak search:** the original square max-filter over a (2r+1)² window, or a separable row-then-column max filter. The separable version gives identical peaks.

### 3.3 Candidate images given to the reranker

| Name | Candidate image | Query image |
|---|---|---|
| **Precomputed tiles** | The stored 256×256 uint8 tile at the tile level, read from disk in about 1 ms. Candidates without a fully valid stored tile, such as DSMAC peaks and tiles at the map edge, are rendered instead. | The north-up frame resized to the tile level. |
| **Render at tile level** | Each candidate rendered from the map at the tile level, 256×256, at about 15 ms each. | The native-aspect preview at the tile level. |
| **Render at exact GSD** | Each candidate rendered at the query's own preview GSD (frame long side mapped to 256 px, not snapped to the tile ladder), covering the same ground extent. That is round(256 × level / exact GSD) px, which was 221–313 px here. | The north-up frame resized to its exact preview GSD. |

The tile ladder is 0.57, 0.8, 1.13, 1.6, 2.26, 3.2, 4.5, 6.4, 9.0, 12.8 and 18.0 m/px. In the two tile-level variants the query and the candidates share a GSD, but it is a ladder value that can differ from the frame's preview GSD by up to √2.

All three variants use the same GPU CFOG / phase-congruency code and the same CPU RIFT matching, so only the input images differ.

For comparison, the original CPU implementation of CFOG and RIFT (numpy / OpenCV, no GPU) was also timed on 15 frames with precomputed tiles.

### 3.4 Configurations

2 encoders × DSMAC off/on × 3 candidate-image variants = **12 configurations**, plus the CPU matcher on 2 of them.

## 4. Data and protocol

- **Map:** four Cartosat-3 PAN scenes over Pokhran at 0.28 m, with a uint8 pyramid at factors 4–64.
- **Tiles:** 256 px tiles on the 11 GSD levels inside the union of the dev search discs, 184,902 in total.
- **Frames:** the 500 dev frames are split into 180 tune and 320 test frames, stratified by altitude band.
- **Priors:** the search centre (prior) is moved from the truth by a seeded random offset of up to 5 km, as in evaluation.
- **Altitude bands:** below 150 m, 150–300, 300–500, 500–800, 800–1200, and 1200 m and above.
- **Hit and recall:** a candidate is a hit if its centre is within half a tile of the true footprint centre. R@k is the fraction of frames whose first hit is at rank k or better; a frame with no hit in the 128 counts as a miss at every k.
- **Fusion weights:**
  - One weight triple per configuration, fitted on the 180 tune frames on a simplex grid with step 0.1.
  - Objective: R@16 + R@32, with R@8 as the tiebreak.
  - The same weights are then applied to the test frames and to the Jetson frames.
- **Machines:**
  - **Reference:** a workstation with an RTX 5070 Ti, torch 2.15, OpenCV 5.1. It ran all 180 tune and 320 test frames, giving the weights and unbiased R@k.
  - **Device:** Jetson Orin NX 16 GB, 15 W mode (4 CPU cores online at up to 1.42 GHz, GPU up to 612 MHz), clocks not locked, torch 2.8, OpenCV 4.11. The benchmark refuses to run unless the board is in 15 W mode with unlocked clocks.
    - It ran 45 frames: a seeded random quarter of the tune frames, stratified by band, with 4 / 8 / 5 / 9 / 6 / 13 frames from the lowest band to the highest.
    - One warm-up frame was run first and discarded.
- **Same code on both machines:** a single script runs the whole pipeline. Rendering uses 3 worker processes and RIFT another 3; the GPU stages run in the main process in batches of 16.
- **Timing method:**
  - Every stage is timed separately, with CUDA synchronisation around GPU stages.
  - Each configuration's rerank runs end to end on its own 128 candidates.
  - The shared front stages (preparation, encoders, retrieval, DSMAC) run once per frame, and their times are added to every configuration that uses them.

## 5. Results

### 5.1 Recall on the 320 test frames (reference machine, DSMAC at 3.2 m/px)

| Encoder | DSMAC | Candidate images | R@1 | R@8 | R@16 | R@32 | R@16 by band: <150 / 150–300 / 300–500 / 500–800 / 800–1200 / ≥1200 m |
|---|---|---|---|---|---|---|---|
| CAEVL + CNN-VLAD | off | precomputed tiles | 0.659 | 0.816 | 0.884 | 0.900 | 0.70 / 0.76 / 0.94 / 0.97 / 0.93 / 0.87 |
| CAEVL + CNN-VLAD | off | render at tile level | 0.691 | 0.850 | 0.875 | 0.894 | 0.70 / 0.79 / 0.94 / 0.96 / 0.88 / 0.86 |
| CAEVL + CNN-VLAD | off | render at exact GSD | 0.641 | 0.834 | 0.869 | 0.891 | 0.65 / 0.71 / 0.92 / 0.93 / 0.95 / 0.88 |
| CAEVL + CNN-VLAD | on | precomputed tiles | **0.766** | 0.894 | **0.925** | 0.941 | 0.74 / 0.89 / 0.98 / 0.99 / 0.95 / 0.90 |
| CAEVL + CNN-VLAD | on | render at tile level | 0.762 | 0.887 | 0.925 | 0.944 | 0.74 / 0.89 / 0.98 / 1.00 / 0.95 / 0.89 |
| CAEVL + CNN-VLAD | on | render at exact GSD | 0.637 | 0.869 | 0.909 | 0.931 | 0.65 / 0.82 / 0.96 / 0.99 / 0.95 / 0.91 |
| CAEVL-MixVPR | off | precomputed tiles | 0.650 | 0.828 | 0.894 | 0.909 | 0.61 / 0.84 / 1.00 / 0.94 / 0.97 / 0.86 |
| CAEVL-MixVPR | off | render at tile level | 0.678 | 0.838 | 0.878 | 0.912 | 0.52 / 0.84 / 1.00 / 0.94 / 0.95 / 0.84 |
| CAEVL-MixVPR | off | render at exact GSD | 0.678 | 0.834 | 0.881 | 0.919 | 0.61 / 0.84 / 0.98 / 0.94 / 0.93 / 0.85 |
| CAEVL-MixVPR | on | precomputed tiles | 0.637 | 0.847 | 0.922 | 0.941 | 0.65 / 0.89 / 1.00 / 1.00 / 0.95 / 0.89 |
| CAEVL-MixVPR | on | render at tile level | 0.719 | 0.856 | 0.909 | 0.941 | 0.57 / 0.89 / 0.98 / 0.99 / 0.95 / 0.89 |
| CAEVL-MixVPR | on | render at exact GSD | 0.678 | 0.859 | 0.900 | 0.941 | 0.61 / 0.89 / 0.98 / 1.00 / 0.93 / 0.85 |

Before reranking, R@16 of the candidate pools alone is:

| Encoder | DSMAC off | DSMAC on (3.2 m/px) |
|---|---|---|
| CAEVL + CNN-VLAD | 0.750 | 0.856 |
| CAEVL-MixVPR | 0.725 | 0.863 |

R@1 of the pools alone is 0.222 for CAEVL + CNN-VLAD and 0.212 for CAEVL-MixVPR. The rerank adds about 0.05–0.15 to R@16 and lifts R@1 to 0.64–0.77.

DSMAC at 1.6 m/px on the reference machine (CAEVL + CNN-VLAD, DSMAC on):

| Candidate images | R@1 | R@16 | R@32 | R@16 below 150 m |
|---|---|---|---|---|
| precomputed tiles | 0.791 | 0.934 | 0.950 | 0.78 |
| render at tile level | 0.766 | 0.931 | 0.950 | 0.78 |

So moving the correlation from 1.6 to 3.2 m/px costs about 0.005–0.01 in R@16 and R@32 overall, and about 0.04 in R@16 below 150 m.

**Cross-check against the earlier fusion study.** With that study's frozen fusion weights, CAEVL + CNN-VLAD with rendering at tile level gives 0.691 / 0.872 / 0.894 (R@1 / R@16 / R@32) without DSMAC, and 0.747 / 0.928 / 0.950 with DSMAC at 1.6 m/px. The earlier study reported 0.694 / 0.872 / 0.891 and 0.750 / 0.931 / 0.947. The online pipeline therefore reproduces the offline one.

### 5.2 Recall on the device (45 frames, the same frames on both machines, DSMAC at 3.2 m/px)

| Encoder | DSMAC | Candidate images | Reference R@1 / R@16 / R@32 | Jetson R@1 / R@16 / R@32 |
|---|---|---|---|---|
| CAEVL + CNN-VLAD | off | precomputed tiles | 0.622 / 0.956 / 0.956 | 0.622 / 0.933 / 0.933 |
| CAEVL + CNN-VLAD | off | render at tile level | 0.689 / 0.956 / 0.956 | 0.622 / 0.933 / 0.933 |
| CAEVL + CNN-VLAD | off | render at exact GSD | 0.578 / 0.956 / 0.956 | 0.511 / 0.911 / 0.911 |
| CAEVL + CNN-VLAD | on | precomputed tiles | 0.800 / 0.978 / 0.978 | 0.756 / 0.978 / 0.978 |
| CAEVL + CNN-VLAD | on | render at tile level | 0.689 / 0.978 / 0.978 | 0.733 / 0.978 / 0.978 |
| CAEVL + CNN-VLAD | on | render at exact GSD | 0.644 / 0.978 / 0.978 | 0.533 / 0.978 / 0.978 |
| CAEVL-MixVPR | off | precomputed tiles | 0.689 / 0.867 / 0.889 | 0.667 / 0.867 / 0.889 |
| CAEVL-MixVPR | off | render at tile level | 0.667 / 0.889 / 0.889 | 0.622 / 0.889 / 0.889 |
| CAEVL-MixVPR | off | render at exact GSD | 0.711 / 0.889 / 0.889 | 0.644 / 0.889 / 0.911 |
| CAEVL-MixVPR | on | precomputed tiles | 0.711 / 0.911 / 0.933 | 0.711 / 0.911 / 0.911 |
| CAEVL-MixVPR | on | render at tile level | 0.667 / 0.911 / 0.933 | 0.667 / 0.889 / 0.911 |
| CAEVL-MixVPR | on | render at exact GSD | 0.667 / 0.933 / 0.933 | 0.667 / 0.911 / 0.911 |

**Agreement between the machines:**
- R@16 and R@32 agree within 0–2 of 45 frames, in both directions.
- R@1 moves by up to ±3 frames. The exact first-hit rank differs on 8–18 of the 45 frames depending on the configuration.

**Why they differ (checked on one frame):**
- OpenCV 4.11 on the device and OpenCV 5.1 on the workstation round the bilinear remap of the north-up warp differently. The north-up images correlate at 0.99988, with a mean absolute difference of 0.0004 and a 0.04 px shift.
- The CAEVL query descriptors agree to cosine 0.9998. But retrieval cosines are densely packed, so this swaps near-tied tiles and changes which neighbour survives NMS near the true location. The top-128 candidate sets overlap 82% for CAEVL + CNN-VLAD and 91% for MixVPR.
- GPU numerics change RIFT inlier counts by ±1 on about 30% of candidates. CFOG peaks agree to 0.003.
- This is a precision effect, not a porting error. On the workstation itself, the online pipeline reproduces the cached offline candidate lists to 127/128.

Because these 45 frames belong to the tune set the weights were fitted on, their R@k is optimistic. The test-set table in §5.1 is the unbiased one. Per-band recall on the device (4–13 frames per band) is too coarse to compare configurations.

### 5.3 Latency on the device: shared front stages (ms per frame, 45 frames)

| Stage | Median | p90 | Max |
|---|---|---|---|
| Query preparation (undistort + north-up warp) | 29 | 36 | 47 |
| Query preview, CAEVL / MixVPR | 1.6 / 0.6 | 1.9 / 0.7 | 2.1 / 0.8 |
| Encoder: CAEVL | 10 | 12 | 13 |
| Encoder: CNN-VLAD (reruns the CAEVL CNN) | 23 | 25 | 26 |
| Encoder: MixVPR | 26 | 28 | 30 |
| Retrieval, CAEVL + CNN-VLAD / MixVPR | 27 / 13 | 67 / 49 | 113 / 101 |
| DSMAC (3.2 m/px): disc render, CPU | 1,898 | 6,778 | 9,215 |
| DSMAC: correlation, GPU | 249 | 1,002 | 1,206 |
| DSMAC: peak search (separable), GPU + CPU | 120 | 406 | 482 |
| Interleave | 5–13 | 26 | 27 |

DSMAC at 3.2 m/px by band (median):

| Band | Disc size | Render | Correlation |
|---|---|---|---|
| below 150 m | 3,634 px | 5.9 s | 0.65 s |
| 150–300 m | 3,834 px | 6.1 s | 0.97 s |
| 300–500 m | 4,015 px | 7.3 s | 1.04 s |
| 500–800 m | 2,246 px | 1.9 s | 0.28 s |
| 800–1200 m | 1,758 px | 0.9 s | 0.11 s |
| 1200 m and above | 1,222 px | 0.5 s | 0.10 s |

### 5.4 Latency on the device: reranking the top 128

Per candidate (median):

| Candidate images | Image production (CPU) | CFOG (GPU) | Phase congruency (GPU) | RIFT keypoints + descriptors + matching (CPU, per worker) |
|---|---|---|---|---|
| precomputed tiles | 0.7–1.0 ms | 9.5–10.7 ms | 7.6–7.7 ms | 34.6–35.0 ms |
| render at tile level | 14.6–16.7 ms | 9.5–10.8 ms | 7.6–7.7 ms | 34.6–34.8 ms |
| render at exact GSD (313 px crops) | 19.2–20.0 ms | 13.1 ms | 13.3–13.6 ms | 36.1 ms |
| render at exact GSD (221–239 px crops) | 14.5 ms | 9.8–9.9 ms | 7.7–8.6 ms | 31.8 ms |
| CPU-only CFOG and RIFT (comparison) | 0.4–0.7 ms | 110–127 ms (CPU) | – | 142 ms (CPU) |

Per frame (median / p90). With 3 workers, RIFT overlaps the GPU batches and finishes 0.24–0.29 s after the last batch.

| Encoder | DSMAC | Candidate images | Candidates | Image production | CFOG | Phase congruency | **Rerank wall time** |
|---|---|---|---|---|---|---|---|
| CAEVL + CNN-VLAD | off | precomputed tiles | 89 | 0.32 / 0.59 s | 0.88 / 1.31 s | 0.73 / 1.05 s | **2.50 / 3.35 s** |
| CAEVL + CNN-VLAD | off | render at tile level | 89 | 0.58 / 0.85 s | 0.83 / 1.26 s | 0.68 / 0.98 s | **2.58 / 3.50 s** |
| CAEVL + CNN-VLAD | off | render at exact GSD | 89 | 0.76 / 1.04 s | 1.28 / 1.88 s | 1.26 / 1.91 s | **3.72 / 5.45 s** |
| CAEVL + CNN-VLAD | on | precomputed tiles | 86 | 0.30 / 0.53 s | 0.86 / 1.28 s | 0.70 / 1.04 s | **2.36 / 3.10 s** |
| CAEVL + CNN-VLAD | on | render at tile level | 86 | 0.57 / 0.85 s | 0.83 / 1.25 s | 0.66 / 0.98 s | **2.43 / 3.47 s** |
| CAEVL + CNN-VLAD | on | render at exact GSD | 86 | 0.74 / 1.05 s | 1.29 / 1.87 s | 1.04 / 1.78 s | **3.42 / 5.10 s** |
| CAEVL-MixVPR | off | precomputed tiles | 128 | 0.37 / 0.58 s | 1.21 / 1.46 s | 0.98 / 0.98 s | **2.97 / 3.43 s** |
| CAEVL-MixVPR | off | render at tile level | 128 | 0.65 / 0.92 s | 1.24 / 1.50 s | 0.98 / 0.98 s | **3.32 / 3.79 s** |
| CAEVL-MixVPR | off | render at exact GSD | 128 | 0.56 / 0.90 s | 1.05 / 1.56 s | 0.89 / 1.51 s | **2.93 / 4.27 s** |
| CAEVL-MixVPR | on | precomputed tiles | 128 | 0.36 / 0.62 s | 1.25 / 1.50 s | 0.98 / 1.05 s | **2.94 / 3.32 s** |
| CAEVL-MixVPR | on | render at tile level | 128 | 0.63 / 0.91 s | 1.24 / 1.50 s | 0.98 / 0.98 s | **3.32 / 3.68 s** |
| CAEVL-MixVPR | on | render at exact GSD | 128 | 0.56 / 0.88 s | 1.02 / 1.55 s | 0.80 / 1.51 s | **2.85 / 4.25 s** |
| CAEVL + CNN-VLAD | off | precomputed tiles, CPU-only CFOG and RIFT (15 frames) | 89 | 0.31 s | 21.4 s CPU in total | | **8.39 / 12.70 s** |
| CAEVL-MixVPR | off | precomputed tiles, CPU-only CFOG and RIFT (15 frames) | 128 | 0.36 s | 32.6 s CPU in total | | **12.40 / 14.04 s** |

The candidate count is a median. CAEVL + CNN-VLAD pools are smaller at high altitude, where the search disc holds fewer coarse tiles after NMS. MixVPR, retrieved at the nearest level, usually fills 128.

### 5.5 Latency on the device: total coarse stage per frame (s)

Each total is the sum of the stages the configuration needs plus its rerank wall time. The last column adds the XoFTR K=16 fine stage measured earlier on the same board (11.6 s median, 13.4 s worst).

| Encoder | DSMAC | Candidate images | Median | p90 | Max | Median by band: <150 / 150–300 / 300–500 / 500–800 / 800–1200 / ≥1200 m | With XoFTR K=16, median / worst |
|---|---|---|---|---|---|---|---|
| CAEVL + CNN-VLAD | off | precomputed tiles | 2.59 | 3.46 | 3.62 | 3.1 / 3.3 / 3.5 / 2.7 / 1.5 / 1.1 | 14.2 / 17.1 |
| CAEVL + CNN-VLAD | off | render at tile level | 2.67 | 3.60 | 3.71 | 3.4 / 3.6 / 3.5 / 2.7 / 1.4 / 1.1 | 14.2 / 17.2 |
| CAEVL + CNN-VLAD | off | render at exact GSD | 3.84 | 5.57 | 6.84 | 4.9 / 4.7 / 4.4 / 4.1 / 1.9 / 1.7 | 15.4 / 20.3 |
| CAEVL + CNN-VLAD | on (3.2) | precomputed tiles | 4.75 | 11.30 | 13.86 | 9.8 / 10.4 / 11.8 / 4.8 / 2.5 / 1.6 | 16.3 / 27.3 |
| CAEVL + CNN-VLAD | on (3.2) | render at tile level | 4.84 | 11.76 | 14.23 | 10.2 / 10.8 / 12.1 / 4.9 / 2.5 / 1.6 | 16.4 / 27.7 |
| CAEVL + CNN-VLAD | on (3.2) | render at exact GSD | 5.96 | 13.33 | 16.18 | 11.4 / 11.9 / 12.9 / 6.3 / 2.7 / 2.0 | 17.5 / 29.6 |
| CAEVL-MixVPR | off | precomputed tiles | 3.06 | 3.51 | 3.77 | 2.9 / 3.1 / 3.2 / 3.5 / 1.6 / 1.7 | 14.6 / 17.2 |
| CAEVL-MixVPR | off | render at tile level | 3.42 | 3.86 | 4.05 | 3.5 / 3.6 / 3.6 / 3.8 / 1.7 / 1.5 | 15.0 / 17.5 |
| CAEVL-MixVPR | off | render at exact GSD | 3.02 | 4.34 | 5.17 | 3.4 / 3.9 / 4.0 / 3.3 / 1.7 / 1.5 | 14.6 / 18.6 |
| CAEVL-MixVPR | on (3.2) | precomputed tiles | 5.91 | 11.35 | 13.79 | 9.7 / 10.5 / 11.7 / 6.0 / 2.7 / 2.0 | 17.5 / 27.2 |
| CAEVL-MixVPR | on (3.2) | render at tile level | 6.13 | 11.78 | 14.22 | 10.1 / 10.8 / 12.1 / 6.2 / 2.6 / 2.0 | 17.7 / 27.7 |
| CAEVL-MixVPR | on (3.2) | render at exact GSD | 5.47 | 12.11 | 14.86 | 11.2 / 11.1 / 12.6 / 5.5 / 2.6 / 1.9 | 17.0 / 28.3 |
| CAEVL + CNN-VLAD | off | precomputed tiles, CPU-only CFOG and RIFT | 8.50 | 12.80 | 13.18 | 12.0 / 12.8 / – / 8.3 / 4.5 / 2.6 | 20.1 / 26.6 |
| CAEVL-MixVPR | off | precomputed tiles, CPU-only CFOG and RIFT | 12.47 | 14.11 | 14.32 | 11.7 / 12.7 / – / 14.1 / 5.6 / 5.4 | 24.0 / 27.8 |

### 5.6 DSMAC variants on the device (same 45 frames, DSMAC stage only)

| Variant | Frames | Total time, median / p90 / max | GPU memory max | R@16 of DSMAC peaks alone | R@16 / R@32 of the interleaved list (before rerank) |
|---|---|---|---|---|---|
| 1.6 m/px, original square peak search (only discs up to 2,500 px) | 10 | 4.9 / 9.9 / 9.9 s; peak search alone 3.6 s median, up to 7.6 s | 0.8 GB | 0.90 | 1.00 / 1.00 |
| 1.6 m/px, separable peak search | 45 | 2.3 / 25.3 / 61.8 s | 6.3 GB | 0.778 | 0.867 / 0.911 |
| 3.2 m/px, separable peak search | 45 | 2.4 / 8.2 / 8.8 s | 1.8 GB | 0.733 | 0.844 / 0.911 |

- **Square vs separable peak search:** they gave identical peaks on every frame both ran. The square version took 1.8–7.6 s for discs of 1,200–2,200 px. A 7,420 px disc was still unfinished after 10 minutes even on the RTX 5070 Ti, so the square version could not be run on large discs at all.
- **1.6 m/px DSMAC at low altitude:**
  - Below 150 m (disc about 7,250–7,450 px) it took 59 s median: about 20 s of CPU render and 35 s of correlation once the board started swapping.
  - At 150–300 m it took 17 s median and 60 s at most.
  - During the full pipeline run it got the process killed by the kernel's out-of-memory killer. The resumed run then crashed the CUDA caching allocator on the same frame. CUDA memory on this board is the same 16 GB as system RAM.

## 6. Conclusions

1. **Without DSMAC, the coarse stage costs 2.6–3.4 s median and at most 4.1 s per frame,** using precomputed tiles or rendering at the tile level, with either encoder. Adding the XoFTR K=16 fine stage gives about 14–15 s median and about 17.5 s worst, well inside 30 s.
2. **DSMAC at 1.6 m/px cannot run on the device below about 300 m altitude.** It takes up to a minute, needs about 6 GB of shared memory, and crashes the process.
3. **DSMAC at 3.2 m/px fits, but leaves little margin at low altitude.**
   - It costs at most about 9 s on its own; the coarse stage then totals 4.8–6.1 s median and about 14 s at most.
   - With XoFTR K=16 the worst case is about 27–28 s against 30 s. The 3.2 m/px setting gives up only 0.005–0.01 of R@16 overall.
4. **DSMAC is worth its cost exactly where it is most expensive.**
   - With CAEVL + CNN-VLAD it raises R@16 from 0.70 to 0.74 below 150 m and from 0.79 to 0.89 at 150–300 m, and from 0.875 to 0.925 overall; R@1 rises from 0.69 to 0.76.
   - Its device cost is the CPU render of the search disc, 6–7 s below 500 m; the GPU correlation is 1 s or less.
   - Rendering the map at the correlation GSD once, during preprocessing, would turn that render into a memory-mapped crop. This has not been tested.
5. **Candidate images:**
   - **Precomputed tiles** are as accurate as rendering at the tile level and about 0.1–0.4 s faster per frame. They need the full 12 GB tile array on the device.
   - **Rendering at the exact GSD** is no more accurate (R@1 is clearly lower: 0.64 vs 0.76 with DSMAC) and is slower when its crops are larger than 256 px. Snapping to the tile ladder is the better choice.
6. **CFOG and RIFT must run on the GPU.** The CPU-only implementation takes 8–14 s per frame for the rerank alone.
7. **Encoder choice:**
   - CAEVL + CNN-VLAD and CAEVL-MixVPR give the same R@16 (0.88–0.89 without DSMAC, 0.91–0.93 with).
   - CAEVL + CNN-VLAD has better R@1 with DSMAC (0.76 vs 0.64–0.72) and slightly shorter rerank times, because its pools are smaller at high altitude.
   - **Recommended coarse stage:** CAEVL + CNN-VLAD, DSMAC at 3.2 m/px with interleave of 8, the top 128 reranked by GPU CFOG + RIFT, from precomputed tiles if 12 GB of storage is acceptable and by rendering at the tile level otherwise.
8. **The device reproduces the reference recall** within 0–2 frames at R@16 and R@32 on the same 45 frames. The remaining differences come from OpenCV-version and GPU-precision effects, not from the port.

## 7. Limits of this study

- **Device recall:** it was measured on 45 tune frames, the same frames the weights were fitted on, so it is optimistic; per-band device recall rests on 4–13 frames. Use the 320-frame test table for decisions.
- **Single-config deployment:** configurations were timed one after another in the same process on a 4-core board. A deployed pipeline runs a single configuration: it doesn't pay the other configurations' encoders, and it would not have their memory resident.
- **Precomputed tiles:** the device held only the rows inside the 45 frames' search discs (28,334 of 184,902 tiles), stored as a sparse file. Read cost was measured with a warm page cache after first access.
- **Fine stage:** the XoFTR K=16 times were not re-measured here; they come from an earlier 30-frame bench on the same board.
- **Precomputed DSMAC map:** the suggested fix in conclusion 4 has not been tested.

## 8. Reproducing

Code is in `coarse-retrieval-explore/fusion_sweep/`.

| File | Purpose |
|---|---|
| `online_bench.py` | The whole pipeline, with per-stage timing |
| `jetson_dsmac_bench.py` | DSMAC variants |
| `jetson_pack.py` | Frame selection and the sparse tile array for the device |
| `bench_report.py` | Weight fitting and tables |
| `jetson45.txt` | The 45 frames |
| `frozen/online_weights.json` | Fitted fusion weights |

Raw outputs are git-ignored in `fusion_sweep/results_online/`:

| Folder | Contents |
|---|---|
| `kratos/` | Reference, DSMAC at 1.6 m/px |
| `kratos_g32/` | Reference, DSMAC at 3.2 m/px |
| `kratos_acpu/` | Reference, CPU-only matcher |
| `jetson_g32/` | Device |
| `jetson/tune/dsmac.csv` | DSMAC variants on the device |
| `jetson_g16_partial/` | Device, DSMAC at 1.6 m/px; killed after 15 frames |
