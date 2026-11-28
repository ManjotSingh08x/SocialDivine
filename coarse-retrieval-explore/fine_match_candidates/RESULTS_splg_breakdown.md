# SP+LightGlue fine stage on the Jetson: full timings and where the time goes

**Timing only, not accuracy.** Source: the two saved `bench.py` runs on white (Orin NX, 15 W, unlocked clocks,
torch 2.8.0, stock cvg SuperPoint/LightGlue weights, fp16 autocast), both 30 test frames spread over altitude,
`p0_cls` candidates:

| run | date | candidates per frame | pairs per SP+LG variant | temp |
|---|---|---|---|---|
| `results/jetson` | 2026-11-26 18:37 | 16 (XoFTR 16) | 480 | 58.5 → 67.9 °C |
| `results/jetson_k64` | 2026-11-26 19:58 | up to 64 (XoFTR up to 40) | 1646 | 57.1 → 68.6 °C |

19 of 30 frames have 64 candidates. The other 11 (high altitude, small search disc) have 29–58. Numbers below are
from `jetson_k64` unless marked. The 16-candidate run agrees within about 5–10 %. Crop rendering was about 20 ms
slower in that run, likely a colder page cache.

Per candidate = render (satellite crop, CPU) + feat (SuperPoint on the crop, GPU) + match (LightGlue + copy of the
matches to CPU) + MAGSAC (mask filter + findHomography, CPU). Per frame, add query prep (north-up warp, about
30 ms) and SuperPoint on the query (about 35 ms, once per frame when cached). Every block is CUDA-synchronised.
Crops rejected for < 20 % valid map are not in the data, although the serve still pays their render.

## 1. Per candidate, all variants (ms)

| variant | render med / mean / p90 | SP med / p90 | LG med / p90 | MAGSAC med | **total med / mean / p90 / max** |
|---|---|---|---|---|---|
| `xoftr_fp16` (baseline) | 131 / 144 / 234 | – | 545 / 651 | 16.0 | **709 / 709 / 821 / 992** |
| `splg_1024_adapt_cache` | 129 / 145 / 234 | 115 / 120 | 62 / 82 | 1.8 | **307 / 324 / 413 / 576** |
| `splg_1024_noadapt_cache` | 〃 | 116 / 120 | 84 / 85 | 1.6 | **332 / 348 / 436 / 579** |
| `splg_2048_adapt_cache` | 〃 | 113 / 119 | 64 / 93 | 1.6 | **314 / 330 / 417 / 573** |
| `splg_2048_noadapt_cache` | 〃 | 110 / 114 | 93 / 97 | 1.2 | **335 / 349 / 438 / 587** |
| `splg_4096_adapt_cache` | 〃 | 111 / 115 | 69 / 97 | 1.6 | **316 / 331 / 421 / 584** |
| `splg_4096_noadapt_cache` | 〃 | 110 / 113 | 96 / 122 | 1.1 | **350 / 359 / 457 / 622** |
| `splg_2048_adapt_nocache` | 〃 | 141 / 147 | 61 / 93 | 1.6 | **344 / 360 / 446 / 605** |
| `splg_2048_adapt_cache_b4` | 〃 | 112 / 116 | 62 / 88 | 1.6 | **303 / 320 / 410 / 557** |
| `splg_2048_adapt_cache_b8` | 〃 | 111 / 115 | 58 / 83 | 1.6 | **299 / 318 / 409 / 556** |

All variants match the same rendered crops, so render is one shared column. (〃 = same as above.)

**Share of total time (sums over all pairs):**

| variant | render | SuperPoint | LightGlue | MAGSAC |
|---|---|---|---|---|
| `xoftr_fp16` | 20 % | – | 77 % | 2.3 % |
| `splg_2048_adapt_cache` | **44 %** | **34 %** | 21 % | 0.7 % |
| `splg_2048_adapt_cache_b8` | **46 %** | **36 %** | 18 % | 0.7 % |
| `splg_2048_noadapt_cache` | 42 % | 32 % | 26 % | 0.5 % |
| `splg_2048_adapt_nocache` | 40 % | 39 % | 20 % | 0.6 % |

## 2. Per frame: T(K) and what it is made of (s, median frame)

Every candidate is tried, with no early exit. The per-stage columns are medians over frames, so they don't add
up exactly to T.

| variant | K | query prep + qfeat | render | SP | LG | MAGSAC | **T med / p90 / max** |
|---|---|---|---|---|---|---|---|
| `xoftr_fp16` | 16 | 0.03 | 2.20 | – | 8.88 | 0.30 | **11.57 / 12.78 / 13.44** |
| `splg_2048_adapt_cache` | 16 | 0.07 | 2.20 | 1.87 | 1.13 | 0.03 | **5.29 / 6.42 / 6.56** |
| `splg_2048_adapt_cache_b8` | 16 | 0.07 | 2.20 | 1.80 | 0.95 | 0.03 | **5.14 / 6.10 / 6.82** |
| `xoftr_fp16` | 32 | 0.03 | 4.45 | – | 17.20 | 0.52 | **22.62 / 25.20 / 26.59** |
| `splg_2048_adapt_cache` | 32 | 0.07 | 4.45 | 3.66 | 2.22 | 0.07 | **10.63 / 11.98 / 13.06** |
| `splg_2048_adapt_cache_b8` | 32 | 0.07 | 4.45 | 3.57 | 1.80 | 0.07 | **10.17 / 11.63 / 12.49** |
| `splg_2048_adapt_cache` | 64 | 0.07 | 7.55 | 7.11 | 4.11 | 0.11 | **19.04 / 22.51 / 24.71** |
| `splg_2048_adapt_cache_b8` | 64 | 0.07 | 7.55 | 7.01 | 3.28 | 0.11 | **18.24 / 21.57 / 23.50** |
| `splg_2048_noadapt_cache` | 64 | 0.07 | 7.55 | 6.91 | 5.68 | 0.09 | **19.65 / 24.21 / 26.40** |
| `splg_4096_noadapt_cache` | 64 | 0.06 | 7.55 | 6.91 | 5.75 | 0.08 | **19.86 / 25.15 / 27.31** |

The candidate budgets (K_equal, K_deadline) are in `results/jetson_k64/report.md`. For `splg_2048_adapt_cache_b8`,
K_equal is 38 at the median and 35 at the worst frame. K_deadline at the worst frame is 65.

## 3. By altitude band (`splg_2048_adapt_cache`, median per candidate)

| band | frames | alt m | g_m m/px | crop px | query kp | render | SP | LG | LG layers | total |
|---|---|---|---|---|---|---|---|---|---|---|
| lt150 | 3 | 114 | 0.4 | 878×960 | 785 | 111 | 110 | 81 | 5 | 310 |
| 150-300 | 4 | 254 | 1.0 | 960×930 | 520 | 122 | 113 | 69 | 5 | 305 |
| 300-500 | 4 | 407 | 1.7 | 960×906 | 419 | 91 | 113 | 76 | 6 | 287 |
| 500-800 | 6 | 686 | 2.6 | 960×902 | 384 | 101 | 112 | 69 | 5 | 304 |
| 800-1200 | 4 | 1009 | 3.5 | 960×898 | 447 | **192** | 112 | 60 | 3 | 368 |
| ge1200 | 9 | 1504 | 6.8 | 960×892 | 342 | **174** | 115 | 60 | 3 | 351 |

## 4. The bottlenecks, block by block

### Render: 129 ms median, 145 mean, 234 p90, 375 max. The largest block, and the one with the long tail.
- It runs on the CPU and costs the same for SP+LG and XoFTR.
- It doesn't depend on crop size: the correlation with crop area is −0.03, since every crop is about 960×900.
  It depends on **where** the crop lands. Per-frame medians range from 73 to 258 ms. Within one frame, the cheapest
  candidate is about 90 ms and the dearest about 270 ms.
- Above 800 m it is about 1.8× slower (174–192 ms against 91–122 ms).
- The cartosat3 GeoTIFFs are 0.28 m, tiled 256², **uncompressed**, with no overviews. Crops at
  g_m < ~1.4 m/px read the GeoTIFF window directly. Coarser ones read the uint8 `.npy` pyramid (factors 4–64).
  `MapSet.render` renders the crop once for **each scene the crop touches** (4 scenes) until it is fully
  covered, so a crop near a scene seam costs 2–3 renders.
- **Laptop only, not measured on the Jetson** (`profile_stages.py --allow-non-jetson`, 3 frames × 4 crops,
  `results/laptop_stages/`). Splitting render:
  - `_interp_grid` (numpy float64 bilinear upsampling of the 17×17 control grid to 960×900, twice) is the largest
    step at 21–60 ms, about half of render.
  - Pyramid uint8→float conversion is next at 6–30 ms.
  - Each remap is 2–8 ms. The window read itself is under 12 ms.
  - Crops covering 2–3 scenes were 1.5–2.5× slower.

  These steps are pure CPU, and the Orin's A78AE cores at 15 W (≤1.42 GHz) are several times slower than the
  laptop, which fits the tail on the Jetson. A Jetson run of `profile_stages.py` would confirm it.

### SuperPoint: about 110 ms on every crop. Second largest, almost constant.
- The keypoint cap doesn't change it (1024: 115, 2048: 113, 4096: 111 ms). The cost is the dense part: VGG
  encoder + heads at full resolution on about 960×900, then NMS (5 max-pools with a 9×9 kernel at full
  resolution). Top-k and descriptor sampling are small next to that.
- It scales with pixels. The query (about 480×450, a quarter of the area) costs 34–38 ms, and the correlation
  with crop area is 0.38.
- **Batching hardly helps:** b4 gives 112 ms and b8 gives 111 ms, against 113 ms for b1. The GPU is busy, so the
  cost is not kernel-launch overhead. Batches of 8 sometimes spike (max 272 ms against 136 ms), probably from
  allocator growth.
- `nocache` adds the query SuperPoint for every candidate: +28 ms (141 ms).
- The satellite crop is cut fresh for every frame: its centre is the candidate and its scale is the frame's g_m
  (0.4–7 m/px, continuous). So its features can't be computed before the frame arrives.

### LightGlue: 58–96 ms. About 9.3 ms per transformer layer plus a fixed 19–33 ms.
- A linear fit of match_ms on the layers run, for the adaptive variants:
  - 1024: 9.3 ms/layer + 19 ms
  - 2048: 9.3 ms/layer + 29 ms
  - 4096: 9.0 ms/layer + 33 ms

  The fixed part is input projection, positional encoding, final assignment, filter_matches and the copy to the
  CPU. It grows with the satellite keypoint count.
- Without adaptive depth, all 9 layers run: 84 / 93 / 96 ms. Adaptive depth stops at 3 layers on 48 % of pairs
  and at 6 layers on 29 %. That saves about 30 ms per candidate.
- The query has only about 408 keypoints (785 at low altitude, 342 above 1200 m), so attention is 408 × N_sat.
  The 2048 and 4096 caps add about 10 ms at most (4096 actually yields about 2593 keypoints).
- Batching the SuperPoint calls also took 2–6 ms off LightGlue (b8: 58 ms against 64 ms). The likely cause is
  less interleaving between the two models.

### MAGSAC: 1–2 ms (XoFTR: 16 ms). Negligible. SP+LG returns only about 10–25 matches, against about 870 for XoFTR.

### Per frame: about 65 ms (query prep 30 ms + query SuperPoint 35 ms). Negligible.

## 5. What this means

- With SP+LG, **80 % of the per-candidate time is not the matcher**: render (44–46 %) + SuperPoint on the
  satellite crop (34–36 %). LightGlue is about 20 %. Both crop and SuperPoint depend on the frame (candidate
  positions, g_m), so nothing can be cached across frames. Within one frame, though, the candidates share g_m
  and their crops overlap heavily.
- Settings within SP+LG move the total by about 15 % at most (b8 at 299 ms against noadapt-4096 at 350 ms). The
  structural options are bigger:
  1. **Render**: make `_interp_grid` cheap (its interpolation weights depend only on w and h; one float32 `cv2.resize` of the
     17×17 grid would do), render only the scene that covers the crop, keep the pyramid as float/uint8 without the
     per-call conversion, or move the remap to the GPU. Expected: 129 → tens of ms, and the 230–375 ms tail
     removed.
  2. **SuperPoint on the satellite**: can't be computed in advance (crops are cut fresh per frame, at a
     continuous g_m). Options: fp16 channels-last or TensorRT for the encoder, a smaller NMS radius, or running
     it once on a per-frame mosaic of overlapping crops (changes the features near crop borders, so it needs an
     accuracy check).
  3. **LightGlue**: already small. TensorRT/compile with static lengths, or a lower `depth_confidence`.
- Ceiling: render near zero would leave about 180 ms per candidate (SuperPoint + LightGlue + MAGSAC), about 1.7×
  today's SP+LG. This is an estimate, not measured.

## Not verified
- The sub-step split of render and SuperPoint has only been measured on the laptop. `profile_stages.py`
  (instrumented render / SuperPoint / per-layer LightGlue / MAGSAC, plus a torch.profiler pass) is written and
  checked against the plain code on the laptop, but has **not been run on the Jetson**.
- Only the stock LightGlue weights were tested. MINIMA's LightGlue has the same architecture, so the same latency
  is expected.
- Timing only: the true-tile inliers in `pairs.csv` are not a localisation accuracy measure.

## 6. Faster crop render: strategies measured on the laptop (2026-11-27/28)

Code: `cre/render_fast.py` (strategies), `fine_sweep/render_bench.py` (speed), `fine_sweep/run.py --render-impl`
+ `fine_sweep/compare_render.py` (SP+LG accuracy), `tests/test_render_fast.py`. **Laptop only** (i5-12450HX
pinned to 4 P-cores, 4 threads; the Orin at 15 W has 4 slower cores), warm page cache.

**Speed**: real coarse lists `E_heldout` (CAEVL+CNN-VLAD → pipeline+CFOG+RIFT, no DSMAC), 36 test frames (6 per
band), 64 candidates per frame. Render time per frame for 64 crops:

| strategy | output vs s0 | median | p90 | speed-up (median frame) |
|---|---|---|---|---|
| s0 `MapSet.render` | – | 3.12 s | 4.28 s | 1× |
| s1 exact micro-opts (matmul grid, LUT, 2-channel remap, partial 2nd-scene remap) | identical | 1.47 s | 1.91 s | 2.35× |
| s2 s1 + affine warp + one covering scene | 89 % of crops single-scene (different imagery where s0 composites), affine err ≤ 0.03 px | 0.83 s | 1.33 s | 3.63× |
| s3 s1 + per-frame shared pyramid window | identical | 2.07 s | 3.61 s | 1.81× |
| **s4_128 mosaic** (frame grid, cached 128-px blocks, missing blocks rendered as one rectangle) | ≤ 0.35 px grid offset, mean abs diff 0.006 | 0.86 s | 1.86 s | 3.74× |
| s4_256 / s4_512 | same | 0.93 / 0.91 s | 2.5 / 3.4 s | 3.3× / 3.0× |
| s5 GPU remap (grid_sample) | diff 0.0007 | 2.19 s | 4.47 s | 1.72× |

By band (median frame, s): the mosaic wins where crops overlap. The union of the crops covers 27–30 % of their
summed area from 500 m up, and 54–68 % below 300 m.

| band | union/sum | s0 | s1 | s2 | s4_128 |
|---|---|---|---|---|---|
| lt150 | 0.68 | 3.05 | 1.77 | **1.23** | 1.83 |
| 150-300 | 0.54 | 3.00 | 1.48 | **1.09** | 1.39 |
| 300-500 | 0.43 | 3.03 | 1.25 | **0.79** | 1.00 |
| 500-800 | 0.29 | 4.28 | 1.75 | 0.89 | **0.85** |
| 800-1200 | 0.27 | 3.87 | 1.47 | 0.87 | **0.67** |
| ge1200 | 0.30 | 1.82 | 0.80 | 0.57 | **0.40** |

**Prefetch** (one worker thread renders the next crop while SP+LG matches the current one, laptop GPU), frame of 64
candidates: s0 5.86 → 3.62 s, s1 4.20 → 3.11 s, s2 3.62 → 3.07 s, s4_512 3.71 → 3.17 s. With prefetch the
laptop frame is bound by matching (about 2.9 s); the balance on the Orin differs and was not measured.

**SP+LG accuracy, oracle lists** (splg2048, test split; stopped early on request):
- s0: all 320 frames. Oracle@k max_inliers: accept 0.288, correct tile 0.284, false accept 0.003,
  err_sigma p50 0.81, mean points 2.34 (identical for k = 16…64).
- s1: 82 frames, paired with s0. Zero changes in answers, correct-tile flags, points, inliers or estimates (bit-identical
  crops, as expected).
- **s2, s3, s4, s5: not run.** Whether s2's single-scene imagery and s4's sub-pixel offset cost any SP+LG accuracy
  is open. The 3-frame smoke run of s4_256 changed true-tile inliers by up to ±6 and no accept decisions.
