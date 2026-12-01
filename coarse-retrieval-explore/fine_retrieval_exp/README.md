# fine_retrieval_exp: fixing the fine matcher, then MINIMA-style training of DISK / ALIKED / SIFT + LightGlue

**Problem.** MINIMA-LG (SuperPoint + LightGlue with MINIMA weights) answers about 32% of frames. On most failures it finds almost no inliers on the true tile. [FIXES.md](../fine-retrieval-ablation/FIXES.md) traces this to the descriptor: SuperPoint's descriptor-NN precision is 0.07 thermal ↔ optical, against 0.71 thermal ↔ thermal. LightGlue, RANSAC and coarse retrieval are not the cause.

This folder does two things on the ablation's harness (same candidates, scorer, renderer and acceptance gates; frames re-split, see below):

1. **The no-training fixes from FIXES.md §9.1 item 1.** Official DISK / ALIKED / SIFT + their own LightGlue, crossed with crop margin `m0.20_g0.50 / m0.10_g0.50`, query upsample `×1.0 / ×1.5`, LightGlue adaptive `off / on` and max keypoints `2048 / 4096`. These are arms `F_disk`, `F_aliked` and `F_sift`.
2. **Cross-modal training, MINIMA-style** (FIXES.md §9.2), on simulated drone frames over our own satellite maps.

## Frames: the ablation's 180 tune / 320 test

- The ablation's CAEVL split is kept, with the same coarse lists. **Tune (180)** is used for everything that is chosen:
  - settings, thresholds, margins (`select`, `sweep.py`);
  - the true-tile gates;
  - the simulator's camera model (metadata only).
- **Test (320)** is scored once per frozen choice.
- So every number here is comparable with fine-retrieval-ablation on the same frames: production 2.62, DISK ×1.5 5.45.
- No drone image is used for training, ever. Training-time checkpoint selection uses held-out *map cells*.

## Training data: simulated drone frames, never near a query

`fre/camsim.py` builds every training pair the way a real query reaches the matcher, with the production code wherever it exists.

1. **Camera.**
   - Altitude is drawn log-uniform over a fixed 100–2,500 m (`sites --alt-range`), plus 35% drawn uniformly from 1,200–2,500 m (`--p-high`), where most points are lost. This spans the query GSD from about 0.3 to 6 m/px, and covers altitudes the final evaluation may fly that d1 does not.
   - Yaw is uniform; pitch / roll follow the val frames' spread.
   - Intrinsics and distortion come from a tune frame's metadata. Image size is the camera's.
2. **Sensor frame.** The satellite map is rendered at half the sensor GSD (anti-aliased) and projected through the flat-ground camera model (`cre.vendor.query` conventions). Lens distortion is then applied, giving a raw 320 × 256 frame.
3. **Modality.** Thermal synthesis (`fre/thermal.py`) runs on the raw frame at sensor resolution: tone curves, polarity flips, local polarity, heat field, blur, downsampling, noise, banding and vignetting. The result is scaled to 16-bit counts. 15% of pairs stay optical (as MINIMA keeps a visible modality).
4. **Production query preparation**, `prepare_raw`: this is `cre.vendor.query.prepare` without the file read, and a test asserts it is bit-identical to `prepare`. It undistorts, applies the 2–98% stretch over valid pixels, and warps north-up with the *metadata* attitude. That attitude is the true one plus errors (altitude 2%, yaw 1.5°, pitch/roll 0.5°; guesses), as real metadata has.
5. **Production matching geometry.**
   - `geometry.match_geometry` is used with live.py's `gsd_margin` variant, at the tile level a frame of that altitude gets (`tile_m` of the nearest-altitude val frame).
   - The crop margin is drawn from the 9.1 sweep grid `m0.05 / m0.10 / m0.15 / m0.20 / m0.30`, and the upsample from `×1.0` (75%) / `×1.5` (25%).
   - The query is resized with `geometry.resize_query`.
6. **Satellite crop.** The production map renderer (`MapSet.render`) draws it at `g_m` and `(wc, hc)`, centred on the true footprint centre plus a coarse-candidate offset (uniform in the true-tile disc, radius `tile_m/2`).
7. **Ground truth.** `H_0to1` is composed exactly: resized query → north-up → metadata ground → sensor → true ground → crop. Tests check it at 250 / 800 / 1,700 m, with and without metadata errors, by warping the crop back onto the query: correlation > 0.8.

**Exclusion: no training pixel near any query.** For all 500 frames (val and test), the exclusion zone is the GT position plus that frame's footprint half-diagonal, computed from its own altitude and intrinsics, × 1.3 for tilt.
- A sample is kept only if **both** rendered regions stay at least `--buffer-m` (default 1 km) outside every such zone: the disc that feeds the simulated drone frame, and the satellite crop's disc.
- So no training render contains a query's ground-truth position or any part of its footprint.
- `train.py sites --check 300` draws samples, asserts this, and writes `runs/sites/check.json` with rejection counts and the altitude / GSD coverage.

**Training-time validation** uses pairs from held-out map cells (5 km grid, 1 in 10). Every sample's rendered regions must lie entirely inside cells of its own class, and drone frames are never used. These pairs choose `best.pt`.

## What "MINIMA training" means here

- **MINIMA did not train the keypoint extractor.** For MINIMA-LG it froze SuperPoint and fine-tuned only LightGlue (MINIMA, Ren et al., CVPR 2025; training code in `train_orders/` of the MINIMA repo, built on glue-factory). That frozen-extractor step is what fails for us.
- **Stage 1: descriptor, detector kept.**
  - DISK `adapter`: a zero-initialised residual conv head on the frozen U-Net's descriptor map.
  - ALIKED `adapter`: its own descriptor head (SDDH), with the backbone and score head frozen.
  - `full`: the whole network, with the detection map distilled to a frozen copy of the official network.
  - Loss: InfoNCE over exact correspondences, with hard negatives from the same crop.
- **Stage 2: LightGlue retrained on the frozen stage-1 extractor**, starting from cvg's official weights for that descriptor. Loss: NLL on the assignment with deep supervision, plus the token-confidence loss.
- **SIFT has no learnable weights**, so it gets stage 2 only (`M_sift_lg`). Stage 2 alone is also run for DISK and ALIKED (`M_disk_lg`, `M_aliked_lg`): that is the literal MINIMA recipe, and the control for whether stage 1 matters.
- **The thermal side is synthesised by intensity remapping, not a generative translator.** That is weaker than MINIMA's data engine; a TorchScript satellite → thermal model can be plugged in with `--translator`. The gate decides whether the synthetic data is good enough.

## Evaluation rules

- **The gate comes first.** `exp.py gate` measures the true-tile funnel on the 180 tune frames: repeatability, descriptor-NN precision @6 px, GT-consistent matches and inliers @12 px. If a trained descriptor does not beat the official one there, stop and change the data. Don't run the full protocol.
- **Test once.** `exp.py test` refuses to rerun. Each arm is scored next to `production` (A0 at 30 inliers) and `production_tuned` (A0 at its val-frozen threshold) at the same margin.
  - Swap effect = `best − production_tuned`.
  - With 320 test frames, differences under about 0.3 points are noise; use a paired bootstrap before claiming a win.
  - Keep the > 8σ wrong-answer rate ≤ 0.5%.
- **Same tuning budget for every arm:** the 8-setting grid (`exp.py` `SETTINGS`) plus `min_inliers` chosen on val.

## Files

| file | what |
|---|---|
| `fre/camsim.py` | drone-camera simulation + production query preparation / geometry + exact GT homography |
| `fre/sites.py` | frames (ablation split), exclusion zone, camera model (tune metadata), altitude sampler, on-the-fly `SimDataset`, cached val pairs, `check` |
| `fre/thermal.py` | optical → thermal-looking synthesis and the production percentile stretch |
| `fre/prodgeom.py` | production matching geometry (`fine_sweep/live.py`) with margin / upsample overrides |
| `fre/feats.py` | `FeatNet`: DISK / ALIKED / SIFT, `frozen / adapter / full`; frozen output = official output (tested) |
| `fre/descloss.py`, `fre/lgtrain.py` | stage-1 InfoNCE; stage-2 GT assignment, training forward through lightglue's modules, losses |
| `fre/fakemap.py` | procedural map for tests / laptop smoke runs only (`FRE_FAKE_MAP=1`) |
| `train.py` | `sites`, `desc`, `lg`, `valdesc` (resumable; `runs/<name>/{config.json, log.jsonl, last.pt, best.pt}`) |
| `exp.py` | arms on `../fine-retrieval-ablation/ablate.py` (`run / select / test / report`) on the ablation's 180/320 split, plus `gate` and `parity-fre` |
| `sweep.py`, `refine.py`, `fallback.py` | the 9.1 sweep driver, the refinement pass, the fallback chain |
| `fre/bank.py`, `fre/autotune.py` | the pair bank (build / restore / stream) and hardware-adaptive training |
| `run_colab.sh` | the two-phase Colab pipeline (cpu, gpu) |
| `run_kratos.sh` | older kratos pipeline (superseded by `run_colab.sh`) |
| `tests/test_fre.py` | tests (CPU): `prepare_raw` == production `prepare`, exact GT H across altitudes ± metadata errors, query GSD follows altitude, exclusion never violated, stratified 100/400 split, adapter = official at init, gradients only where intended, CLI smoke for both stages |

## Running on Colab: CPU runtime first, then the A100 / H100

**Why two runtimes.** Building the pair bank is CPU-only (hours) and would leave an expensive GPU idle, so the work is split. Everything persistent lives on Drive (`MyDrive/socialdivine/fre/`), and every step resumes.

| phase | runtime | command (after `bootstrap.sh`) | what it does |
|---|---|---|---|
| cpu | CPU, high-RAM | `bash run_colab.sh cpu` | exclusion zone + camera model + coverage check (`runs/sites/check.json`); 300 held-out validation pairs; DISK / ALIKED / LightGlue weights into the Drive torch cache; **the pair bank** (`train.py bank`, every vCPU, mirrored shard by shard to `fre/bank/`). Writes `fre/runs/CPU_DONE`. |
| gpu | A100 / H100 | `bash run_colab.sh gpu` | restores the bank to local disk. **Track B:** gate 0, stage 1 (DISK descriptor), gate 1a, stage 2 (LightGlue on the official and the stage-1 descriptors), gate 1b. **Track A (concurrent):** parity, then the 9.1 sweep on base DISK-LG (`sweep.py all --arm F_disk`). Then Phase 2: the same sweep on every trained arm that passed gate 1b. |

**Hardware adaptation (`fre/autotune.py`).**
- **Precision:** bf16, plus TF32 and `cudnn.benchmark`.
- **Workers:** loader workers are set from the vCPUs.
- **Micro-batch:** the largest padded-pixel budget whose real forward+backward fits about 85% of VRAM.
- **Optimiser batch:** derived from that budget.
- **Schedule:** a stage trains a fixed number of *pairs seen* (stage 1: 1.6 M; stage 2: 2.4 M), with LR × √(batch/8) and warmup / cosine / validation in samples. An H100 and an A100 run the same schedule; the H100 just finishes sooner. A resume continues at the same sample count, even on a different GPU.
- **Logging:** `log.jsonl` records `hw`, `schedule`, the probe (samples/s, loader-wait share, GPU utilisation, ETA) and the periodic train/val lines.

**Pre-declared gates.**
- **Gate 1a:** stage-1 DISK must raise median descriptor-NN precision @6 px on the 180 tune true tiles by ≥ 0.05 (absolute) over official DISK. Otherwise there is no stage 2 on it.
- **Gate 1b:** a trained arm must beat official DISK-LG on median GT-consistent true-tile inliers @12 px. Otherwise it gets no sweep.

**The 9.1 sweep (`sweep.py`, per arm, same rules for all):**
1. **Settings** at m0.10, query ×1.0: s0 2,048 kp / s1 1,024 / s2 4,096 / s3 LightGlue adaptive off. s1 is preferred within `SAFE_TOL`.
2. **Margins** m0.05–m0.30 × {s0, S}, with a per-band chart.
3. **Choose:** the safe margin (largest within 0.15 of best) if it passes the guards (nadir outside ≤ 2%, wrong ≤ 0.5%), else best.
4. **References:** A0 and F_aliked at that margin.
5. **Tune-only extras:**
   - scale gate (offline, `ablate.with_gates`);
   - refinement (`refine.py`);
   - fallback DISK → ALIKED (`fallback.py`).
   Each extra is adopted only for ≥ +0.10 tune points without exceeding the wrong-answer guard.
6. **Test once**, with paired bootstraps against production, production_tuned and DISK ×1.5.

All decisions go to `frozen/sweep_<arm>.json`.

**Caveats.**
- **Synthetic thermal is an intensity remap,** judged only by the tune gates.
- **Same maps, different places.** Training and evaluation use the same Cartosat scenes, with a 1 km exclusion buffer around every query footprint. There is no position leakage, but the sensor, date and season are shared, so scores on unseen maps may be lower.
- **The bank has finite variety** (about 120k pairs, seen about 13–20 times; cheap GPU jitter per pass).
- **Padding in batched training.** Replicate padding to a common size changes features near the padded edge slightly; evaluation always uses the single-image path.
- **Many arms tested on the same 320 frames:** treat < 0.3 points as noise and use the paired bootstraps.
- **No Jetson numbers here;** latency is L4/A100-only.
- **High-altitude `g_scale`** (extra coarsening for ≥ 1,200 m) is not implemented yet. It will be added only if the per-band margin curve suggests it.

## Not done here (FIXES.md §9.1, still open)

- MatchAnything-ELoFTR / MINIMA-RoMa arms.
- High-altitude diagnosis.
- Refinement pass.
- DISK → ALIKED fallback.
- Jetson latency.
- Final evaluation is offline: package the winning weights; don't fetch them from torch hub at run time.
