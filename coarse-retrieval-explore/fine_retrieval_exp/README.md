# fine_retrieval_exp: fixing the fine matcher, then MINIMA-style training of DISK / ALIKED / SIFT + LightGlue

**Problem.** MINIMA-LG (SuperPoint + LightGlue with MINIMA weights) answers about 32% of frames. On most failures it finds almost no inliers on the true tile. [FIXES.md](../fine-retrieval-ablation/FIXES.md) traces this to the descriptor: SuperPoint's descriptor-NN precision is 0.07 thermal ↔ optical, against 0.71 thermal ↔ thermal. LightGlue, RANSAC and coarse retrieval are not the cause.

This folder does two things on the ablation's harness (same candidates, scorer, renderer and acceptance gates; frames re-split, see below):

1. **The no-training fixes from FIXES.md §9.1 item 1.** Official DISK / ALIKED / SIFT + their own LightGlue, crossed with crop margin `m0.20_g0.50 / m0.10_g0.50`, query upsample `×1.0 / ×1.5`, LightGlue adaptive `off / on` and max keypoints `2048 / 4096`. These are arms `F_disk`, `F_aliked` and `F_sift`.
2. **Cross-modal training, MINIMA-style** (FIXES.md §9.2), on simulated drone frames over our own satellite maps.

## Frames: 100 val / 400 test

- The 500 d1 frames are split once into `splits/val.txt` (100) and `splits/test.txt` (400). The split is stratified by altitude band, seed 0, and tracked in git.
- **Val** is used for everything that is chosen:
  - the settings and inlier threshold of each arm (`select`);
  - the true-tile gate;
  - the camera model of the simulator.
- **Test** is scored once per frozen choice.
- The harness keeps its internal split names: `results/tune/` holds the **100 val** frames and `results/test/` the **400 test** frames.
- **Caveats:**
  - 100 val frames make threshold / setting selection noisier than the ablation's 180. Prefer `safe` over `best` when they are close.
  - The coarse-retrieval configuration and the FIXES.md margin choices were tuned earlier on the ablation's 180-frame tune split, part of which is now in test. The fine-stage comparisons between arms are unaffected (every arm shares those choices), but absolute test scores are slightly optimistic.

## Training data: simulated drone frames, never near a query

`fre/camsim.py` builds every training pair the way a real query reaches the matcher, with the production code wherever it exists.

1. **Camera.**
   - Altitude is drawn log-uniform over the val frames' altitude range (± 10%). This is what spans the query GSD from fine (low flights) to coarse (≥ 1,200 m), so every pair is cropped at the GSD its altitude implies.
   - Yaw is uniform; pitch / roll follow the val frames' spread.
   - Intrinsics and distortion come from a val frame. Image size is the camera's.
2. **Sensor frame.** The satellite map is rendered at half the sensor GSD (anti-aliased) and projected through the flat-ground camera model (`cre.vendor.query` conventions). Lens distortion is then applied, giving a raw 320 × 256 frame.
3. **Modality.** Thermal synthesis (`fre/thermal.py`) runs on the raw frame at sensor resolution: tone curves, polarity flips, local polarity, heat field, blur, downsampling, noise, banding and vignetting. The result is scaled to 16-bit counts. 15% of pairs stay optical (as MINIMA keeps a visible modality).
4. **Production query preparation**, `prepare_raw`: this is `cre.vendor.query.prepare` without the file read, and a test asserts it is bit-identical to `prepare`. It undistorts, applies the 2–98% stretch over valid pixels, and warps north-up with the *metadata* attitude. That attitude is the true one plus errors (altitude 2%, yaw 1.5°, pitch/roll 0.5°; guesses), as real metadata has.
5. **Production matching geometry.**
   - `geometry.match_geometry` is used with live.py's `gsd_margin` variant, at the tile level a frame of that altitude gets (`tile_m` of the nearest-altitude val frame).
   - The crop margin is drawn from `m0.20_g0.50 / m0.10_g0.50` and the upsample from `×1.0 / ×1.5`, the same grid as the evaluation.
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

- **The gate comes first.** `exp.py gate` measures the true-tile funnel on the 100 val frames: repeatability, descriptor-NN precision @6 px, GT-consistent matches and inliers @12 px. If a trained descriptor does not beat the official one there, stop and change the data. Don't run the full protocol.
- **Test once.** `exp.py test` refuses to rerun. Each arm is scored next to `production` (A0 at 30 inliers) and `production_tuned` (A0 at its val-frozen threshold) at the same margin.
  - Swap effect = `best − production_tuned`.
  - With 400 test frames, differences under about 0.3 points are noise; use a paired bootstrap before claiming a win.
  - Keep the > 8σ wrong-answer rate ≤ 0.5%.
- **Same tuning budget for every arm:** the 8-setting grid (`exp.py` `SETTINGS`) plus `min_inliers` chosen on val.

## Files

| file | what |
|---|---|
| `fre/camsim.py` | drone-camera simulation + production query preparation / geometry + exact GT homography |
| `fre/sites.py` | 100/400 split, exclusion zone, camera model (val metadata), on-the-fly `SimDataset`, cached val pairs, `check` |
| `fre/thermal.py` | optical → thermal-looking synthesis and the production percentile stretch |
| `fre/prodgeom.py` | production matching geometry (`fine_sweep/live.py`) with margin / upsample overrides |
| `fre/feats.py` | `FeatNet`: DISK / ALIKED / SIFT, `frozen / adapter / full`; frozen output = official output (tested) |
| `fre/descloss.py`, `fre/lgtrain.py` | stage-1 InfoNCE; stage-2 GT assignment, training forward through lightglue's modules, losses |
| `fre/fakemap.py` | procedural map for tests / laptop smoke runs only (`FRE_FAKE_MAP=1`) |
| `train.py` | `sites`, `desc`, `lg`, `valdesc` (resumable; `runs/<name>/{config.json, log.jsonl, last.pt, best.pt}`) |
| `exp.py` | arms on `../fine-retrieval-ablation/ablate.py` (`run / select / test / report`) with the 100/400 split, plus `gate` |
| `run_kratos.sh` | the pipeline as resumable steps |
| `tests/test_fre.py` | 16 tests (CPU): `prepare_raw` == production `prepare`, exact GT H across altitudes ± metadata errors, query GSD follows altitude, exclusion never violated, stratified 100/400 split, adapter = official at init, gradients only where intended, CLI smoke for both stages |

## Running on kratos

```bash
cd ~/SocialDivine && git fetch && git checkout fine_retrieval_exp
tmux new-session -d -s fre "bash coarse-retrieval-explore/fine_retrieval_exp/run_kratos.sh all; exec bash"
tail -f coarse-retrieval-explore/fine_retrieval_exp/results/logs/run_kratos.log
```

**Steps** (each can be run on its own):

| step | what it does |
|---|---|
| `setup` | lightglue + weights, tests |
| `sites` | split (commit `splits/`), exclusion zone, camera model, 300-sample check; **read `runs/sites/check.json`** |
| `gate0` | official baselines: synthetic gate and true-tile funnel |
| `train` | stage 1 DISK / ALIKED; stage 2 on the official descriptors (SIFT / DISK / ALIKED); stage 2 on the stage-1 descriptors |
| `gate1` | funnel for the trained arms next to the official ones; **read before `tune`** |
| `tune` | A0 at the margins plus `m0.05_g0.50`, and every arm × 8 settings, on the 100 val frames |
| `select` | freeze `arm_default` / `safe` / `best` per (arm, margin) on val; A0 first |
| `test` | 400 test frames, once per frozen (arm, margin) |

**Knobs:**
- `GPU`, `DESC_STEPS` / `LG_STEPS` (default 20k at batch 8; check `s_per_step` in `log.jsonl`);
- `MODES="adapter full"`, `MARGINS`, `BUFFER_M`.
- Pairs are rendered on the fly by `--workers` DataLoader processes (default 6). Raise it if `s_per_step` is CPU-bound.

**Outputs:** `runs/` and `results/` are git-ignored (map renders, checkpoints, caches); `frozen/` and `splits/` are tracked.

## Not done here (FIXES.md §9.1, still open)

- MatchAnything-ELoFTR / MINIMA-RoMa arms.
- High-altitude diagnosis.
- Refinement pass.
- DISK → ALIKED fallback.
- Jetson latency.
- Final evaluation is offline: package the winning weights; don't fetch them from torch hub at run time.
