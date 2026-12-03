# SocialDivine

> [!WARNING]
> **Orin issues (2026-12-03, pipeline at `disk-lg-jetson` a9bafb1 / PR #13): status on branch `fix-orin-issues`.**
> Evidence: the PR from `fix-orin-issues` into `disk-lg-jetson` (Orin + kratos runs, frame-level identity, diagnostics).
> 1. **FIXED: one wrong answer per dev set** (real400 `269b691d…`, syn800 `syn_000600`, both stage-3 XoFTR fallback).
>    `FALLBACK_PNP_VETO` (on): a fallback pick is answered only if PnP on its inliers passes the existing T6 gates.
>    Chosen on tune100 only. Orin: real400 2925 → 2945, syn800 → 0 wrong; kratos test400/syn800 unchanged (2984 / 7796,
>    0 wrong, identical frame by frame).
> 2. **DIAGNOSED, MITIGATED: rare Orin stalls.** Root cause: single NVMe reads on the Orin's SSD (WD Green SN350) that
>    complete only after 20–24 s (`/proc/diskstats`; thread in D state in `wait_on_page_bit_common`, CPUs idle, 3–4 GB
>    free, no kernel timeout). Not memory pressure or throttling. `PYRAMID_IN_RAM` (on, +3 GB RAM) keeps the pyramid
>    (DSMAC discs, rerank tiles, coarse crops: both caught stalls) off the disk during frames; fine-crop GeoTIFF reads
>    can still wait on the drive (an SSD/APST question for the hardware, not fixable in code).
> 3. **FIXED: memory climb; NvMap ENOMEM messages depend on `PYRAMID_IN_RAM`.** The climb was torch's cuFFT plan cache
>    (+9 plans per frame, `CUFFT_PLAN_CACHE_MAX` 32) and cached GPU blocks (`CUDA_EMPTY_CACHE_MB` 2048). NvMap lines come
>    from one 640 MB stage-2 U-Net allocation at high altitude that the caching allocator retries (recovered, answers
>    identical): 0 with the pyramid memory-mapped, 4 frames per real400 with `PYRAMID_IN_RAM` (3 GB less free memory).
>
> **To test: the `COARSE="h_heldout"` profile (PR #15, opt-in, off by default).** Only a kratos smoke has been run
> on the dev-area store: 20 frames gave 154 points with 0 wrong, and 10 frames with T9 gave 92 points. Still to do:
> build the full-map hh store (`code/preprocess` with `COARSE=h_heldout`, about 2.9 GB per weight variant), copy it to
> the Orin, then run real400 and syn800 on the Orin and on kratos, alone and with T8/T9/T10. Check points, wrong
> answers, timing and memory against the default coarse stage. Recall on our map is 0.906 for h_heldout vs 0.934
> for the default.

Thermal UAV image localisation on a satellite map, for a Jetson Orin NX at 15 W. **The submission is
`submission/`** (code, Docker environment, test scripts). The `geoloc/` prototype further down is the
early foundation and is not used by the submission.

## The submission: what changed since the mid-term (frozen 7 Nov 2026)

Three changes. Everything else is as at the mid-term.

| Change | Setting (`submission/code/sd/settings.py`) | Why |
|---|---|---|
| Centred DINOv3 descriptors | `CENTRE_DESCRIPTORS = True` | The query token has the thermal mean of the 60 tuning frames subtracted (`code/sd/thermal_mean.json`, a fixed file). Each tile token has its level's mean subtracted (`preprocess/sat_means.npz`, written by `code/preprocess`). Both are then re-normalised. The right tile reaches the top 8 more often: 27.3 → 33.6 %. |
| XoFTR in fp16 | `XOFTR_BACKEND = "autocast_fp16"` | Half the time per candidate on the Orin (0.95 vs 1.91 s), and no accuracy loss (868 vs 732 points at K = 8). |
| 16 candidates per image | `TOP_K = 16` (was 8) | Possible only with fp16. Worst image on the Orin is 23.6 s, under our 24 s deadline. |
| Accept threshold | `MIN_INLIERS = 40` (**unchanged**) | See "The threshold T" below. |

**Result.** On the 440 held-out frames (prior moved up to 5 km, GPU workstation, no time limit) this scores
**1212 points, 130 answered, 0 wrong**. The mid-term pipeline scored 720 on the same frames.

On the Orin, in the real container at 15 W, the run was stopped after 335 of the 440 frames. It scored 874
points with 0 wrong; the same frames on the workstation gave 900, a statistical tie. Time per image: median
17.6 s, worst 23.7 s, none over 24 s.

Evidence for every number: `submission/results/README.md` (git-ignored, because it holds dev-set data).
Scripts are named after the report section they back: `submission/scripts/README.md`.

## The threshold T (`MIN_INLIERS`): 40 or 29-30?

A candidate is accepted only if its homography has at least T inliers. A wrong answer costs -20 points and a
refusal costs 0, so T trades answers against risk.
- **T = 40 is the frozen default.** It has given 0 wrong answers in every run.
- **T around 26-30 answers about 15 % more frames.** It risks about one wrong answer per 440-500 frames.

| Run (points, wrong answers in brackets) | T = 40 | T = 30 | T = 29 | T chosen elsewhere |
|---|---|---|---|---|
| Frozen design, 440 held-out, workstation, every candidate scored | 1228 (0) | 1406 (0) | 1422 (0) | T from the 60 tuning frames: **T = 26** (plateau 22-28), 1442 (1) |
| Same, 2-fold: T chosen on one half, scored on the other, 20 splits | | | | median 1412 (1); chosen T 24-32 |
| Frozen design, Orin harness, first 335 held-out frames | 874 (0) | 976 (0) | 992 (0) | 2-fold median 972 (1) |
| Mid-term image, raw dev set (prior = truth), 500 frames | 760 (0) | 854 (0) | 834 (**1**) | |

Read it this way:
- 29-30 gains about 100-200 points per 440 frames over 40.
- The first wrong answers appear between 26 and 29, depending on the run.
- One wrong answer costs 20 points, and the final data may behave differently from the dev set.
- The choice is the team's (the final tests are run on the Jetson). Nothing needs rebuilding either way.

**Test another T without changing the frozen code.** In a *test copy* of `submission/code/`, add:

```json
{"MIN_INLIERS": 29}
```

as `code/overrides.json`. `settings.py` loads it at start-up, and the container sees it because it mounts
`code/`. Never leave that file in the frozen submission unless the team decides to change T.

**Or replay any T from a run you already have** (exact for T up to 120; no re-run):

```bash
python3 submission/scripts/4-4_table_9_threshold_repro.py <harness --out folder> --T 40,30,29
#   also accepts a diagnose_stages.py frames.csv; --tune <run> picks T on the tuning frames
```

## Docker setup and tests on the Jetson

The team image holds only the environment. The harness mounts `code/`, `models/` and `preprocess/` at run
time, so **code and weight changes need no rebuild**. The frozen changes add no dependencies, so the existing
`team0000:mid1` image runs them.

1. **Base image** (once; from the organisers' kit, `team_kit/` on the Jetson):
   ```bash
   sha256sum uav-geoloc-base_jp6-arm64.tar.gz      # compare with base/published.json
   docker load -i uav-geoloc-base_jp6-arm64.tar.gz
   python3 tools/freeze.py --check-base             # prints BASE OK
   ```
2. **Assets** (code/XoFTR and models/ are not in git), from `submission/`:
   ```bash
   ./setup_assets.sh /home/box/SocialDivine         # fills code/XoFTR, models/dinov3, models/xoftr
   ```
3. **Team image** (only when `requirements.txt` changes; needs `docker buildx`):
   ```bash
   ./build_image.sh team0000:dev                    # build, GPU check, solution imports + model load
   ```
4. **Preprocess and test with the organisers' harness** (15 W mode; one GPU job at a time):
   ```bash
   python3 <team_kit>/harness/evaluate.py --image team0000:dev \
       --code submission/code --models submission/models --preprocess submission/preprocess --run-preprocess \
       --map <map dir> --dataset <folder with images/ and metadata.csv> [--limit 5]
   ```
   `--run-preprocess` runs `code/preprocess` inside the container first. That builds the tile index and writes
   `sat_means.npz`; on the dev map it takes about 3 min on a workstation GPU. Leave the flag out to reuse
   `preprocess/`. The run folder gets `score.json`, `results.csv`, `timing.csv`, `runtime_profile.csv` and
   `serve.stderr.log` (every candidate tried, which is what the T replay reads).
5. **Freeze** (the submission itself; check `code/overrides.json` is absent first):
   ```bash
   python3 <team_kit>/tools/freeze.py submission --image team0000:mid1 --team 0000
   ```

Smoke-tested on the Orin, 8 Nov 2026: see "Smoke tests" below.

### Smoke tests (Jetson Orin NX, 15 W, committed code `7367b5d`, image `team0000:mid1`, 8 Nov 2026)

| Test | Result |
|---|---|
| Harness with `--run-preprocess`, 5 held-out frames | `code/preprocess` ran in the container in 816 s and wrote `sat_means.npz`. Its tiles and tokens are bit-identical to the mid-term index. Serve: READY in 11.5 s, worst image 18.2 s, peak memory 6.9 GB. |
| Harness, 6 frames chosen to flip between T = 40 and T = 29, default T = 40 | 2 of 6 answered (the 2 controls), 20 points |
| Same 6 frames with `code/overrides.json` `{"MIN_INLIERS": 29}` | 6 of 6 answered, 56 points, 0 wrong. The replay of the T = 40 run at T = 29 gives the same 56 points, so the override works in the container. |
| Unit tests (`submission/tests`) in `~/uav_env` | 9 passed, 1 skipped (it needs the team preprocessor folder, not on this branch) |
| Native profiling chain (`scripts/jetson_ablations/profile_run.py`), 3 frames | 16.4-18.0 s per image: XoFTR 13.7 s for 16 candidates, crop rendering 2.3-4.1 s, DINOv3 0.11 s |

Not run here: the full 440-frame harness run of the frozen code (that is the final test on the Jetson).

## Early prototype (`geoloc/`)

Tiling, descriptor storage, coarse retrieval and fine coordinate mapping. This is the data-independent
foundation, not an operational thermal localiser, and not part of the submission.

## Setup and checks

Requires Python 3.10 or newer. From the repository root:

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
python -m geoloc.demo --config config.yaml --output artifacts/demo
```

`make test` and `make demo` provide equivalent shortcuts where Make is installed.
Installation may access the network; the demo itself performs no downloads.

The demo writes a synthetic north-up map (`synthetic_map.npz` and its JSON
georeferencing), a per-cell binary descriptor index, and `summary.json` beneath
the ignored `artifacts/demo/` directory. It uses random descriptors and reuses
one tile vector as its query. Success verifies storage, ranking and tile IDs;
it says nothing about real IR-to-EO accuracy. Repeating the same command opens
the compatible existing index. Use a new output directory after changing config;
incompatible indexes are rejected instead of overwritten.

## Implementation map

| Module | Responsibility |
|---|---|
| `geoloc/config.py` | Validated configuration, log-scale level selection and search radius |
| `geoloc/geometry.py` | Pixel-centre/metric transforms and final WGS84 conversion |
| `geoloc/tiling.py` | Tile grid, centre ownership and masked/padded windows |
| `geoloc/store.py` | Batched fp16 descriptor shards, manifest compatibility and radius loading |
| `geoloc/retrieve.py` | CPU exact cosine ranking and coverage-aware translation NMS |
| `geoloc/contracts.py` | North-up nadir output contract and satellite encoder interface |
| `geoloc/score.py` | Reference sigma, inclusive score boundaries and geodesic error |
| `geoloc/synthetic.py` | Reproducible synthetic map pixels and validity mask |

See [plan.md](plan.md), especially ADR-012, for the design and
[WORK_LOG.md](WORK_LOG.md) for completed work, assumptions and pending integration.

## Deployment status

`Dockerfile` is a scaffold with the synthetic demo as its default command.
It requires the organisers' actual base image through `JETSON_BASE_IMAGE`.
The base image, Python compatibility, ARM dependency builds and Jetson execution
have not been validated. This is not yet the competition submission container.
Orthorectification, production COG pyramids, model adapters, fine matching,
verification integration and the final batch entry point remain pending.
