# Experiments at a glance (coarse-retrieval-explore, Pokhran)

One page for anyone joining. IDs below are the names used in every table; each is given with its full name.

## Splits

- Protocol: CAEVL (`scripts/make_devset.py --protocol caevl`): `perturb_sc` priors, seed 0, blocks of 30 frames, **180 tune / 320 test**.
  The frame lists with md5 checks are `configs/splits/caevl/frames_tune.txt` and `frames_test.txt`.
- Physical folders: `processed_data/devset/tune180/` and `processed_data/devset/test320/` (real file copies made by `make_devset.py --materialise`; md5-checked against the source and asserted disjoint).
- "Tuned on 180" means every choice (aspect, fusion weights, VLAD layer / clusters, DSMAC variant, rerank signals, fusion kind, depth N) was picked on the tune frames; test frames are scored once with the frozen choice.
- Caveat: many test frames have a near-duplicate tune frame (same place, similar altitude); only global hyperparameters are tuned.

## Metric

- **R@k**: a hit when a candidate lies within half a tile of the true footprint centre, after NMS at half a tile (the serve rule). R@k = fraction of frames with the first hit at rank <= k.
- **Median rank**: median first-hit rank over all frames (no hit counts as infinity).
- **Pool upper bound**: fraction of frames with any hit in the pool (fusion-sweep pools are the top 128). Frames with no hit in the pool are misses at every k; R@k beyond 128 is not reported.

## Group IDs

| ID | Full name |
|---|---|
| `p0_cls_cover` | DINOv3 CLS, centred (shipped baseline) |
| `f3v2_fused_grid` | DINOv3 CLS + DINOv3 VLAD fused, grid-reranked |
| `c0_W` | CAEVL global, centred |
| `c1_W` | CNN-VLAD over CAEVL conv maps |
| `c2_W` | CAEVL global + CNN-VLAD fused (0.75 / 0.25) |
| `c3_W` | CAEVL + DINOv3 VLAD |
| `c4_W` | CAEVL + DINOv3 CLS + DINOv3 VLAD |

`W` is the CAEVL checkpoint: `all` = trained on all scenes (self-supervised, map tiles only, incl. test search discs); `heldout` = trained without any tile overlapping a dev search disc. Frozen configs: `configs/caevl/frozen/<id>.json`; `c2_all` = CAEVL 0.75 + CNN-VLAD conv4 c16 0.25, `c2_heldout` = CAEVL 0.75 + CNN-VLAD conv3 c64 0.25, both native at cover level.

**`+dsmac`** (`<id>+dsmac`): the config followed by DSMAC, variant chosen on tune (`scripts/rerank_dsmac.py`):

- `base`: the config's own order
- `dsmac`: full-disc DSMAC peaks alone
- `il_k`: interleave, the first k pipeline candidates and the first k DSMAC peaks alternately, then the rest of the pipeline order, NMS (`il_8` for c2)
- `rr_a<alpha>_n<N>_r<r>`: score re-rank of the top N by alpha * z(pipeline score) + (1 - alpha) * z(DSMAC best within window r tiles)

**DSMAC** = FFT orientation correlation of the north-up thermal preview against a map render over the whole search disc; its peaks give position candidates independent of the retrieval.

## Fusion sweep (CFOG / RIFT rerank on top of c2 + DSMAC)

Signals per candidate: `pipe` = -log(pool rank); `cfog` = CFOG orientation-correlation peak (`cfog_z` = its z-score form); `rift` = RIFT inlier count.
Fusions: `rrf` = sum of 1 / (60 + rank); `z` = equal-weight per-frame z-sum; `zw` = z weights on a 0.1 simplex grid fitted on tune (objective R@16 + R@32, then R@8). `single` = one signal's order. Missing values count as the minimum of the reranked slice; ties keep pool order.
`N` = rerank depth (16, 32, 64, 128): only the top N of the pool is reordered.

Rows `<row>_<W>`, each selecting its own best variant on tune from its allowed signals:

| row | Full name | pool | signals |
|---|---|---|---|
| `A_W` | c2: CAEVL+CNN-VLAD, pipeline order | c2 base | none |
| `B_W` | c2+DSMAC: CAEVL+CNN-VLAD -> DSMAC interleave | c2 il_8 | none |
| `C_W` | c2+CFOG: CAEVL+CNN-VLAD -> CFOG rerank | c2 base | pipe, cfog |
| `D_W` | c2+RIFT: CAEVL+CNN-VLAD -> RIFT rerank | c2 base | pipe, rift |
| `E_W` | c2+CFOG+RIFT | c2 base | pipe, cfog, rift |
| `F_W` | c2+DSMAC+CFOG | c2 il_8 | pipe, cfog |
| `G_W` | c2+DSMAC+RIFT | c2 il_8 | pipe, rift |
| `H_W` | c2+DSMAC+CFOG+RIFT (full), e.g. `H_heldout` = CAEVL+CNN-VLAD (held-out) -> DSMAC interleave -> CFOG+RIFT+pipeline fusion | c2 il_8 | pipe, cfog, rift |
| `I_W` | c0+DSMAC+CFOG+RIFT (H - I = CNN-VLAD's share) | c0 + its DSMAC variant | pipe, cfog, rift |
| `J_W` | c2+DSMAC, CFOG+RIFT only (H - J = the pipeline score's share) | c2 il_8 | cfog, rift |

A variant uses any non-empty subset of the row's signals that includes all its non-pipe signals. Contributions in the report: H-G (CFOG), H-F (RIFT), H-E (DSMAC), H-I (CNN-VLAD), H-J (pipeline score), B-A (DSMAC alone), E-A (CFOG+RIFT alone), each with a paired sign test.

## Pipeline and what is stored

```
query frame (thermal, native@cover preview)
  |
  v  RETRIEVAL (tile stores on disk, matched by cosine)
  |    CAEVL global store ........ 0.38 GB     CNN-VLAD store ... 0.38 GB (c2 = both, 0.76 GB)
  |    DINOv3 stores (CLS / VLAD tokens; c3, c4, p0, f3v2): 0.38 - 6.8 GB
  |    -> top candidates (pool, NMS at half a tile)
  v  DSMAC (map pyramid, rendered at query time; no per-tile store)
  |    orientation correlation over the search disc -> peaks; base / dsmac / il_k / rr_ variants
  v  CFOG / RIFT (no stored tile features: candidate crops are rendered from the map pyramid and matched at query time)
  |    per-candidate cfog peak / rift inliers -> rrf / z / zw fusion over the top N
  v  final order -> R@1 ... R@128
```

## Where outputs live

- `results/<split>/<id>/` and `results/<split>/<id>+dsmac/`: per-run `frames.csv`, `summary.json` (timings, resources), DSMAC `cache/`; `results/<split>/sweeps/<family>/` tune sweeps. `results/` is git-ignored.
- `configs/caevl/frozen/`: frozen config per family and its `+dsmac` variant; `configs/sweeps/caevl/`: tune sweep specs.
- `RESULTS_caevl.md` (and `.csv`): CAEVL + DSMAC test table, written by `scripts/caevl_report.py`.
- `fusion_sweep/`: code and README; `fusion_sweep/frozen/<row>_<W>.json` frozen fusion choices; `fusion_sweep/results/<split>/` match outputs and CSVs, `fusion_sweep/RESULTS.md` the report (tracked; everything under `results/` is git-ignored raw data).
- Logs: `processed_data/logs/<step>.log` (step output of `kratos_run.sh`), `fusion_sweep/results/<split>/logs/` (match progress, `match.done`).
- `kratos_run.sh` steps: `devset tiles dino caevl sweep freeze dsmac test report` (CAEVL experiment), then `materialise fs_match_tune fs_select fs_match_test fs_test fs_report` (fusion sweep).
