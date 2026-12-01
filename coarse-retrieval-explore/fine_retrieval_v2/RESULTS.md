# Fine Retrieval v2 — Verified Results Summary

> [!IMPORTANT]
> **Reporting Rules**
> - **Points Scale (`[−20.0, +10.0]` per query frame, 30-point span):** `+10` within `1σ`, `+6` within `2σ`, `+3` within `4σ`, `0` for no answer or `4–8σ`, and `−20` for any wrong answer (`> 8σ`). All scores below are **average points per frame** over the 180 tuning frames (`360` candidate-list runs = `H_heldout` + `I_heldout` at 32 candidates, `first_accepted`).
> - **Primary Baseline (`SP+LG`):** SuperPoint + MINIMA-LightGlue (`A0`) — legacy production (`m0.50`: `2.953` @ `t=30`, `3.344` @ best `t=8`), same margin (`m0.10`: `3.880` @ `t=30`), and tuned-margin best (`m0.05_g0.50`: `4.672` @ `t=30`, `5.050` @ best `t=12`). Zero-Shot DISK + Official LightGlue (`F_disk`: `5.114` / `5.203`) is also shown for stage-by-stage context.
> - **True-Tile Matching Metric:** Count and percentage of frames with **non-zero true-point inlier matches (`inl_gt12 > 0`)** out of 175 paired tuning frames (directly tracking the zero-inlier failure mode that motivated switching from SuperPoint to DISK).
> - **Safety & Jetson Guards:** `wrong ≤ 0.5%` (`safe_thr`); Jetson Orin NX 15 W must run `≥ 16` candidates within `24 s` (zero latency downgrades).

---

## 1. Average Points per Frame (`[−20, +10]` Scale) — Deltas Against `SP+LG`

| Model & Milestone | Margin & Safe Threshold | **Avg Points** *(`[−20, +10]`)* | **Δ vs `SP+LG` Prod (`2.953`)** | **Δ vs `SP+LG` Same `m0.10` (`3.880`)** | **Δ vs `SP+LG` Tuned Best (`5.050`)** | Answered | Wrong (`> 8σ`) | `≤ 1σ` (`+10`) | Latency (`ms/cand`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SP+LG` Prod (`A0`)** | `m0.50`, `t=30` (`best t=8`) | **`2.953`** *(`3.344`)* | *baseline* | `-0.927` | `-2.097` | `35.3%` | `0.00%` | `22.5%` | `74 ms` |
| **`SP+LG` Same Margin (`A0`)** | `m0.10`, `t=30` | **`3.880`** | `+0.927` | *baseline* | `-1.170` | `46.9%` | `0.00%` | `28.9%` | `60 ms` |
| **`SP+LG` Tuned Best (`A0`)** | `m0.05_g0.50`, `t=12` (`t=30`) | **`5.050`** *(`4.672`)* | `+2.097` | `+1.170` | *baseline* | `58.3%+` | `0.00%` | `33.1%+` | `34 ms` |
| **Zero-Shot DISK + Official LG (`F_disk`)** | `m0.10`, `t=15` (`t=30`) | **`5.203`** *(`5.114`)* | `+2.250` | `+1.323` | `+0.153` | `66.7%` | `0.00%` | `36.1%` | — |
| **LightGlue v2 on 67%-Trained DISK @ 33%** | `m0.10`, **`t=80–150`** (`t=30`) | **`6.019`** *(`5.908`)* | **`+3.066`** | **`+2.139`** | **`+0.969`** | `75.0%` | **`0.00%`** *(`0.56%` @ `t=30`)* | **`42.8%`** | **`80.6 ms`** |
| **Control v1 on 67%-Trained DISK @ 67%** | `m0.10`, `t=80–120` (`t=30`) | **`6.250`** *(`5.783`)* | **`+3.297`** | **`+2.370`** | **`+1.200`** | `80.6%` | **`0.00%`** *(`2.50%` @ `t=30`)* | **`43.3%`** | `83.6 ms` |
| **Control v1 on 67%-Trained DISK @ 100%** | `m0.10`, **`t=120`** (`t=30`) | **`6.297`** *(`5.964`)* | **`+3.344`** | **`+2.417`** | **`+1.247`** | **`81.7%`** | **`0.00%`** *(`1.67%` @ `t=30`)* | `42.2%` | **`78.4 ms`** |

---

## 2. True-Tile Coverage: Frames with Non-Zero True-Point Inlier Matches (`inl_gt12 > 0`)

| Model | **Frames with `> 0` True-Point Inliers** | **Δ vs `SP+LG`** | Frames with `≥ 30` True Inliers | `< 300 m` (`46`) | `300–800 m` (`54`) | `800–1,200 m` (`23`) | **`≥ 1,200 m` (`52`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`SP+LG` (`A0`, `m0.30`)** | **`76 / 175` (`43.4%`)** | *baseline (`0`)* | `39 / 175` (`22.3%`) | `27 / 46` (`58.7%`) | `31 / 54` (`57.4%`) | `9 / 23` (`39.1%`) | **`9 / 52` (`17.3%`)** |
| **Zero-Shot DISK + Official LG (`m0.10`)** | `131 / 175` (`74.9%`) | `+55` (`+31.4 pp`) | `114 / 175` (`65.1%`) | `43 / 46` (`93.5%`) | `50 / 54` (`92.6%`) | `13 / 23` (`56.5%`) | `25 / 52` (`48.1%`) |
| **LightGlue v2 on 67%-DISK @ 33% (`m0.10`)** | **`139 / 175` (`79.4%`)** | **`+63` (`+36.0 pp`)** | `131 / 175` (`74.9%`) | `43 / 46` (`93.5%`) | **`53 / 54` (`98.1%`)** | `15 / 23` (`65.2%`) | `28 / 52` (`53.8%`) |
| **Control v1 on 67%-DISK @ 67% (`m0.10`)** | `147 / 175` (`84.0%`) | `+71` (`+40.6 pp`) | **`144 / 175` (`82.3%`)** | `43 / 46` (`93.5%`) | **`53 / 54` (`98.1%`)** | `16 / 23` (`69.6%`) | **`35 / 52` (`67.3%`)** |
| **Control v1 on 67%-DISK @ 100% (`m0.10`)** | **`148 / 175` (`84.6%`)** | **`+72` (`+41.1 pp`)** | `142 / 175` (`81.1%`) | **`44 / 46` (`95.7%`)** | **`53 / 54` (`98.1%`)** | **`16 / 23` (`69.6%`)** | **`35 / 52` (`67.3%`)** |

---

## 3. Zero-Training Extractor & Latency Benchmarks on Kratos

| Modification | Effect vs Zero-Shot DISK (`F_disk`) | Throughput vs `F_disk` | Decision |
|---|---|---|---|
| **FP16 Autocast (`F_disk_fp16`)** | Exact accuracy tie (`0.0` change in true-tile coverage/inliers) | **`1.05×` faster** | Safe latency win for Jetson deployment |
| **3×3 Parabolic Sub-Pixel Peaks (`F_disk_subpx`)** | `+0.0037` descriptor NN precision, `+10` GT matches | **`1.10×` faster** | Enabled in LightGlue v2 (`--subpixel`) |
| **No Score Cut + Sub-Pixel (`F_disk_notr`)** | `+4.3 pp` true-tile accept-like rate at `< 300 m` | Within budget | Candidate for Phase 2 sweep |
| **5-Fold OOF Position Consensus (`consensus.py`)** | Verified leakage-free on tune caches | Negligible CPU cost | Re-evaluate on top of frozen v2 winners |

---

## 4. Pending Milestones

- **LightGlue v2 on 67%-Trained DISK (`67%`, `100%`):** Currently running on Pragyan H100 NVL (`57.7 GB` VRAM, `micro-batch 24`, effective `batch 46`, `12` workers); `67%` ETA `~14:00 IST`, `100%` ETA `~15:00–16:00 IST`.
- **LightGlue v2 on Base Official DISK (`33%`, `67%`, `100%`):** Bootstrapping on Colab `A100 High-RAM` (`fre-colab-2b-r1-r4`); training start `~13:15 IST`.
