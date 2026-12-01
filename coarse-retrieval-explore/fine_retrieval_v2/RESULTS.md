# Fine Retrieval v2 — Verified Results Summary

> [!IMPORTANT]
> **Reporting Rule:** Every trained result below is reported strictly as a **delta (`trained − F_disk`)** against zero-shot DISK + official LightGlue (`F_disk`) on the same 180 tune frames (`m0.10`, `s0`).
> - **Gate 1b:** `Δ inl_gt12 > 0`
> - **Wrong-Answer Safety Guard:** `wrong ≤ 0.5%` (`safe_thr`)
> - **Jetson Orin NX 15 W Budget:** `≥ 16` candidates within `24 s` (zero latency downgrades)

---

## 1. Verified LightGlue v1 Milestone Results (Deltas vs `F_disk`)

| Run | Milestone | Δ `inl_gt12` (Overall) | Δ `inl_gt12` (`≥1200 m` Med) | Δ pts (`thr=30`) | Δ pts (`thr=120`) | Δ pts (`thr=220`, Safe) | Gate 1b |
|---|---|---:|---:|---:|---:|---:|:---:|
| **LightGlue v1 on 67%-Trained DISK (Control)** | 33% (`p33`) | **`+145.0`** | **`+229.5`** | `+0.494` *(3.06% wrong — fails ≤0.5%)* | **`+0.967`** *(0.56% wrong; `+2.43` at `≥1200 m`)* | **`+0.744`** *(`0.00%` wrong — passes ≤0.5%)* | **PASS** |
| **LightGlue v1 on 33%-Trained DISK** | 33% (`p33`) | `+135.0` | *Beaten by 67%-Trained DISK by up to `+24.6` at `≥1200 m`* | — | — | — | **PASS** |

### Key Takeaways Driving LightGlue v2
1. **67%-Trained DISK strictly dominates 33%-Trained DISK** across every altitude band (up to `+24.6` more median inliers at `≥1200 m`), so v2 pairs its trained-descriptor arm with `ckpt_p67.pt`.
2. **Wrong-answer calibration is the main remaining gap in v1:** At `thr=30`, v1 produces `3.06%` wrong answers (and `0.56%` at `thr=120`), forcing a conservative `thr=220` (`0.00%` wrong, `Δ pts = +0.744`) to stay inside the `≤ 0.5%` safety guard. Adding `--p-neg 0.25`, `--crop 768 --crop-shift-frac 0.40`, `--max-kp-train 2048`, `--subpixel`, `--zero-pad`, and `--thermal-aug-v2` in v2 directly targets lower false accepts without sacrificing the `+229.5` high-altitude inlier gain.

---

## 2. Zero-Training Extractor & Latency Benchmarks on Kratos (Deltas vs `F_disk`)

All zero-training upgrades below were benchmarked on Kratos against baseline FP32 `F_disk` on the same 180 tune frames (`m0.10`, `s0`):

| Zero-Training Modification | Accuracy Delta vs `F_disk` | Latency / Throughput vs `F_disk` | Decision |
|---|---|---|---|
| **FP16 Autocast** (`F_disk_fp16`) | Exact accuracy tie (`Δ inl_gt12 = +0.0`) | **`1.05×` faster** | Safe latency win for Jetson deployment |
| **Sub-Pixel Peak Refinement** (`F_disk_subpx`) | **`+0.0037` `Δ nnprec6`**, **`+10` `Δ match_gt12`** | **`1.10×` faster** | Enabled in LightGlue v2 (`--subpixel`) |
| **No Score Cut + Sub-Pixel** (`F_disk_notr`, `det_thr=-1e9 + subpixel`) | **`+18.5` `Δ inl_gt12`**, **`+4.3 pp` accepts at `<300 m`** | Within budget | Strong low-contrast / `<300 m` candidate |
| **5-Fold OOF Position Consensus** (on zero-shot `F_disk`) | Verified with strict 5-fold out-of-fold cross-validation on tune frames (zero training, zero leakage) | Negligible CPU post-processing | Orthogonal post-matcher boost; re-evaluate on top of frozen v2 winner |

---

## 3. LightGlue v2 Runs (Deltas vs `F_disk`)

Updated as 33%, 67%, and 100% milestones land on Drive (`MS_*.json` + `frames_*.csv`):

| Run | Pct | Δ `nnprec6` | Δ `match_gt12` | Δ `inl_gt12` | Δ `inl_gt12` (`≥1200 m`) | Δ pts (`thr=30`) | Δ pts (`safe_thr`, wrong ≤ 0.5%) | `safe_thr` | `ms/cand` | Gate 1b |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **LightGlue v2 on Base Official DISK** | 33% | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| **LightGlue v2 on Base Official DISK** | 67% | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| **LightGlue v2 on Base Official DISK** | 100% | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| **LightGlue v2 on 67%-Trained DISK** | 33% | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| **LightGlue v2 on 67%-Trained DISK** | 67% | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| **LightGlue v2 on 67%-Trained DISK** | 100% | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| **LightGlue v1 on 67%-Trained DISK (Control)** | 67% | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| **LightGlue v1 on 67%-Trained DISK (Control)** | 100% | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

> Live 10-minute telemetry and newly landed milestones are mirrored automatically to Drive at `gdrive:socialdivine/fre/results/milestones/LIVE_STATUS.md`.
