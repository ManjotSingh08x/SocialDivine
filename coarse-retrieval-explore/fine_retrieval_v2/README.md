# Fine Retrieval v2 — LightGlue v2 Workspace

Clean, isolated orchestration, monitoring, and results workspace for the **LightGlue v2** experiments. Core training and evaluation code remains in [fine_retrieval_exp](../fine_retrieval_exp/); this folder houses the v2 Colab driver, Kratos keeper, Kratos live monitor, frozen selections (`frozen/`), and verified delta results ([RESULTS.md](RESULTS.md)).

> **Hard Constraints**
> - **Zero drone images in training:** All training pairs come exclusively from synthetic thermal ↔ optical Cartosat renders.
> - **Deltas-only reporting:** Every trained model result is reported strictly as a **delta (`trained − F_disk`)** against zero-shot DISK + official LightGlue (`F_disk`) on the same 180 tune frames (`m0.10`, `s0`). **Gate 1b** requires `Δ inl_gt12 > 0`; wrong-answer safety requires **`wrong ≤ 0.5%`**.
> - **Git hygiene:** `fine_retrieval_v2/results/` and `fine_retrieval_v2/runs/` are git-ignored; `fine_retrieval_v2/RESULTS.md` and `fine_retrieval_v2/frozen/` stay tracked.

---

## 1. What Changed in LightGlue v2

LightGlue v1 (`33%` milestone on 67%-trained DISK) achieved a massive true-tile inlier gain (`Δ inl_gt12 = +145.0`, `+229.5` at `≥1200 m`), but produced `3.06%` wrong answers at `thr=30` because training contained only positive pairs on centered `512×512` crops. LightGlue v2 addresses every root cause without adding inference cost:

| Change | Flag / Setting | Why It Matters |
|---|---|---|
| Hard-negative wrong-tile pairs | `--p-neg 0.25` | Calibrates matchability on wrong tiles to cut `-20` wrong answers at lower thresholds. |
| Larger crop + spatial shift | `--crop 768 --crop-shift-frac 0.40` | Removes `512 px` center bias and matches realistic coarse-candidate offsets. |
| Full inference keypoint count | `--max-kp-train 2048` | Eliminates train/inference keypoint-density mismatch (`1024 → 2048`). |
| Parabolic sub-pixel refinement | `--subpixel` | Removes DISK integer-pixel quantization (`+0.0037 nnprec6`, `+10 match_gt12`, `1.10×` faster). |
| Zero-padded crops | `--zero-pad` | Prevents border-clamping artifacts and spurious edge keypoints. |
| Stronger thermal augmentation | `--thermal-aug-v2` | Improves robustness to thermal contrast inversions and radiometric drift. |
| Local-disk milestone staging | `FRE_LOCAL_CACHE=/tmp/fre_ms_cache` | Eliminates Drive FUSE stalls/crashes during background milestone evaluations on Colab. |
| Widened acceptance thresholds | Up to `260` inliers + `safe_thr` | Tracks the highest-scoring threshold satisfying **`wrong ≤ 0.5%`** explicitly. |
| Per-query diagnostic CSVs | `frames_<arm>.csv` | Full per-frame diagnostics synced to Drive for paired bootstrap and error analysis. |

---

## 2. Strict Jetson Orin NX 15 W Latency Budget

- **Target:** Process **`≥ 16` candidates within 24 s** on Jetson Orin NX 15 W (`≤ 1500 ms/cand` end-to-end budget).
- **Zero latency downgrades:** Every v2 improvement preserves or improves inference throughput relative to `F_disk` (same DISK + LightGlue architecture; sub-pixel refinement and FP16 autocast are both faster than baseline FP32 `F_disk`).
- **Continuous enforcement:** `ms/cand` is recorded in milestone outputs and surfaced alongside accuracy deltas in [RESULTS.md](RESULTS.md) and the live Kratos dashboard.

---

## 3. Active Option-A Colab Runs

| Run Title | Run ID | Colab Session | Descriptor | Pairs | Recipe |
|---|---|---|---|---|---|
| **LightGlue v1 on 67%-Trained DISK (Control)** | `lg_disk_pilot_p67` | `fre-colab-pilot` | 67%-Trained DISK (`ckpt_p67.pt`) | 300,000 | v1 (`colab_pilot.sh`) |
| **LightGlue v2 on 67%-Trained DISK** | `lg_disk_p67_v2` | `fre-colab-p33` | 67%-Trained DISK (`ckpt_p67.pt`) | 300,000 | v2 (`colab_lg_v2.sh`) |
| **LightGlue v2 on Base Official DISK** | `lg_disk_official_v2` | `fre-colab-2b-r1` | Base Official DISK | 300,000 | v2 (`colab_lg_v2.sh`) |

---

## 4. Kratos Operations (Keeper & Live Monitor)

Both services run directly on Kratos in detached `tmux` sessions so training survives laptop sleep or disconnects:

### Kratos Keeper (`kratos_keeper_v2.sh`)
Guards all 3 Option-A Colab jobs every 10 minutes:
- Verifies **both** `PILOT_DONE_<run>` on Drive **and** `"event": "done"` in `log.jsonl` before marking a job complete (prevents premature crash markers from fooling the keeper).
- If a VM disappears while unfinished, acquires a fresh GPU (`H100 > A100 --high-mem > A100 > G4`), mounts Drive, uploads a unique versioned driver script via `rclone copyto` (zero SSH-to-script race), and resumes from the newest 5% checkpoint on Drive.
- Logs heartbeats and relaunches to `~/.cache/socialdivine_colab_pack/pilot_keeper_v2.log`.

```bash
tmux new -d -s pilot_keeper_v2 'bash ~/social/SocialDivine/coarse-retrieval-explore/fine_retrieval_v2/kratos_keeper_v2.sh'
```

### Kratos Live Monitor (`kratos_monitor.py` / `run_kratos_monitor.sh`)
Polls every 10 minutes directly on Kratos (no SSH hop; uses local `~/bin/rclone`, `~/.local/bin/colab sessions`, `nvidia-smi`, and `pgrep`):
- Tracks Colab VMs, Kratos keeper health, live `log.jsonl`, 5% `last.pt` checkpoints, milestone JSONs (`MS_*.json`), and per-query CSVs (`frames_*.csv` presence & row counts).
- Computes all milestone metrics strictly as **deltas vs `F_disk`** (including `Δ pts_safe` at `wrong ≤ 0.5%` and `ms/cand`).
- Detects anomalies: `PREMATURE_DONE`, `STALL`, `SYNC_LAG`, `VM_MISSING`, `ORPHAN_VM`, `EVAL_HANG`, `KEEPER_DEAD`, `WRONG_RATE_WARN`.
- Atomically writes `results/live_status.md` and `results/monitor_state.json`, and uploads `live_status.md` to Drive.

```bash
tmux new -d -s pilot_monitor 'bash ~/social/SocialDivine/coarse-retrieval-explore/fine_retrieval_v2/run_kratos_monitor.sh'
```

Single read-only poll (for ad-hoc checks):
```bash
python3 ~/social/SocialDivine/coarse-retrieval-explore/fine_retrieval_v2/kratos_monitor.py --once
```

### Kratos Post-Pilot Autopilot (`kratos_post_pilot.sh`) & Reboot Recovery (`kratos_autostart.sh`)
Runs Experiments 4, 5, 6, and 7 automatically on Kratos with zero laptop dependency:
- Auto-recovers any missing 33%/67%/100% milestone evaluation directly on Kratos's RTX 5070 Ti (writing full `frames_*.csv` to Drive).
- Waits until all 3 Option-A runs are genuinely complete (`PILOT_DONE_<run>` + `"event": "done"`), verifies Colab VMs shut down, and syncs all checkpoints/logs/milestones from Drive.
- Runs `analyze_milestones.py`, Phase 2 `sweep.py` tune steps (`settings`, `margins`, `choose`, `refs`, `extras`), 5-fold OOF `consensus.py`, and guarded one-shot `sweep.py test` (only for frozen arms passing Gate 1b, `nadir_outside ≤ 2%`, and `wrong ≤ 0.5%`), mirroring all final frozen JSONs, test CSVs, and `FINAL_SUMMARY.md` to `gdrive:socialdivine/fre/results_pilot/final/`.
- `kratos_autostart.sh` is registered in Kratos's `@reboot` crontab so all three `tmux` services (`pilot_keeper_v2`, `pilot_monitor`, `pilot_post`) automatically resume if Kratos reboots.

---

## 5. Google Drive Layout

| Artifact | Exact Drive Path |
|---|---|
| Per-query diagnostic CSVs | `gdrive:socialdivine/fre/results/milestones/frames_*.csv` |
| Milestone JSONs & gate funnels | `gdrive:socialdivine/fre/results/milestones/MS_*.json`, `gate_*.csv`, `protocol_F_disk.json` |
| Pilot milestone mirror | `gdrive:socialdivine/fre/results_pilot/milestones/` |
| Live Kratos dashboard | `gdrive:socialdivine/fre/results/milestones/LIVE_STATUS.md` |
| Live 5% checkpoints | `gdrive:socialdivine/fre/live/<run>/last.pt` |
| Live training logs | `gdrive:socialdivine/fre/runs/<run>/log.jsonl` |
| Completion markers | `gdrive:socialdivine/fre/runs/PILOT_DONE_<run>` |
