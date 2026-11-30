#!/usr/bin/env python3
"""Assemble evidence/ablation_study.csv from tools/ablation.py outputs plus the workstation ablation results.

    python3 build_ablation_csv.py HELDOUT_STOCK.csv HELDOUT_FT.csv EVIDENCE.csv OUT.csv

HELDOUT_STOCK.csv  tools/ablation.py --min-inliers 30 on the Orin harness run of the stock model, 440 held-out frames
                   (search centre moved up to 5 km, perturb_sc.py --seed 1), served at T = 40; with
                   --extra finetuned_dinov3_T40=<fine-tuned run>
HELDOUT_FT.csv     the same on the Orin run of the fine-tuned DINOv3 (LoRA merged, scripts/ft_e2e/)
EVIDENCE.csv       tools/ablation.py --min-inliers 30 on the frozen solution's evidence run (500 dev frames)
The workstation rows (GPU, 440 held-out frames, no time limit) are quoted from scripts/gpu_ablations/ results
(refdata/final_ironing, git-ignored) and the 7 Nov freeze notes; each row says where it comes from.
"""
import csv
import sys

COLS = ["group", "variant", "what_changes", "frames", "platform", "answered", "availability", "points",
        "accuracy", "wrong_minus20", "within_1sigma", "median_err_m", "p90_err_m", "source"]

DESC = {
    "full": "the run as served",
    "retrieval_only": "no fine matching: answer with the top DINOv3 tile, always 'match'",
    "no_reject": "fine matching kept, reject step removed: best candidate, always 'match'",
    "top1": "only the first retrieval candidate goes to XoFTR (shipped: 16)",
    "top3": "only the first 3 retrieval candidates go to XoFTR (shipped: 16)",
    "inliers_only>=30": "reject on the inlier count alone (no scale / rotation / inside / prior checks)",
    "without_ratio_check": "inlier-ratio check removed (it is off in the shipped settings)",
    "without_scale_check": "homography scale check (0.7-1.4) removed",
    "without_rot_check": "rotation check (<= 30 deg) removed",
    "without_inside_check": "'UAV inside the crop' check removed",
    "without_prior_check": "'answer within 5.5 km of the search centre' check removed",
}


def rows_from(path, group, frames, platform, source, keep=None, rename=None):
    out = []
    for r in csv.DictReader(open(path, newline="")):
        v = r["variant"]
        if keep and not any(v == k or v.startswith(k) for k in keep):
            continue
        name = (rename or {}).get(v, v)
        what = DESC.get(v, "")
        if v.startswith("inliers>="):
            t = v.split(">=")[1]
            what = f"reject threshold MIN_INLIERS = {t}" + (" (shipped)" if t == "30" else "")
        elif v.startswith("without_ratio,"):
            what = f"no ratio check, MIN_INLIERS = {v.split('>=')[1]}"
        out.append({"group": group, "variant": name, "what_changes": what, "frames": frames, "platform": platform,
                    **{k: r[k] for k in ("answered", "availability", "points", "accuracy", "wrong_minus20",
                                         "within_1sigma", "median_err_m", "p90_err_m")},
                    "source": source})
    return out


def main(stock, ft, evid, out):
    orin = "Orin NX 16 GB, 15 W, harness"
    ho = "440 held-out, prior moved <= 5 km"
    rows = []
    rows += rows_from(evid, "A. evidence run (frozen solution)", "500 dev (prior as given)", orin,
                      "evidence/results.csv (this ZIP); variants replayed from its serve log with tools/ablation.py",
                      rename={"full": "frozen_solution"})
    rows += rows_from(stock, "B. components and reject step", ho, orin,
                      "harness run of the stock model at T = 40; variants replayed from its serve log "
                      "(tools/ablation.py, exact for these decisions)",
                      rename={"full": "served_at_T40"})
    rows += rows_from(ft, "C. fine-tuned DINOv3 (end to end)", ho, orin,
                      "harness run with the LoRA merged into DINOv3 (scripts/ft_e2e/run_e2e.sh), same frames as B",
                      keep=["full", "inliers>=30", "top1", "top3"],
                      rename={"full": "finetuned_served_at_T40", "inliers>=30": "finetuned_inliers>=30",
                              "top1": "finetuned_top1", "top3": "finetuned_top3"})
    for r in rows:
        if r["variant"] == "finetuned_dinov3_T40":
            r.update(group="C. fine-tuned DINOv3 (end to end)", what_changes="fine-tuned DINOv3, as served at T = 40")
    ws = "GPU workstation, no time limit"
    q = "scripts/gpu_ablations (refdata/final_ironing/results), 7 Nov freeze notes"
    def w(variant, what, points="", wrong="", note=""):
        rows.append({"group": "D. workstation design ablations", "variant": variant, "what_changes": what,
                     "frames": "440 held-out, prior moved <= 5 km", "platform": ws, "points": points,
                     "wrong_minus20": wrong, "source": q + (f"; {note}" if note else "")})
    w("midterm_pipeline", "no centring, XoFTR fp32, TOP_K 8, T = 40", 720, 0)
    w("centred_fp16_k16_T40", "centred descriptors + XoFTR fp16 + TOP_K 16 (served design), T = 40", 1212, 0,
      "every candidate scored: 1228 at T = 40")
    w("centring_retrieval", "centred DINOv3 descriptors (query minus thermal mean, tile minus level mean)", "", "",
      "right tile in the top 8: 27.3 % -> 33.6 % (retrieval only)")
    w("xoftr_fp16", "XoFTR autocast fp16 instead of fp32", "", "",
      "Orin time per candidate 0.95 s vs 1.91 s, no accuracy loss; this is what allows TOP_K 16 within the 24 s budget")
    w("T30_workstation", "MIN_INLIERS 30, every candidate scored", 1406, 0)
    w("T29_workstation", "MIN_INLIERS 29, every candidate scored", 1422, 0)
    w("T26_tuned_on_60", "MIN_INLIERS chosen on the 60 tuning frames (T = 26)", 1442, 1)
    rows.append({"group": "E. mid-term baseline (previous freeze)", "variant": "midterm_freeze_T40",
                 "what_changes": "no centring, XoFTR fp32, TOP_K 8, T = 40", "frames": "500 dev (prior as given)",
                 "platform": orin, "points": 760, "wrong_minus20": 0,
                 "source": "harness --submission run of the 7 Nov mid-term freeze (sd_test/h_full_clean); "
                           "same image replayed at T = 30: 854 (0 wrong), T = 29: 834 (1 wrong)"})
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=COLS)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in COLS})
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
