#!/usr/bin/env python3
"""N7: replay the early stop (STRONG_INLIERS) from the logged candidates, no GPU.

serve tries candidates in rank order and stops after the first one that passes the checks with >= S inliers; the
answer is the best tried candidate by (passes, inliers). Replayed from fine_detail (all top-8 candidates, no
deadline) at the frozen MIN_INLIERS = 40, for the deployed and the centred run. Writes results/n7_early_stop.md.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))  # repo root
WORK = os.environ.get("FI_WORK", os.path.join(ROOT, "refdata", "final_ironing"))  # data + results (git-ignored)
sys.path.insert(0, os.path.join(ROOT, "submission", "scripts"))
import altitude_threshold as at  # noqa: E402

RUNS = {"deployed": os.path.join(ROOT, "refdata", "diagnostics", "heldout440", "frames.csv"),
        "centred": os.path.join(WORK, "results", "fine_centred", "frames.csv")}
T = 40


def replay(frames, S):
    pts = wrong = tried = 0
    for f in frames:
        best, n = None, 0
        for c in sorted(f["cands"], key=lambda c: c["rank"]):
            n += 1
            ok = not c["other"] and c["inliers"] >= T
            if best is None or (ok, c["inliers"]) > (best[0], best[1]["inliers"]):
                best = (ok, c)
            if ok and c["inliers"] >= S:
                break
        p = at.pts_sigma(best[1]["es"]) if best and best[0] else 0
        pts += p
        wrong += p == -20
        tried += n
    return pts, wrong, tried / len(frames)


def main():
    L = ["# N7: early stop replay (MIN_INLIERS 40, top-8 candidates, no deadline)", "",
         "| run | stop at S inliers | points | wrong | candidates tried per frame (mean) |", "|---|---|---|---|---|"]
    for name, p in RUNS.items():
        if not os.path.isfile(p):
            continue
        fr = at.load(p)
        for S in (40, 60, 90, 120, 10 ** 9):
            pts, w, n = replay(fr, S)
            L.append(f"| {name} | {'never' if S > 1e6 else S} | {pts} | {w} | {n:.2f} |")
    with open(os.path.join(WORK, "results", "n7_early_stop.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
