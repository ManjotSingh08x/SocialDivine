#!/usr/bin/env python3
"""Extra accuracy tests on the held-out logs (offline, no GPU). Companion of 4-4_figure_5_threshold_calibration.py.

    python3 4-2_table_5_orin_accuracy.py ACC_DIR --metadata HELDOUT/metadata.csv [--score-py team_kit/harness/score.py]
                              [--out ACC_DIR/analysis] [--seeds 20]

ACC_DIR/runs/<variant>/candidates.jsonl as for 4-4_figure_5_threshold_calibration.py. Tests:
  1 paired per-frame comparison of variants (and calibrated rule vs frozen T=40): frames won each way,
    points difference with a paired bootstrap 95 % interval, exact sign test on the frames that differ;
    "tie" when the interval contains 0 (the harness's own rule)
  2 the official score.py on results.csv written from the replay (points must equal ours; altitude bands)
  3 loss funnel: where every frame is lost (no fit / no correct candidate tried / correct one rejected by
    which check / accepted wrong / accepted right)
  4 recall by rank from the largest-K run, and K replay checked against the real smaller-K run
  5 other accept limits (scale range, max rotation, inlier ratio) calibrated jointly with T, 2-fold
  6 threshold stability over many random splits
Each frame in a CV number is scored with settings calibrated on the other half (never on itself).
"""
import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sibling import load  # noqa: E402
AC = load("4-4_figure_5_threshold_calibration.py", "accuracy_calib")

C, INK, INK2, SURF = AC.C, AC.INK, AC.INK2, AC.SURF
FROZEN = {"T": 40, "R": 1.0, "scale": (0.7, 1.4), "rot": 30.0, "ratio": 0.0, "K": None}
LIMIT_CHECKS = {"inliers", "scale", "rot", "ratio"}  # recomputed from logged values; inside/prior/nofit kept as logged
T_COARSE = list(range(15, 81, 5)) + [90, 100, 120]
SCALES = [(0.7, 1.4), (0.8, 1.25), (0.6, 1.6)]
ROTS = [15.0, 30.0, 45.0]
RATIOS = [0.0, 0.05, 0.1]
ORDER = ["fp32_k8", "fp16_k8", "bf16_k8", "bf16_k12"]
PAIRS = [("bf16_k8", "fp32_k8"), ("fp16_k8", "bf16_k8"), ("fp16_k8", "fp32_k8"), ("bf16_k12", "bf16_k8"),
         ("bf16_k12", "fp32_k8"), ("fp16_k16", "fp16_k8")]
# Jetson ablations (7 Nov queue, stopped before completion): each one changes a single setting of fp16_k8
PAIRS += [(f"fp16_{x}", "fp16_k8") for x in ("up100", "up125", "m035", "ls800", "x840", "dino32")]


def load(path):
    frames = []
    for line in open(path):
        f = json.loads(line)
        if f.get("lat_gt") is None or not f.get("sigma_m"):
            continue
        cands = []
        for k, inl, ratio, scale, rot, fail, lat, lon in f["tried"]:
            fail = fail if isinstance(fail, list) else [fail]
            c = {"rank": k, "inliers": inl, "ratio": ratio, "scale": scale, "rot": rot, "fit": lat is not None,
                 "base_fail": [x for x in fail if x not in LIMIT_CHECKS]}
            if lat is not None:
                c.update(lat=lat, lon=lon, err=AC.haversine_m(lat, lon, f["lat_gt"], f["lon_gt"]))
            cands.append(c)
        f["cands"] = cands
        frames.append(f)
    return frames


def fails(c, rule):
    """Failed checks of a candidate under `rule` (same order as localise.evaluate_matches)."""
    if not c["fit"]:
        return ["nofit"]
    out = []
    if c["inliers"] < rule["T"]:
        out.append("inliers")
    if c["ratio"] < rule["ratio"]:
        out.append("ratio")
    if not rule["scale"][0] <= c["scale"] <= rule["scale"][1]:
        out.append("scale")
    if abs(c["rot"]) > rule["rot"]:
        out.append("rot")
    return out + c["base_fail"]


def decide(f, rule):
    """The pipeline's choice under `rule`: best by (ok, inliers), first wins ties; candidates of rank < K only."""
    best = None
    for c in f["cands"]:
        if rule["K"] is not None and c["rank"] >= rule["K"]:
            continue
        ok = not fails(c, rule)
        if best is None or (ok, c["inliers"]) > (best[0], best[1]["inliers"]):
            best = (ok, c)
    if best is None or not best[0]:
        return None
    b = best[1]
    if rule["R"] > 1.0:
        second = max([c["inliers"] for c in f["cands"] if c is not b and (rule["K"] is None or c["rank"] < rule["K"])
                      and (not c["fit"] or AC.haversine_m(c["lat"], c["lon"], b["lat"], b["lon"]) > AC.SEP_M)] or [0])
        if b["inliers"] < rule["R"] * max(second, 1):
            return None
    return b


def frame_points(f, rule):
    b = decide(f, rule)
    return 0 if b is None else AC.points(b["err"], f["sigma_m"])


def total(frames, rule):
    pts = [frame_points(f, rule) for f in frames]
    return {"points": sum(pts), "answered": sum(1 for f in frames if decide(f, rule) is not None),
            "wrong": sum(p == -20 for p in pts)}


def calibrate(frames, grid):
    scored = [((s["points"], -s["wrong"]), i) for i, r in enumerate(grid) for s in [total(frames, r)]]
    top = max(k for k, _ in scored)
    tied = [i for k, i in scored if k == top]
    return grid[tied[len(tied) // 2]]  # middle of the plateau (grid is ordered by T first)


def grid_T(T_values=None, **fixed):
    return [{**FROZEN, **fixed, "T": T} for T in (T_values or AC.T_GRID)]


def grid_limits():
    return [{**FROZEN, "T": T, "scale": s, "rot": r, "ratio": q} for T in T_COARSE for s in SCALES for r in ROTS
            for q in RATIOS]


def split(frames, seed):
    names = sorted(f["filename"] for f in frames)
    random.Random(seed).shuffle(names)
    half = set(names[: len(names) // 2])
    return [f for f in frames if f["filename"] in half], [f for f in frames if f["filename"] not in half]


def cv_frame_points(frames, grid, seed=0):
    """filename -> points, each half scored with the rule calibrated on the other half; plus the two rules."""
    A, B = split(frames, seed)
    out, rules = {}, []
    for cal, test in ((A, B), (B, A)):
        r = calibrate(cal, grid)
        rules.append(r)
        out.update({f["filename"]: frame_points(f, r) for f in test})
    return out, rules


def paired(pa, pb, n_boot=2000, seed=0):
    names = sorted(set(pa) & set(pb))
    d = [pa[n] - pb[n] for n in names]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choices(d, k=len(d))) for _ in range(n_boot)) if d else [0]
    lo, hi = boots[int(0.025 * (len(boots) - 1))], boots[int(0.975 * (len(boots) - 1))]
    wins_a, wins_b = sum(x > 0 for x in d), sum(x < 0 for x in d)
    m = wins_a + wins_b
    k = min(wins_a, wins_b)
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
    right_a = sum(1 for n in names if pa[n] >= 3 and pb[n] <= 0)
    right_b = sum(1 for n in names if pb[n] >= 3 and pa[n] <= 0)
    return {"frames": len(names), "points_a": sum(pa[n] for n in names), "points_b": sum(pb[n] for n in names),
            "diff": sum(d), "ci95": (lo, hi), "frames_a_better": wins_a, "frames_b_better": wins_b,
            "same": len(names) - m, "a_right_b_not": right_a, "b_right_a_not": right_b, "sign_test_p": round(p, 4),
            "verdict": "tie" if lo <= 0 <= hi else ("A better" if lo > 0 else "B better")}


def funnel(frames, rule):
    """One category per frame. 'correct' = within 4 sigma (>= 3 points)."""
    cats = {"no fit": 0, "no correct candidate tried": 0, "correct tried, rejected": 0,
            "accepted, wrong (> 8 sigma)": 0, "accepted, 0 pts (4-8 sigma)": 0, "accepted, right (<= 4 sigma)": 0}
    rejected_by = {}
    for f in frames:
        cs = [c for c in f["cands"] if rule["K"] is None or c["rank"] < rule["K"]]
        b = decide(f, rule)
        if b is not None:
            p = AC.points(b["err"], f["sigma_m"])
            cats["accepted, wrong (> 8 sigma)" if p == -20 else "accepted, 0 pts (4-8 sigma)" if p == 0
                 else "accepted, right (<= 4 sigma)"] += 1
            continue
        if not any(c["fit"] for c in cs):
            cats["no fit"] += 1
            continue
        good = [c for c in cs if c["fit"] and c["err"] <= 4 * f["sigma_m"]]
        if not good:
            cats["no correct candidate tried"] += 1
            continue
        cats["correct tried, rejected"] += 1
        g = max(good, key=lambda c: c["inliers"])
        key = "+".join(fails(g, rule)) or ("distinctiveness" if rule["R"] > 1 else "lost to a wrong candidate")
        rejected_by[key] = rejected_by.get(key, 0) + 1
    return cats, dict(sorted(rejected_by.items(), key=lambda kv: -kv[1]))


def first_correct_rank(f, k_sigma=4):
    rs = [c["rank"] for c in f["cands"] if c["fit"] and c["err"] <= k_sigma * f["sigma_m"]]
    return min(rs) if rs else None


def official(score_py, frames, rule, metadata, workdir, tag):
    """results.csv from the replay -> the official scorer; returns its json (or an error)."""
    os.makedirs(workdir, exist_ok=True)
    res = os.path.join(workdir, f"results_{tag}.csv")
    with open(res, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "status", "lat", "lon", "confidence"])
        for f in frames:
            b = decide(f, rule)
            w.writerow([f["filename"], "match", f"{b['lat']:.7f}", f"{b['lon']:.7f}", 1.0] if b
                       else [f["filename"], "no_match", "", "", ""])
    # the scorer scores every metadata row: restrict metadata to the frames in this run
    names = {f["filename"] for f in frames}
    rows = list(csv.DictReader(open(metadata)))
    meta = os.path.join(workdir, f"metadata_{tag}.csv")
    with open(meta, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(r for r in rows if r["filename"] in names)
    js = os.path.join(workdir, f"score_{tag}.json")
    p = subprocess.run([sys.executable, score_py, res, meta, "--json", js], capture_output=True, text=True)
    if p.returncode != 0:
        return {"error": p.stderr[-500:]}
    out = json.load(open(js))
    out["_stdout"] = p.stdout
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("acc_dir")
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--score-py")
    ap.add_argument("--out")
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    out = a.out or os.path.join(a.acc_dir, "analysis")
    os.makedirs(out, exist_ok=True)
    rdir = os.path.join(a.acc_dir, "runs")
    found = [v for v in os.listdir(rdir) if os.path.isfile(os.path.join(rdir, v, "candidates.jsonl"))]
    variants = [v for v in ORDER if v in found] + sorted(v for v in found if v not in ORDER)
    data = {v: load(os.path.join(rdir, v, "candidates.jsonl")) for v in variants}
    # only frames every variant has finished, so the pairs compare like with like
    common = set.intersection(*[{f["filename"] for f in fr} for fr in data.values()]) if data else set()
    L = ["# Extra accuracy tests (replays of the Jetson held-out logs)", "",
         f"Variants: {', '.join(f'{v} ({len(data[v])} frames)' for v in variants)}. Paired tests use the "
         f"{len(common)} frames every variant has.", ""]
    J = {}

    # 0. self-check: the generalised replay at the frozen limits == accuracy_calib's replay
    for v in variants:
        old = AC.load(os.path.join(rdir, v, "candidates.jsonl"))
        for T in (10, 40, 80):
            a1 = [AC.decide(f, T) for f in old]
            a2 = [decide(f, {**FROZEN, "T": T}) for f in data[v]]
            same = sum((x is None) == (y is None) and (x is None or (x["lat"], x["lon"]) == (y["lat"], y["lon"]))
                       for x, y in zip(a1, a2))
            assert same == len(old), f"replay mismatch {v} T={T}: {same}/{len(old)}"
    L += ["Self-check: generalised replay == accuracy_calib replay at T = 10/40/80 on every frame: OK", ""]

    # CV per-frame points per variant, for T-only and for T + other limits
    cvT, cvL, rulesT, rulesL = {}, {}, {}, {}
    for v in variants:
        fr = [f for f in data[v] if f["filename"] in common]
        cvT[v], rulesT[v] = cv_frame_points(fr, grid_T())
        cvL[v], rulesL[v] = cv_frame_points(fr, grid_limits())

    # 1. paired comparisons
    L += ["## 1. Paired per-frame comparison (CV-calibrated T for each side)", "",
          "| A vs B | frames | points A | points B | A - B | 95 % CI (paired bootstrap) | frames A better | "
          "frames B better | A right, B not | B right, A not | sign test p | verdict |", "|" + "---|" * 12]
    J["paired"] = {}
    rows_chart = []
    pairs = [(x, y) for x, y in PAIRS if x in data and y in data]
    for x, y in pairs:
        r = paired(cvT[x], cvT[y]); J["paired"][f"{x} vs {y}"] = r; rows_chart.append((f"{x} vs {y}", r))
        L.append(f"| {x} vs {y} | {r['frames']} | {r['points_a']} | {r['points_b']} | {r['diff']} | "
                 f"[{r['ci95'][0]}, {r['ci95'][1]}] | {r['frames_a_better']} | {r['frames_b_better']} | "
                 f"{r['a_right_b_not']} | {r['b_right_a_not']} | {r['sign_test_p']} | **{r['verdict']}** |")
    for v in variants:
        fr = [f for f in data[v] if f["filename"] in common]
        frozen = {f["filename"]: frame_points(f, FROZEN) for f in fr}
        for lab, pts in ((f"{v}: calibrated T vs frozen T=40", cvT[v]), (f"{v}: T+limits vs calibrated T", None)):
            if pts is None:
                r = paired(cvL[v], cvT[v])
            else:
                r = paired(pts, frozen)
            J["paired"][lab] = r; rows_chart.append((lab, r))
            L.append(f"| {lab} | {r['frames']} | {r['points_a']} | {r['points_b']} | {r['diff']} | "
                     f"[{r['ci95'][0]}, {r['ci95'][1]}] | {r['frames_a_better']} | {r['frames_b_better']} | "
                     f"{r['a_right_b_not']} | {r['b_right_a_not']} | {r['sign_test_p']} | **{r['verdict']}** |")
    L += ["", "A tie means the data cannot tell the two apart: keep the simpler / already validated option.", ""]

    # 2. official scorer
    if a.score_py:
        L += ["## 2. Official score.py on the replayed answers (all frames of each run)", "",
              "| variant | rule | official points | ours | accuracy | 95 % CI | availability |", "|---|---|---|---|---|---|---|"]
        J["official"] = {}
        bands = {}
        for v in variants:
            for tag, rule in (("frozenT40", FROZEN), ("calT", calibrate(data[v], grid_T()))):
                s = official(a.score_py, data[v], rule, a.metadata, os.path.join(out, "official"), f"{v}_{tag}")
                ours = total(data[v], rule)["points"]
                if "error" in s:
                    L.append(f"| {v} | {tag} | error: {s['error'][:80]} | {ours} | | | |"); continue
                J["official"][f"{v}_{tag}"] = {k: s[k] for k in s if k not in ("per_image", "_stdout")}
                ci = s.get("accuracy_ci95") or (0, 0)
                L.append(f"| {v} | {tag} (T={rule['T']}) | {s.get('total_points')} | {ours} | "
                         f"{s.get('accuracy', 0):.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] | "
                         f"{s['overall']['availability']:.1%} |")
                assert s.get("total_points") == ours, f"official points {s.get('total_points')} != ours {ours} ({v} {tag})"
                if tag == "calT":
                    bands[v] = s.get("_stdout", "")
        L += ["", "Official points equal ours for every row (asserted).", "", "Altitude bands (calibrated T):", ""]
        for v, txt in bands.items():
            L += [f"**{v}**", "", "```", txt.strip(), "```", ""]

    # 3. loss funnel
    L += ["## 3. Where frames are lost (all frames of each run)", ""]
    J["funnel"] = {}
    fun_chart = {}
    for v in variants:
        for tag, rule in (("frozen T=40", FROZEN), ("calibrated T", calibrate(data[v], grid_T()))):
            cats, rej = funnel(data[v], rule)
            J["funnel"][f"{v} {tag}"] = {"cats": cats, "rejected_by": rej}
            if tag == "frozen T=40":
                fun_chart[v] = cats
            L.append(f"- **{v}, {tag} (T={rule['T']})**: " + ", ".join(f"{k} {n}" for k, n in cats.items()))
            L.append(f"  - correct candidate rejected by: " + (", ".join(f"{k} {n}" for k, n in rej.items()) or "none"))
    L += ["", "Read: 'no correct candidate tried' = lost before the accept rule (retrieval or matching); "
          "only 'correct tried, rejected' is recoverable by a looser rule, and loosening also admits wrong answers.", ""]

    # 4. recall by rank + K replay
    kmax_v = max(variants, key=lambda v: max((c["rank"] for f in data[v] for c in f["cands"]), default=0))
    kmax = 1 + max(c["rank"] for f in data[kmax_v] for c in f["cands"])
    ranks = [first_correct_rank(f) for f in data[kmax_v]]
    n = len(ranks)
    cum = [sum(1 for r in ranks if r is not None and r < k) / n for k in range(1, kmax + 1)]
    L += [f"## 4. Recall by rank ({kmax_v}, first tried candidate within 4 sigma)", "",
          "| K | " + " | ".join(str(k) for k in range(1, kmax + 1)) + " |", "|---|" + "---|" * kmax,
          "| frames with a correct candidate by rank < K | " + " | ".join(f"{100 * c:.1f} %" for c in cum) + " |", ""]
    J["recall_by_rank"] = {"variant": kmax_v, "cum": cum}
    for k_small in [k for k in (4, 8) if k < kmax]:
        rk = {**FROZEN, "K": k_small}
        L.append(f"- {kmax_v} replayed at K = {k_small}, frozen T: points {total(data[kmax_v], rk)['points']} "
                 f"(answered {total(data[kmax_v], rk)['answered']}); at K = {kmax}: {total(data[kmax_v], FROZEN)['points']}")
    small = f"{kmax_v.split('_k')[0]}_k8"
    if small in data and small != kmax_v:
        by = {f["filename"]: f for f in data[small]}
        same = diff = 0
        for f in data[kmax_v]:
            g = by.get(f["filename"])
            if g is None:
                continue
            x, y = decide(f, {**FROZEN, "K": 8}), decide(g, FROZEN)
            ok = (x is None) == (y is None) and (x is None or AC.haversine_m(x["lat"], x["lon"], y["lat"], y["lon"]) < 1.0)
            same += ok; diff += not ok
        L.append(f"- K = 8 replay of {kmax_v} vs the real {small} run, frozen T: same outcome on {same}/{same + diff} "
                 "frames (differences = GPU numeric noise between runs, or the deadline)")
        J["k_replay_check"] = {"same": same, "differ": diff}
    L.append("")

    # 5. other limits
    L += ["## 5. Other accept limits (scale, rotation, ratio) calibrated jointly with T (2-fold)", "",
          "| variant | fold 1 rule | fold 2 rule | CV points T+limits | CV points T only |", "|---|---|---|---|---|"]
    fmt = lambda r: f"T={r['T']} scale={r['scale']} rot={r['rot']:g} ratio={r['ratio']:g}"  # noqa: E731
    for v in variants:
        L.append(f"| {v} | {fmt(rulesL[v][0])} | {fmt(rulesL[v][1])} | {sum(cvL[v].values())} | {sum(cvT[v].values())} |")
    L += ["", "Paired test of T+limits vs T only: see section 1.", ""]

    # 6. stability
    L += [f"## 6. Threshold stability over {a.seeds} random 50/50 splits (T only)", "",
          "| variant | calibrated T: min / median / max | CV points: min / median / max |", "|---|---|---|"]
    J["stability"] = {}
    stab = {}
    for v in variants:
        fr = [f for f in data[v] if f["filename"] in common]
        Ts, P = [], []
        for s in range(a.seeds):
            pts, rules = cv_frame_points(fr, grid_T(), seed=s)
            Ts += [r["T"] for r in rules]; P.append(sum(pts.values()))
        Ts.sort(); P.sort(); stab[v] = Ts
        J["stability"][v] = {"T": Ts, "cv_points": P}
        L.append(f"| {v} | {Ts[0]} / {Ts[len(Ts) // 2]} / {Ts[-1]} | {P[0]} / {P[len(P) // 2]} / {P[-1]} |")
    L.append("")

    open(os.path.join(out, "extra.md"), "w").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(out, "extra.json"), "w"), indent=1, default=str)

    # charts
    def save(fig, name):
        fig.tight_layout(); fig.savefig(os.path.join(out, name), dpi=150); plt.close(fig)

    if rows_chart:
        from matplotlib.ticker import MaxNLocator
        fig, ax = plt.subplots(figsize=(11, 0.45 * len(rows_chart) + 1.4))
        m = max(1, max(max(r["frames_a_better"], r["frames_b_better"]) for _, r in rows_chart))
        for i, (lab, r) in enumerate(rows_chart):
            ax.barh(i, r["frames_a_better"], color=C[0], height=0.6)
            ax.barh(i, -r["frames_b_better"], color=C[1], height=0.6)
            ax.text(r["frames_a_better"] + 0.02 * m, i, f"{r['frames_a_better']}", va="center", fontsize=8)
            ax.text(-r["frames_b_better"] - 0.02 * m, i, f"{r['frames_b_better']}", va="center", ha="right", fontsize=8)
            ax.text(1.02, i, f"{r['diff']:+d} pts  CI [{r['ci95'][0]}, {r['ci95'][1]}]  {r['verdict']}",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK, clip_on=False)
        ax.set_xlim(-m * 1.2, m * 1.2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{abs(int(x))}"))
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(range(len(rows_chart)), [lab for lab, _ in rows_chart], fontsize=8); ax.invert_yaxis()
        ax.set_xlabel("frames where B scores more   |   frames where A scores more")
        ax.grid(axis="y", visible=False)
        ax.set_title("Paired per-frame comparison (A vs B), CV thresholds", loc="left", fontsize=11)
        fig.tight_layout(); fig.subplots_adjust(right=0.72)
        fig.savefig(os.path.join(out, "acc_paired_flips.png"), dpi=150); plt.close(fig)

    if fun_chart:
        cats = list(next(iter(fun_chart.values())))
        cols = [INK2, "#b9b8b2", C[3], C[7], C[4], C[2]]
        fig, ax = plt.subplots(figsize=(10, 0.6 * len(fun_chart) + 1.8))
        for i, v in enumerate(fun_chart):
            left = 0
            for j, k in enumerate(cats):
                n_ = fun_chart[v][k]
                ax.barh(i, n_, left=left, color=cols[j], height=0.6, edgecolor=SURF, linewidth=2, label=k if i == 0 else None)
                if n_ >= 8:
                    ax.text(left + n_ / 2, i, str(n_), ha="center", va="center", fontsize=8)
                left += n_
        ax.set_yticks(range(len(fun_chart)), list(fun_chart)); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
        ax.set_xlabel("frames")
        ax.set_title("Where frames are lost (frozen T = 40)", loc="left", fontsize=11)
        ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3))
        save(fig, "acc_funnel.png")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(range(1, kmax + 1), [100 * c for c in cum], color=C[0], lw=2, marker="o", ms=7, mec=SURF, mew=2)
    for k, c in zip(range(1, kmax + 1), cum):
        if k in (1, 4, 8, kmax):
            ax.text(k, 100 * c + 0.6, f"{100 * c:.1f} %", ha="center", fontsize=8)
    ax.set_xticks(range(1, kmax + 1)); ax.set_xlabel("K (candidates tried)")
    ax.set_ylabel("% frames"); ax.set_ylim(0, max(5, 100 * max(cum) * 1.3))
    ax.set_title(f"Frames with a correct (<= 4 sigma) candidate among the first K ({kmax_v})", loc="left", fontsize=10)
    save(fig, "acc_recall_by_rank.png")

    if stab:
        fig, ax = plt.subplots(figsize=(8, 3.4))
        for i, (v, Ts) in enumerate(stab.items()):
            jit = [i + (random.Random(j).random() - 0.5) * 0.3 for j in range(len(Ts))]
            ax.scatter(Ts, jit, s=18, color=C[i % len(C)], alpha=0.8)
        ax.axvline(FROZEN["T"], color=INK2, ls=":", lw=1)
        ax.set_yticks(range(len(stab)), list(stab)); ax.set_xlabel("calibrated MIN_INLIERS (each dot: one half of one split)")
        ax.grid(axis="y", visible=False)
        ax.set_title(f"Threshold stability over {a.seeds} random splits", loc="left", fontsize=11)
        save(fig, "acc_threshold_stability.png")
    print("\n".join(L))
    print("->", out)


if __name__ == "__main__":
    main()
