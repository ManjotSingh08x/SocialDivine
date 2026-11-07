#!/usr/bin/env python3
"""Accept-threshold repro: points at T = 40 (the default) vs T = 29/30 and the 2-fold ("half-fold") T choice.

Replays logged candidates; nothing is re-run and settings.py is not touched (MIN_INLIERS stays 40).

    python3 4-4_table_9_threshold_repro.py RUN [--T 40,30,29] [--tune TUNE_RUN] [--compare OTHER_RUN] [--out DIR]

RUN, TUNE_RUN and OTHER_RUN are each either
  (a) a diagnose_stages.py frames.csv: every top-K candidate, no deadline, no early stop (the workstation runs, e.g.
      refdata/final_ironing/results/n15_centred_fp16_k16/frames.csv: 1228 points at T = 40, CV median 1412), or
  (b) a harness run folder (evaluate.py --out): metadata_used.csv + serve.stderr.log, as served on the device
      (deadline and early stop applied), with or without score.json; a run stopped part-way is scored on the
      frames it answered. Every frame's log line lists the candidates tried, (rank, inliers, ratio, scale, rot,
      failed checks, lat, lon). The candidates tried do not depend on T for T <= STRONG_INLIERS (120), so any such
      T replays exactly; with score.json, T = 40 is checked against the harness score.

A candidate passes at T when its only failed check is (at most) "inliers" and inliers >= T; the answer is the
first candidate with the highest (passes, inliers), as in Localiser.localise. Points as harness/score.py:
sigma = sqrt(8^2 + (3 max(alt, 100) / fx)^2), +10/+6/+3/0 within 1/2/4/8 sigma, -20 beyond.

Reported:
  * answered / wrong / points / sigma bands at each --T, paired bootstrap against T = 40;
  * 2-fold CV exactly as submission/scripts/gpu_ablations/4-4_table_8_paired_comparison.py: 20 seeded splits; T chosen on one half (middle of the
    plateau of best (points, -wrong) over T = 10, 12, ..., 120), scored on the other, and vice versa; the 11th of
    the 20 sorted totals (and of the wrong counts) as in that report;
  * --tune: T chosen on the tuning run (the 60 tuning frames), scored on RUN (protocol: tune on 60, test on 440);
  * --compare: the same frames of another run at T = 40, paired (e.g. Orin harness run vs workstation frames.csv).

To serve a live run at another T without changing the default: put code/overrides.json {"MIN_INLIERS": 29} in a
test copy of code/ (settings._apply_overrides). Never leave that file in the frozen submission unless T changes.
"""
import argparse
import ast
import csv
import json
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import altitude_threshold as at  # noqa: E402  (same replay as 4-4_table_8_paired_comparison.py / altitude_threshold.py)

STRONG = 120


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def load_harness(d):
    """Harness folder -> frames in altitude_threshold's format, + per-frame serve time and the harness check."""
    meta = {r["filename"]: r for r in csv.DictReader(open(os.path.join(d, "metadata_used.csv")))}
    frames, info = [], {"source": "harness", "logged": 0, "late": 0, "time_s": []}
    for line in open(os.path.join(d, "serve.stderr.log"), errors="replace"):
        name, sep, rest = line.partition(": ")
        if not sep or name not in meta or " {" not in rest:
            continue
        try:
            served_s = float(rest.split()[1].rstrip("s"))
            log = ast.literal_eval(rest[rest.index(" {") + 1:].strip())
        except (ValueError, SyntaxError, IndexError):
            continue
        r = meta[name]
        alt, fx = float(r["alt"]), float(r["cam_fx"])
        sig = math.sqrt(8 ** 2 + (3 * max(alt, 100.0) / fx) ** 2)
        late = served_s > 30.0  # the harness answers no_match after its 30 s timeout
        cands = []
        for k, inl, _ratio, _scale, _rot, fail, lat, lon in ([] if late else log.get("tried", [])):
            if lat is None:
                continue  # no homography
            es = haversine_m(lat, lon, float(r["lat_gtruth"]), float(r["lon_gtruth"])) / sig
            cands.append({"rank": int(k), "inliers": int(inl), "es": es, "other": [x for x in fail if x != "inliers"]})
        frames.append({"filename": name, "alt": alt, "cands": cands})
        info["logged"] += 1
        info["late"] += late
        info["time_s"].append(served_s)
    info["frames_in_metadata"] = len(meta)
    sj = os.path.join(d, "score.json")
    if os.path.isfile(sj):
        s = json.load(open(sj))
        info["harness_points"] = s["total_points"]
        info["harness_images"] = s["images"]
    return frames, info


def load(path):
    if os.path.isdir(path):
        return load_harness(path)
    return at.load(path), {"source": "frames.csv", "logged": None}


def pts(f, T):
    return at.frame_points(f, T)


def tally(frames, T):
    out = {"answered": 0, "wrong": 0, "points": 0, "le1": 0, "le2": 0, "le4": 0, "le8": 0}
    es_all = []
    for f in frames:
        best = None
        for c in f["cands"]:
            ok = not c["other"] and c["inliers"] >= T
            if best is None or (ok, c["inliers"]) > (best[0], best[1]["inliers"]):
                best = (ok, c)
        if not (best and best[0]):
            continue
        es = best[1]["es"]
        p = at.pts_sigma(es)
        out["answered"] += 1
        out["points"] += p
        out["wrong"] += p == -20
        if es <= 8:
            out["le1" if es <= 1 else "le2" if es <= 2 else "le4" if es <= 4 else "le8"] += 1
        es_all.append(es)
    n = len(frames)
    out.update(frames=n, accuracy=round(out["points"] / (10 * n), 4), final=round(60 * max(0.0, out["points"] / (10 * n)), 2),
               median_err_sigma=round(statistics.median(es_all), 3) if es_all else None)
    return out


def paired(a, b, n_boot=2000, seed=0):  # as submission/scripts/gpu_ablations/4-4_table_8_paired_comparison.py
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choices(d, k=len(d))) for _ in range(n_boot))
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]
    win, loss = sum(x > 0 for x in d), sum(x < 0 for x in d)
    k, n = min(win, loss), win + loss
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"diff": sum(d), "ci95": [lo, hi], "a_better": win, "b_better": loss, "sign_p": round(p, 6),
            "verdict": "tie" if lo <= 0 <= hi else ("A better" if lo > 0 else "B better")}


def cv_points(by_name, seed):  # as submission/scripts/gpu_ablations/4-4_table_8_paired_comparison.py
    names = sorted(by_name)
    random.Random(seed).shuffle(names)
    A, B = names[::2], names[1::2]
    tot = {"points": 0, "wrong": 0, "answered": 0, "T": []}
    for cal, test in ((A, B), (B, A)):
        T = at.best_T([by_name[x] for x in cal])[0]
        tot["T"].append(T)
        for x in test:
            p = pts(by_name[x], T)
            tot["points"] += p
            tot["wrong"] += p == -20
            tot["answered"] += at._answered(by_name[x], T)
    return tot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--T", default="40,30,29")
    ap.add_argument("--tune")
    ap.add_argument("--compare")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out")
    a = ap.parse_args()
    Ts = [int(x) for x in a.T.split(",")]
    if 40 not in Ts:
        Ts = [40] + Ts
    if max(Ts) > STRONG:
        sys.exit(f"T above {STRONG} does not replay exactly (early stop at STRONG_INLIERS)")
    out = a.out or (os.path.join(a.run, "threshold") if os.path.isdir(a.run)
                    else os.path.join(os.path.dirname(a.run), "threshold"))
    os.makedirs(out, exist_ok=True)
    frames, info = load(a.run)
    by = {f["filename"]: f for f in frames}
    n = len(frames)
    res = {"run": os.path.abspath(a.run), "frames": n, "source": info["source"], "T": {}, "paired_vs_T40": {}}
    L = [f"# Accept threshold replay: {os.path.abspath(a.run)}", "",
         f"{n} frames ({info['source']}). Default MIN_INLIERS = 40 (unchanged); every other T is a replay.", ""]
    if info["source"] == "harness":
        ts = sorted(info["time_s"])
        L += [f"Harness run: {info['logged']} of {info['frames_in_metadata']} frames logged"
              f"{' (run stopped part-way; scored on these)' if info['logged'] < info['frames_in_metadata'] else ''}; "
              f"served after 30 s (no_match in the harness): {info['late']}.",
              f"Serve time per image (inside the container, as logged; the harness adds about 0.05 s): median "
              f"{statistics.median(ts):.2f} s, p90 {ts[int(0.9 * (len(ts) - 1))]:.2f} s, max {ts[-1]:.2f} s; over 24 s: "
              f"{sum(t > 24 for t in ts)}.", ""]
        res["time_s"] = {"median": statistics.median(ts), "max": ts[-1], "over24": sum(t > 24 for t in ts)}
    L += ["| T | answered | <=1 sigma | 1-2 | 2-4 | 4-8 (0 pts) | wrong | points | accuracy | final /60 | vs T = 40: diff [95 % CI], better/worse, verdict |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    base = [pts(f, 40) for f in frames]
    for T in Ts:
        t = tally(frames, T)
        res["T"][T] = t
        if T == 40:
            cmp_s = "-"
        else:
            p = paired([pts(f, T) for f in frames], base)
            res["paired_vs_T40"][T] = p
            cmp_s = f"{p['diff']:+d} [{p['ci95'][0]}, {p['ci95'][1]}], {p['a_better']}/{p['b_better']}, {p['verdict']}"
        L.append(f"| {T}{' (default)' if T == 40 else ''} | {t['answered']} | {t['le1']} | {t['le2']} | {t['le4']} | "
                 f"{t['le8']} | {t['wrong']} | {t['points']} | {t['accuracy']} | {t['final']} | {cmp_s} |")
    if "harness_points" in info:
        ok = info["harness_images"] == n and res["T"][40]["points"] == info["harness_points"]
        L += ["", f"Check against the harness score.json: {info['harness_points']} points over {info['harness_images']} "
              f"images -> replay at T = 40 **{'matches' if ok else 'DOES NOT MATCH'}**."]
        res["harness_check"] = ok

    cvs = [cv_points(by, s) for s in range(a.seeds)]
    med = sorted(c["points"] for c in cvs)[a.seeds // 2]
    medw = sorted(c["wrong"] for c in cvs)[a.seeds // 2]
    chosen = sorted(T for c in cvs for T in c["T"])
    bt = at.best_T(frames)
    res["cv"] = {"median_points": med, "median_wrong": medw, "chosen_T_range": [chosen[0], chosen[-1]],
                 "splits": [{k: c[k] for k in ("points", "wrong", "answered", "T")} for c in cvs],
                 "in_sample_best_T": bt[0], "in_sample_plateau": bt[1], "in_sample_points": bt[2]}
    L += ["", f"## 2-fold CV over {a.seeds} splits (T chosen on one half, scored on the other)", "",
          f"Median total {med} points ({medw} wrong) vs {res['T'][40]['points']} at T = 40; T chosen per half "
          f"{chosen[0]}-{chosen[-1]}. (In-sample best T {bt[0]}, plateau {bt[1][0]}-{bt[1][1]}, {bt[2]} points: "
          f"optimistic, not a result.)"]
    if a.tune:
        tune, _ = load(a.tune)
        overlap = {f["filename"] for f in tune} & set(by)
        if overlap:
            sys.exit(f"{len(overlap)} frames in both the tuning run and RUN")
        T60, plat, _ = at.best_T(tune)
        t = tally(frames, T60)
        p = paired([pts(f, T60) for f in frames], base)
        res["tune"] = {"frames": len(tune), "T": T60, "plateau": plat, "test": t, "paired_vs_T40": p}
        L += ["", f"## T chosen on the {len(tune)} tuning frames, scored on these {n}", "",
              f"T = {T60} (plateau {plat[0]}-{plat[1]}): {t['points']} points, {t['answered']} answered, {t['wrong']} "
              f"wrong; vs T = 40: {p['diff']:+d} [{p['ci95'][0]}, {p['ci95'][1]}], {p['verdict']}."]
    if a.compare:
        other, oinfo = load(a.compare)
        ob = {f["filename"]: f for f in other}
        common = [x for x in by if x in ob]
        pa, pb = [pts(by[x], 40) for x in common], [pts(ob[x], 40) for x in common]
        p = paired(pa, pb)
        same = sum((pts(by[x], 40) != 0) == (pts(ob[x], 40) != 0) for x in common)
        res["compare"] = {"run": os.path.abspath(a.compare), "frames": len(common), "points_run": sum(pa),
                          "points_other": sum(pb), "same_answer_decision": same, "paired": p}
        L += ["", f"## Same frames in {os.path.abspath(a.compare)} ({oinfo['source']}), T = 40", "",
              f"{len(common)} frames: {sum(pa)} points here vs {sum(pb)} there; same answer/refuse decision on "
              f"{same}/{len(common)}; paired {p['diff']:+d} [{p['ci95'][0]}, {p['ci95'][1]}], "
              f"{p['a_better']}/{p['b_better']} frames, {p['verdict']}."]
    with open(os.path.join(out, "points_vs_T.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["T", "answered", "wrong", "points"])
        for T in at.T_GRID:
            t = tally(frames, T)
            w.writerow([T, t["answered"], t["wrong"], t["points"]])
    open(os.path.join(out, "threshold.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(out, "threshold.json"), "w"), indent=1, default=list)
    print("\n".join(L))
    print("->", out)


if __name__ == "__main__":
    main()
