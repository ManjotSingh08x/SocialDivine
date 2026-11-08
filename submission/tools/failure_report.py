#!/usr/bin/env python3
"""Where and why the system fails or declines: evidence/failure_analysis.md data from one run.

    python3 failure_report.py RUN_DIR METADATA_CSV --score-py team_kit/harness/score.py [--out failure_tables.md]

Per image, one outcome:
  hit_1s / hit_2s / hit_4s / hit_8s   'match' within 1 / 2 / 4 / 8 sigma
  wrong_retrieval                     'match' > 8 sigma, and the top retrieval tile was also > 8 sigma away
  wrong_fine                          'match' > 8 sigma although retrieval was within 8 sigma
  declined_had_good                   'no_match', but a tried candidate was within 4 sigma (reject too strict)
  declined_no_good                    'no_match', no tried candidate within 4 sigma
  no_candidates                       no tile inside the search radius (map coverage)
and tables by altitude band, camera tilt and the failed checks of declined images.
"""
import argparse
import ast
import csv
import importlib.util
import math
import os
from collections import Counter, defaultdict

ORDER = ["hit_1s", "hit_2s", "hit_4s", "hit_8s", "wrong_retrieval", "wrong_fine",
         "declined_had_good", "declined_no_good", "no_candidates", "error"]


def load(path):
    spec = importlib.util.spec_from_file_location("kit_score", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def tilt_deg(pitch, roll):
    p = math.radians(((pitch + 180) % 360) - 180)
    r = math.radians(((roll + 180) % 360) - 180)
    return math.degrees(math.acos(max(-1.0, min(1.0, math.cos(p) * math.cos(r)))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("metadata")
    ap.add_argument("--score-py", required=True)
    ap.add_argument("--out", default="failure_tables.md")
    a = ap.parse_args()
    sc = load(a.score_py)
    with open(a.metadata, newline="") as f:
        meta = {r["filename"]: r for r in csv.DictReader(f)}
    with open(os.path.join(a.run, "results.csv"), newline="") as f:
        res = {r["filename"]: r for r in csv.DictReader(f)}
    info = {}
    with open(os.path.join(a.run, "serve.stderr.log")) as f:
        for line in f:
            name, _, rest = line.partition(": ")
            if name.endswith(".png") and " {" in rest:
                try:
                    info[name] = ast.literal_eval(rest[rest.index("{"):].strip())
                except (ValueError, SyntaxError):
                    pass

    rows = []
    for name, m in meta.items():
        gt = (float(m["lat_gtruth"]), float(m["lon_gtruth"]))
        sig = sc.sigma_m(float(m["alt"]), float(m["cam_fx"]))
        d, r = info.get(name, {}), res.get(name, {})
        ret = d.get("ret")
        ret_err = sc.haversine_m(ret[0], ret[1], *gt) if ret else None
        tried = d.get("tried", [])
        cand_errs = [sc.haversine_m(t[6], t[7], *gt) for t in tried if t[6] is not None]
        best_cand = min(cand_errs) if cand_errs else None
        if not d:
            out = "error"
        elif d.get("n_cand", 0) == 0:
            out = "no_candidates"
        elif r.get("status") == "match":
            e = sc.haversine_m(float(r["lat"]), float(r["lon"]), *gt)
            k = e / sig
            out = ("hit_1s" if k <= 1 else "hit_2s" if k <= 2 else "hit_4s" if k <= 4 else "hit_8s" if k <= 8
                   else "wrong_retrieval" if (ret_err is None or ret_err > 8 * sig) else "wrong_fine")
        else:
            out = "declined_had_good" if (best_cand is not None and best_cand <= 4 * sig) else "declined_no_good"
        b = d.get("best") or {}
        good = sorted((t for t in tried if t[6] is not None and sc.haversine_m(t[6], t[7], *gt) <= 4 * sig),
                      key=lambda t: t[0])
        rows.append({"name": name, "out": out, "alt": float(m["alt"]),
                     "good_rank": good[0][0] + 1 if good else None,
                     "good_best": max(good, key=lambda t: t[1]) if good else None,
                     "stopped": "stopped_at" in d, "n_tried": len(tried),
                     "tilt": tilt_deg(float(m["pitch"]), float(m["roll"])), "sigma": sig,
                     "ret_ok": ret_err is not None and ret_err <= 8 * sig,
                     "fail": tuple(b.get("fail", [])) if out.startswith("declined") else (),
                     "inliers": b.get("inliers")})

    def table(title, key, groups):
        lines = [f"### {title}", "", "| group | n | " + " | ".join(ORDER) + " |",
                 "|---|---:|" + "---:|" * len(ORDER)]
        by = defaultdict(Counter)
        for r in rows:
            by[key(r)][r["out"]] += 1
        for g in groups:
            c = by.get(g)
            if c:
                lines.append(f"| {g} | {sum(c.values())} | " + " | ".join(str(c[o]) for o in ORDER) + " |")
        return "\n".join(lines) + "\n"

    alt_band = lambda r: "0-300 m" if r["alt"] < 300 else "300-1000 m" if r["alt"] < 1000 else ">=1000 m"
    tilt_band = lambda r: "<5 deg" if r["tilt"] < 5 else "5-15 deg" if r["tilt"] < 15 else ">=15 deg"
    total = Counter(r["out"] for r in rows)
    md = ["## Outcomes", "", "| outcome | images |", "|---|---:|"]
    md += [f"| {o} | {total[o]} |" for o in ORDER if total[o]]
    ret_ok = sum(r["ret_ok"] for r in rows)
    md += ["", f"Top-1 retrieval within 8 sigma of the truth: {ret_ok}/{len(rows)}.", ""]
    md.append(table("By altitude", alt_band, ["0-300 m", "300-1000 m", ">=1000 m"]))
    md.append(table("By camera tilt from nadir", tilt_band, ["<5 deg", "5-15 deg", ">=15 deg"]))
    fails = Counter(f for r in rows if r["out"].startswith("declined") for f in (r["fail"] or ("no fit",)))
    md += ["### Failed checks of the best candidate, declined images", "", "| check | images |", "|---|---:|"]
    md += [f"| {k} | {v} |" for k, v in fails.most_common()]
    agl = lambda r: ("<100 m" if r["alt"] < 100 else "100-200 m" if r["alt"] < 200 else "200-300 m" if r["alt"] < 300
                     else "300-500 m" if r["alt"] < 500 else "500-1000 m" if r["alt"] < 1000 else ">=1000 m")
    md.append("")
    md.append(table("By altitude, finer", agl, ["<100 m", "100-200 m", "200-300 m", "300-500 m", "500-1000 m",
                                                ">=1000 m"]))
    rk = Counter()
    for r in rows:
        g = r["good_rank"]
        rk["none tried" if g is None else "1" if g == 1 else "2-3" if g <= 3 else "4-8" if g <= 8 else "9-16"] += 1
    md += ["### Retrieval: rank of the first tried candidate within 4 sigma of the truth", "",
           "| rank | images |", "|---|---:|"]
    md += [f"| {k} | {rk[k]} |" for k in ("1", "2-3", "4-8", "9-16", "none tried") if rk[k]]
    dg = [r for r in rows if r["out"] == "declined_had_good"]
    if dg:
        ib = Counter()
        fc = Counter()
        for r in dg:
            t = r["good_best"]
            ib["<15" if t[1] < 15 else "15-19" if t[1] < 20 else "20-24" if t[1] < 25 else "25-29" if t[1] < 30
               else ">=30"] += 1
            for f in (t[5] or ["none"]):
                fc[f] += 1
        md += ["", "### Declined although a tried candidate was right (within 4 sigma): that candidate's inliers",
               "", "| inliers | images |", "|---|---:|"]
        md += [f"| {k} | {ib[k]} |" for k in ("<15", "15-19", "20-24", "25-29", ">=30") if ib[k]]
        md += ["", "Its failed checks: " + ", ".join(f"{k} {v}" for k, v in fc.most_common()) + "."]
    st = [r for r in rows if r["stopped"]]
    md += ["", f"Stopped by the time budget before trying every candidate: {len(st)}/{len(rows)} images "
               f"(outcomes: " + ", ".join(f"{k} {v}" for k, v in Counter(r['out'] for r in st).most_common()) + ")."]
    with open(a.out, "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
