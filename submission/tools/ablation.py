#!/usr/bin/env python3
"""Ablation table from ONE full run: recompute what each variant would have answered, then score it.

    python3 ablation.py RUN_DIR METADATA_CSV --score-py team_kit/harness/score.py [--out ablation_study.csv]
            [--extra NAME=RUN_DIR ...]

RUN_DIR is an evaluate.py (or serve_local.py) run folder: results.csv + serve.stderr.log. The solution logs,
for every image, the retrieval-only estimate ("ret") and every fine-matching candidate it tried
("tried": rank, inliers, inlier ratio, homography scale, rotation, failed checks, lat, lon). From that:

  full                      the run as submitted
  retrieval_only            top DINOv3 tile (footprint centre moved to the nadir), always 'match'
  no_reject                 best fine-matching candidate, always 'match' (no reject step)
  top1 / top3               only the first 1 / 3 retrieval candidates go to fine matching
  inliers>=T                the reject threshold MIN_INLIERS = T (other checks unchanged)
  inliers_only              reject on the inlier count alone (no ratio / scale / rotation / prior checks)
  without_<check>           one reject check removed, the others kept

The offline variants are exact for these decisions, except that the full run stops trying candidates early
(strong match or time budget); a variant never sees candidates the run did not try. Variants that change the
models or the matcher need their own run: pass them with --extra NAME=RUN_DIR.
"""
import argparse
import ast
import csv
import importlib.util
import os
import statistics


def load_score(path):
    spec = importlib.util.spec_from_file_location("kit_score", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_info(run):
    info = {}
    with open(os.path.join(run, "serve.stderr.log")) as f:
        for line in f:
            name, _, rest = line.partition(": ")
            if name.endswith(".png") and " {" in rest:
                try:
                    info[name] = ast.literal_eval(rest[rest.index("{"):].strip())
                except (ValueError, SyntaxError):
                    pass
    return info


def read_results(run):
    with open(os.path.join(run, "results.csv"), newline="") as f:
        return {r["filename"]: (r["status"], r["lat"], r["lon"]) for r in csv.DictReader(f)}


def pick(tried, ranks=None, min_inliers=None, only_inliers=False, reject=True, ignore=()):
    """Best candidate under a variant rule -> (lat, lon), or None for no_match."""
    min_inliers = DEFAULT_MIN if min_inliers is None else min_inliers
    best = None
    for rank, inl, _ratio, _scale, _rot, fail, lat, lon in tried:
        if lat is None or (ranks is not None and rank >= ranks):
            continue
        other = [] if only_inliers else [c for c in fail if c != "inliers" and c not in ignore]
        ok = (not other and inl >= min_inliers) or not reject
        if best is None or (ok, inl) > best[0]:
            best = ((ok, inl), lat, lon)
    if best is None or not best[0][0]:
        return None
    return best[1], best[2]


DEFAULT_MIN = 40


def evaluate(name, answers, meta, sc):
    pts, errs, n_match = [], [], 0
    for r in meta:
        a = answers.get(r["filename"])
        if a is None:
            pts.append(sc.NO_MATCH_POINTS)
            continue
        n_match += 1
        e = sc.haversine_m(a[0], a[1], float(r["lat_gtruth"]), float(r["lon_gtruth"]))
        errs.append(e)
        pts.append(sc.points(e, sc.sigma_m(float(r["alt"]), float(r["cam_fx"]))))
    n = len(meta)
    acc = sum(pts) / (10 * n)
    return {"variant": name, "images": n, "answered": n_match, "availability": round(n_match / n, 4),
            "points": sum(pts), "accuracy": round(acc, 4), "final_score_60": round(60 * max(0.0, acc), 2),
            "wrong_minus20": sum(p == sc.FAR_POINTS for p in pts),
            "within_1sigma": sum(p == 10 for p in pts),
            "median_err_m": round(statistics.median(errs), 2) if errs else "",
            "p90_err_m": round(sorted(errs)[int(0.9 * (len(errs) - 1))], 2) if errs else ""}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("metadata")
    ap.add_argument("--score-py", required=True)
    ap.add_argument("--out", default="ablation_study.csv")
    ap.add_argument("--min-inliers", type=int, default=40, help="MIN_INLIERS for the one-change variants (top1/top3/without_*): the shipped value")
    ap.add_argument("--extra", action="append", default=[], help="NAME=RUN_DIR of a separately run variant")
    a = ap.parse_args()
    global DEFAULT_MIN
    DEFAULT_MIN = a.min_inliers
    sc = load_score(a.score_py)
    with open(a.metadata, newline="") as f:
        meta = list(csv.DictReader(f))
    info, res = read_info(a.run), read_results(a.run)
    names = [r["filename"] for r in meta]

    def from_results(rs):
        return {k: (float(v[1]), float(v[2])) for k, v in rs.items() if v[0] == "match" and v[1] and v[2]}

    rows = [evaluate("full", from_results(res), meta, sc)]
    ret = {n: tuple(info[n]["ret"][:2]) for n in names if info.get(n, {}).get("ret")}
    rows.append(evaluate("retrieval_only", ret, meta, sc))

    def variant(name, **kw):
        ans = {}
        for n in names:
            p = pick(info.get(n, {}).get("tried", []), **kw)
            if p is not None:
                ans[n] = p
        rows.append(evaluate(name, ans, meta, sc))

    variant("no_reject", reject=False)
    variant("top1", ranks=1)
    variant("top3", ranks=3)
    for t in (10, 15, 20, 24, 25, 28, 30, 35, 40, 60, 100):
        variant(f"inliers>={t}", min_inliers=t)
    variant(f"inliers_only>={a.min_inliers}", only_inliers=True, min_inliers=a.min_inliers)
    for check in ("ratio", "scale", "rot", "inside", "prior"):
        variant(f"without_{check}_check", ignore=(check,))
    for t in (25, 30, 40, 60):
        variant(f"without_ratio,inliers>={t}", ignore=("ratio",), min_inliers=t)
    for spec in a.extra:
        name, run = spec.split("=", 1)
        rows.append(evaluate(name, from_results(read_results(run)), meta, sc))

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['variant']:<22} avail {r['availability']:.2f}  acc {r['accuracy']:+.3f}  "
              f"wrong {r['wrong_minus20']:>3}  <=1s {r['within_1sigma']:>3}  med {r['median_err_m']}")


if __name__ == "__main__":
    main()
