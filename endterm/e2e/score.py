#!/usr/bin/env python3
"""Check and score one end-term run (standard library only, so it runs on any test host).

    score.py <metadata.csv> <results.csv> [run.log] [--json summary.json] [--deadline 30]

Format (guidelines 1.1): header `filename,status,lat,lon,confidence`; one row per listed image, in the listed order;
status `match` (lat, lon numeric) or `no_match` (lat, lon, confidence empty).
Latency: from the `[endterm] row <i> <name> <status> <seconds> s` lines that code/run writes to stderr; every image
must be answered within the deadline.
Points (when metadata has lat_gtruth / lon_gtruth): error within 1 / 2 / 4 / 8 sigma -> 10 / 6 / 3 / 0, beyond 8 sigma
-> -20 (a wrong answer), no_match -> 0, with sigma = sqrt(8^2 + (3 * GSD)^2) m and GSD = max(alt, 100) / cam_fx.
Exit status 1 when the format or a latency check fails, or the solution never started (every row then comes from the
supervisor's fallback); the points are reported, not gated.
"""
import argparse
import csv
import json
import math
import sys

HEADER = ["filename", "status", "lat", "lon", "confidence"]
NAME_COLUMNS = ("filename", "name", "image", "image_name", "file")
BINS = [(1, 10), (2, 6), (4, 3), (8, 0)]


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * math.asin(math.sqrt(a))


def sigma_m(alt, fx):
    return math.hypot(8.0, 3.0 * max(alt, 100.0) / fx)


def points(err, sig):
    for k, p in BINS:
        if err <= k * sig:
            return p
    return -20


def num(s):
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def check_format(meta_rows, name_col, results):
    errors = []
    if not results or results[0] != HEADER:
        return [f"header is {results[0] if results else 'missing'}, expected {HEADER}"]
    rows = results[1:]
    want = [r[name_col] for r in meta_rows]
    got = [r[0] if r else "" for r in rows]
    if got != want:
        errors.append(f"{len(got)} rows for {len(want)} listed images, or not in the listed order "
                      f"(first difference at row {next((i + 1 for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)) + 1)})")
    for i, r in enumerate(rows, 1):
        if len(r) != 5:
            errors.append(f"row {i}: {len(r)} columns")
        elif r[1] == "match":
            lat, lon = num(r[2]), num(r[3])
            if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
                errors.append(f"row {i} ({r[0]}): match with lat/lon {r[2]!r}, {r[3]!r}")
        elif r[1] == "no_match":
            if any(r[2:5]):
                errors.append(f"row {i} ({r[0]}): no_match with values {r[2:5]}")
        else:
            errors.append(f"row {i} ({r[0]}): status {r[1]!r}")
    return errors


def latencies(log_path):
    """{image: seconds}, and the supervisor's own no_match answers (deadline, crash, no worker)."""
    out, fallback, dead = {}, 0, False
    with open(log_path, errors="replace") as f:
        for line in f:
            fallback += line.startswith("[supervisor] ") and ": no_match, " in line
            dead |= line.startswith("[supervisor] no worker became ready")
            t = line.split()
            if len(t) == 7 and t[:2] == ["[endterm]", "row"] and t[6] == "s" and num(t[5]) is not None:
                out[t[3]] = float(t[5])
    return out, fallback, dead


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, math.ceil(q * len(xs)) - 1))]


def summarise(meta_path, results_path, log_path=None, deadline=30.0):
    with open(meta_path, newline="") as f:
        rd = csv.DictReader(f)
        meta_rows = list(rd)
        name_col = next((c for c in rd.fieldnames or [] if c.strip().lower() in NAME_COLUMNS), None)
    if name_col is None:
        return {"ok": False, "errors": [f"{meta_path}: no image-name column"]}
    with open(results_path, newline="") as f:
        results = list(csv.reader(f))
    errors = check_format(meta_rows, name_col, results)
    rows = results[1:]
    s = {"images": len(meta_rows), "rows": len(rows), "match": sum(1 for r in rows if r[1:2] == ["match"])}

    if log_path:
        lat, fallback, dead = latencies(log_path)
        s["supervisor_no_match"] = fallback
        if dead:
            errors.append("no worker became ready: the solution never started, every row is a fallback no_match")
        times = [lat[r[0]] for r in rows if r and r[0] in lat]
        missing = len(rows) - len(times)
        if times:
            s.update(lat_mean_s=round(sum(times) / len(times), 2), lat_p95_s=round(pct(times, 0.95), 2),
                     lat_max_s=round(max(times), 2))
        late = [n for n, t in lat.items() if t > deadline]
        s.update(timed_rows=len(times), over_deadline=len(late))
        if late:
            errors.append(f"{len(late)} image(s) over {deadline:g} s, e.g. {late[0]} {lat[late[0]]:.1f} s")
        if missing:
            errors.append(f"{missing} row(s) have no latency line in {log_path}")

    gt = {r[name_col]: r for r in meta_rows if num(r.get("lat_gtruth", "")) is not None}
    if gt:
        pts, wrong = 0, 0
        for r in rows:
            m = gt.get(r[0]) if r else None
            if m is None or r[1:2] != ["match"] or num(r[2]) is None or num(r[3]) is None:
                continue
            e = haversine_m(float(r[2]), float(r[3]), float(m["lat_gtruth"]), float(m["lon_gtruth"]))
            p = points(e, sigma_m(float(m["alt"]), float(m["cam_fx"])))
            pts += p
            wrong += p < 0
        s.update(points=pts, wrong=wrong)
    s.update(ok=not errors, errors=errors)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("metadata")
    ap.add_argument("results")
    ap.add_argument("log", nargs="?")
    ap.add_argument("--json")
    ap.add_argument("--deadline", type=float, default=30.0)
    a = ap.parse_args(argv)
    s = summarise(a.metadata, a.results, a.log, a.deadline)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(s, f, indent=1)
    for k, v in s.items():
        if k != "errors":
            print(f"{k:>14}: {v}")
    for e in s["errors"]:
        print(f"  ERROR {e}")
    return 0 if s["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
