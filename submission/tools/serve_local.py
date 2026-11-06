#!/usr/bin/env python3
"""Drive `code/run serve` without Docker, speaking the harness protocol, then score and diagnose.

For logic and accuracy checks in an environment that already has the
dependencies (e.g. /home/box/uav_env on the Jetson). The official check is
still team_kit/harness/evaluate.py with the Docker image.

    python3 serve_local.py --code CODE --models MODELS --preprocess PRE --map MAP --dataset DS \
        --out RUN_DIR [--score team_kit/harness/score.py] [--python PY] [--limit N]

Writes RUN_DIR/results.csv, timing.csv, serve.stderr.log, diag.csv (per image: error to the truth,
inliers, ratio, scale, rotation of the best candidate, matched or not), and runs score.py.
"""
import argparse
import ast
import csv
import math
import os
import subprocess
import sys
import time


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * math.asin(math.sqrt(a))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("code", "models", "preprocess", "map", "dataset", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--score")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta_path = os.path.join(a.dataset, "metadata.csv")
    with open(meta_path, newline="") as f:
        rows = list(csv.DictReader(f))
    if a.limit:
        rows = rows[:a.limit]
    cols = [c for c in rows[0] if c not in ("lat_gtruth", "lon_gtruth")]

    env = dict(os.environ, SD_MAP=a.map, SD_MODELS=a.models, SD_PREPROCESS=a.preprocess,
               SD_IMAGES=os.path.join(a.dataset, "images"), HOME=os.environ.get("HOME", "/tmp"))
    err_log = open(os.path.join(a.out, "serve.stderr.log"), "w")
    t = time.time()
    p = subprocess.Popen([a.python, os.path.join(a.code, "run"), "serve"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=err_log, text=True, bufsize=1, env=env)
    for line in p.stdout:
        if line.strip() == "READY":
            break
    else:
        sys.exit("serve exited before READY; see serve.stderr.log")
    print(f"READY after {time.time() - t:.1f} s", flush=True)

    def row_line(r):
        import io
        s = io.StringIO()
        csv.writer(s, lineterminator="\n").writerow([r[c] for c in cols])
        return s.getvalue()

    p.stdin.write(row_line({c: c for c in cols}))
    results, timing = [], []
    for i, r in enumerate(rows):
        t0 = time.time()
        p.stdin.write(row_line(r))
        p.stdin.flush()
        ans = None
        for line in p.stdout:
            if line.startswith(f"RESULT,{r['filename']},"):
                ans = line.strip().split(",")
                break
        dt = time.time() - t0
        if ans is None:
            sys.exit("serve exited; see serve.stderr.log")
        results.append(ans[1:6])
        timing.append((r["filename"], round(dt, 3)))
        print(f"[{i + 1}/{len(rows)}] {r['filename']} {ans[2]} {dt:.1f}s", flush=True)
    p.stdin.close()
    p.wait(timeout=60)
    err_log.close()

    with open(os.path.join(a.out, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "status", "lat", "lon", "confidence"])
        w.writerows(results)
    with open(os.path.join(a.out, "timing.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "seconds"])
        w.writerows(timing)

    # diagnostics from the per-image info lines in stderr
    info = {}
    with open(os.path.join(a.out, "serve.stderr.log")) as f:
        for line in f:
            name, _, rest = line.partition(": ")
            if name.endswith(".png") and " {" in rest:
                try:
                    info[name] = ast.literal_eval(rest[rest.index("{"):].strip())
                except (ValueError, SyntaxError):
                    pass
    gt = {r["filename"]: r for r in rows}
    with open(os.path.join(a.out, "diag.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "status", "alt", "sc_dist_m", "err_m", "level", "preview_gsd", "rank",
                    "inliers", "matches", "ratio", "scale", "rot", "seconds"])
        for (name, status, lat, lon, _), (_, dt) in zip(results, timing):
            r, d = gt[name], info.get(name, {})
            b = d.get("best") or {}
            g = (float(r["lat_gtruth"]), float(r["lon_gtruth"])) if r.get("lat_gtruth") else None
            bl = b.get("lat")
            err = hav(bl, b["lon"], *g) if (g and bl is not None) else ""
            scd = hav(float(r["lat_sc"]), float(r["lon_sc"]), *g) if g else ""
            w.writerow([name, status, r["alt"], scd and round(scd), err and round(err, 1), d.get("level"),
                        d.get("preview_gsd"), b.get("rank"), b.get("inliers"), b.get("matches"),
                        b.get("ratio") and round(b["ratio"], 3), b.get("scale") and round(b["scale"], 3),
                        b.get("rot") and round(b["rot"], 1), dt])
    if a.score:
        subprocess.run([sys.executable, a.score, os.path.join(a.out, "results.csv"), meta_path,
                        "--json", os.path.join(a.out, "score.json")])


if __name__ == "__main__":
    main()
