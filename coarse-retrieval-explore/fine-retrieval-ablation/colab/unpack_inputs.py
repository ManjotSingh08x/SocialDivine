#!/usr/bin/env python3
"""Colab side (called by bootstrap.sh). Originals on Drive -> the local layout the code expects. Idempotent.

  maps/<delivery>.zip : BAND.tif -> refdata/satellite/cartosat3_pan/<scene>/<scene>.tif   (4 in parallel; zipfile checks
                        the CRC32 at the end of each read; scene names from manifest.json)
  data/d1.zip         : images/*.png + images/metadata.csv -> refdata/drone/d1/frames/*.png + refdata/drone/d1/metadata.csv
"""
import argparse
import json
import os
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def extract_band(job):
    zpath, out, size = job
    if os.path.exists(out) and os.path.getsize(out) == size:
        return f"have {os.path.basename(out)}"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with zipfile.ZipFile(zpath) as zf:
        b = next(i for i in zf.infolist() if i.filename.endswith("BAND.tif"))
        with zf.open(b) as r, open(out + ".part", "wb") as w:
            shutil.copyfileobj(r, w, 64 << 20)
    os.replace(out + ".part", out)
    return f"extracted {os.path.basename(zpath)} -> {os.path.basename(out)}"


def unpack_drone(zpath, out, n):
    frames = os.path.join(out, "frames")
    if os.path.exists(os.path.join(out, "metadata.csv")) and os.path.isdir(frames) and len(os.listdir(frames)) == n:
        return f"have drone d1 ({n} frames)"
    os.makedirs(frames, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        for i in z.infolist():
            base = os.path.basename(i.filename)
            if base.endswith(".png"):
                dst = os.path.join(frames, base)
            elif base == "metadata.csv":
                dst = os.path.join(out, "metadata.csv")
            else:
                continue
            with z.open(i) as r, open(dst, "wb") as w:
                shutil.copyfileobj(r, w)
    got = len(os.listdir(frames))
    if got != n:
        raise SystemExit(f"d1: {got} frames, expected {n}")
    return f"unpacked drone d1 ({got} frames)"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", required=True)
    ap.add_argument("--repo", required=True)
    a = ap.parse_args(argv)
    man = json.load(open(os.path.join(HERE, "manifest.json")))
    sat = os.path.join(a.repo, "refdata", "satellite", "cartosat3_pan")
    jobs = [(os.path.join(a.drive, "maps", name), os.path.join(sat, m["scene"], m["scene"] + ".tif"), m["band_size"])
            for name, m in man["maps"].items()]
    with ProcessPoolExecutor(len(jobs)) as ex:
        for msg in ex.map(extract_band, jobs):
            print(msg, flush=True)
    (name, m), = man["drone"].items()
    print(unpack_drone(os.path.join(a.drive, "data", name), os.path.join(a.repo, "refdata", "drone", "d1"), m["frames"]))


if __name__ == "__main__":
    main()
