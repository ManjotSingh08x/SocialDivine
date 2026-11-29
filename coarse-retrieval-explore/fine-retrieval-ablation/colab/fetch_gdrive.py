#!/usr/bin/env python3
"""Colab side. Copies the big originals from the team's shared Drive folder into MyDrive/socialdivine (Google to
Google, fast; no laptop upload). Idempotent: a file already present and verified is skipped.

  python3 fetch_gdrive.py [--drive /content/drive/MyDrive/socialdivine]

maps/<name>.zip   the 4 Cartosat-3 deliveries we use (manifest.json "maps"); verified by the BAND.tif CRC32 and size
                  in the zip's central directory, which must equal the laptop's values
data/d1.zip       the drone set (500 thermal frames + metadata.csv)
Needs `pip install gdown` and the folder shared by link.
"""
import argparse
import json
import os
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))


def band_ok(path, want):
    try:
        with zipfile.ZipFile(path) as z:
            m = next(i for i in z.infolist() if i.filename.endswith("BAND.tif"))
            return m.CRC == want["band_crc32"] and m.file_size == want["band_size"]
    except (zipfile.BadZipFile, StopIteration, OSError):
        return False


def frames_ok(path, n):
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
        return sum(x.endswith(".png") for x in names) == n and any(x.endswith("metadata.csv") for x in names)
    except (zipfile.BadZipFile, OSError):
        return False


def fetch(gid, dest):
    tmp = dest + ".part"
    subprocess.run([sys.executable, "-m", "gdown", "--fuzzy", "-O", tmp, f"https://drive.google.com/uc?id={gid}"],
                   check=True)
    os.replace(tmp, dest)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", default="/content/drive/MyDrive/socialdivine")
    a = ap.parse_args(argv)
    man = json.load(open(os.path.join(HERE, "manifest.json")))
    os.makedirs(os.path.join(a.drive, "maps"), exist_ok=True)
    os.makedirs(os.path.join(a.drive, "data"), exist_ok=True)
    bad = []
    for name, m in man["maps"].items():
        dest = os.path.join(a.drive, "maps", name)
        if not (os.path.exists(dest) and band_ok(dest, m)):
            print(f"fetching {name} -> {m['scene']}", flush=True)
            fetch(m["gdrive_id"], dest)
        ok = band_ok(dest, m)
        print(f"{name}: {'OK' if ok else 'MISMATCH'} (BAND.tif crc32 {m['band_crc32']}, {m['band_size']} B)", flush=True)
        bad += [] if ok else [name]
    for name, m in man["drone"].items():
        dest = os.path.join(a.drive, "data", name)
        if not (os.path.exists(dest) and frames_ok(dest, m["frames"])):
            print(f"fetching {name}", flush=True)
            fetch(m["gdrive_id"], dest)
        ok = frames_ok(dest, m["frames"])
        print(f"{name}: {'OK' if ok else 'MISMATCH'} ({m['frames']} frames + metadata.csv)", flush=True)
        bad += [] if ok else [name]
    if bad:
        raise SystemExit(f"not verified: {bad}")
    print("all originals in Drive and verified")


if __name__ == "__main__":
    main()
