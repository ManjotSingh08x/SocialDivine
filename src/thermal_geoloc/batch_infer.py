"""Batch localization entry point over a folder of UAV images and metadata CSV.

Processes each image independently in CSV order through the fault-isolated supervisor
(thermal_geoloc/supervisor.py):
  - <ref_dir>: preprocessed reference artefacts directory containing index.json, tiles.npy,
    tokens.npy, sat_means.npz, pyramid/, and optional map/ & dem/.
  - <input_dir>: UAV images and metadata CSV (<input_dir>/metadata.csv or the sole *.csv;
    images in <input_dir>/images/ if present, else <input_dir>).
  - <output_path>: CSV written row by row: filename,status,lat,lon,confidence.
    Ground-truth columns (names containing "gtruth") are stripped prior to inference.
"""
import csv
import glob
import io
import os
import sys
import time

NAME_COLUMNS = ("filename", "name", "image", "image_name", "file")
OUT_HEADER = ["filename", "status", "lat", "lon", "confidence"]


def usage(msg=None):
    if msg:
        print(f"error: {msg}", file=sys.stderr)
    sys.exit("usage: thermal-geoloc-infer --ref-dir <dir> --input-dir <dir> --output <csv>")


def find_input(input_dir):
    """Return (metadata_csv_path, images_dir)."""
    meta = os.path.join(input_dir, "metadata.csv")
    if not os.path.isfile(meta):
        csvs = sorted(glob.glob(os.path.join(input_dir, "*.csv")))
        if len(csvs) != 1:
            usage(f"{input_dir}: expected metadata.csv or exactly one *.csv, found {len(csvs)}")
        meta = csvs[0]
    images = os.path.join(input_dir, "images")
    return meta, images if os.path.isdir(images) else input_dir


def read_rows(meta_path):
    """Return (header with 'filename' first, rows) in listed order with ground-truth columns stripped."""
    with open(meta_path, newline="") as f:
        rd = csv.DictReader(f)
        rows = [r for r in rd]
        cols = [c for c in (rd.fieldnames or []) if "gtruth" not in c.lower()]
    name = next((c for c in cols if c.strip().lower() in NAME_COLUMNS), None)
    if name is None:
        usage(f"{meta_path}: no image-name column (one of {', '.join(NAME_COLUMNS)})")
    header = [name] + [c for c in cols if c != name]
    if name != "filename":
        header = ["filename"] + header[1:]
        for r in rows:
            r["filename"] = r[name]
    return header, rows


class ResultFile:
    """File-like sink for supervisor output: RESULT lines become flushed CSV rows on disk."""

    def __init__(self, path):
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(OUT_HEADER)
        self.names = []
        self.buf = ""
        self.t = None

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line == "READY":
                self.t = time.monotonic()
            if line.startswith("RESULT,"):
                parts = next(csv.reader([line]))[1:]
                parts = (parts + [""] * 5)[:5]
                if parts[1] != "match" or not parts[2] or not parts[3]:
                    parts = [parts[0], "no_match", "", "", ""]
                self.w.writerow(parts)
                self.names.append(parts[0])
                self.f.flush()
                os.fsync(self.f.fileno())
                now = time.monotonic()
                if self.t is not None:
                    print(f"[batch] row {len(self.names)} {parts[0]} {parts[1]} {now - self.t:.2f} s",
                          file=sys.stderr, flush=True)
                self.t = now
        return len(s)

    def flush(self):
        self.f.flush()

    def close(self):
        self.f.close()


def configure(ref_dir, images_dir):
    """Configure environment paths before thermal_geoloc.settings is imported."""
    os.environ["GEOLOC_PREPROCESS"] = ref_dir
    map_copy = os.path.join(ref_dir, "map")
    if os.path.isdir(map_copy):
        os.environ["GEOLOC_MAP"] = map_copy
    os.environ["GEOLOC_IMAGES"] = images_dir


def main(argv):
    if len(argv) != 3:
        usage()
    ref_dir, input_dir, out_path = (os.path.abspath(a) for a in argv)
    if not os.path.isfile(os.path.join(ref_dir, "index.json")):
        usage(f"{ref_dir}: not a preprocessed reference folder (no index.json; run preprocessing first)")
    if not os.path.isdir(input_dir):
        usage(f"{input_dir}: no such folder")
    meta_path, images_dir = find_input(input_dir)
    header, rows = read_rows(meta_path)
    configure(ref_dir, images_dir)

    from .supervisor import Supervisor   # imports settings after environment configuration

    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow([r.get(c, "") for c in header])
    text.seek(0)
    out = ResultFile(out_path)
    try:
        Supervisor().run(text, out)
    finally:
        # Guarantee every listed image gets exactly one row, even if interrupted early
        done = set(out.names)
        for r in rows:
            if r["filename"] not in done:
                out.write(f"RESULT,{r['filename']},no_match,,,\n")
        out.close()
    print(f"[batch] {len(rows)} images -> {out_path}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
