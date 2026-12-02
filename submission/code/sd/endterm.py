"""End-term entry point (ideaForge end-term guidelines, section 1.1):

    code/run <preprocessed_reference_dir> <input_dir> <output_path>

- <preprocessed_reference_dir>: the artefacts folder written by `code/preprocess <raw_reference_dir> <out_dir>`
  (index.json, tiles.npy, tokens.npy, sat_means.npz, pyramid/, and map/ = lossless copy of the reference rasters).
- <input_dir>: the UAV images and their metadata CSV. The CSV is <input_dir>/metadata.csv, or the only *.csv in
  <input_dir>; the images are in <input_dir>/images/ if that folder exists, else in <input_dir> itself.
- <output_path>: CSV written here, one row per image in the listed order: filename,status,lat,lon,confidence.
  status is "match" or "no_match"; a no_match row has empty lat, lon and confidence. Rows are flushed to disk as
  they are produced, so a partial run still leaves every answered row.

Images are processed one at a time, in the order of the CSV. Each image is answered within 30 s: the rows go through
the same supervisor as `run serve` (sd/supervisor.py): the worker answers by HARD_DEADLINE_S (29.5 s), the supervisor
answers by BACKSTOP_S (29.8 s) whatever happens, and a crashed or hung worker costs only its own row. Columns that
carry ground truth (any name containing "gtruth") are dropped before the solution sees a row. Each image is answered
on its own (no information is shared between images).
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
    sys.exit("usage: run <preprocessed_reference_dir> <input_dir> <output_path>")


def find_input(input_dir):
    """(metadata csv path, images dir)."""
    meta = os.path.join(input_dir, "metadata.csv")
    if not os.path.isfile(meta):
        csvs = sorted(glob.glob(os.path.join(input_dir, "*.csv")))
        if len(csvs) != 1:
            usage(f"{input_dir}: expected metadata.csv or exactly one *.csv, found {len(csvs)}")
        meta = csvs[0]
    images = os.path.join(input_dir, "images")
    return meta, images if os.path.isdir(images) else input_dir


def read_rows(meta_path):
    """(header with the image name first, rows) in the listed order; ground-truth columns removed."""
    with open(meta_path, newline="") as f:
        rd = csv.DictReader(f)
        rows = [r for r in rd]
        cols = [c for c in (rd.fieldnames or []) if "gtruth" not in c.lower()]
    name = next((c for c in cols if c.strip().lower() in NAME_COLUMNS), None)
    if name is None:
        usage(f"{meta_path}: no image-name column (one of {', '.join(NAME_COLUMNS)})")
    header = [name] + [c for c in cols if c != name]
    if name != "filename":            # the solution reads the name from meta["filename"]
        header = ["filename"] + header[1:]
        for r in rows:
            r["filename"] = r[name]
    return header, rows


class ResultFile:
    """File-like sink for the supervisor's output: RESULT lines become CSV rows on disk, flushed one by one."""

    def __init__(self, path):
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(OUT_HEADER)
        self.names = []
        self.buf = ""
        self.t = None    # when the previous row was answered (or READY): rows are served one after another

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
                if self.t is not None:   # per-image latency, read by endterm/e2e/score.py
                    print(f"[endterm] row {len(self.names)} {parts[0]} {parts[1]} {now - self.t:.2f} s",
                          file=sys.stderr, flush=True)
                self.t = now
        return len(s)

    def flush(self):
        self.f.flush()

    def close(self):
        self.f.close()


def configure(ref_dir, images_dir):
    """Point the solution at the artefacts and the images (before sd.settings is imported anywhere)."""
    os.environ["SD_PREPROCESS"] = ref_dir
    map_copy = os.path.join(ref_dir, "map")
    if os.path.isdir(map_copy):
        os.environ["SD_MAP"] = map_copy
    os.environ["SD_IMAGES"] = images_dir


def main(argv):
    if len(argv) != 3:
        usage()
    ref_dir, input_dir, out_path = (os.path.abspath(a) for a in argv)
    if not os.path.isfile(os.path.join(ref_dir, "index.json")):
        usage(f"{ref_dir}: not a preprocessed reference folder (no index.json; run code/preprocess first)")
    if not os.path.isdir(input_dir):
        usage(f"{input_dir}: no such folder")
    meta_path, images_dir = find_input(input_dir)
    header, rows = read_rows(meta_path)
    configure(ref_dir, images_dir)

    from .supervisor import Supervisor   # imports sd.settings, which reads the environment set above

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
        # every listed image gets exactly one row, even if the run stopped early
        done = set(out.names)
        for r in rows:
            if r["filename"] not in done:
                out.write(f"RESULT,{r['filename']},no_match,,,\n")
        out.close()
    print(f"[endterm] {len(rows)} images -> {out_path}", file=sys.stderr, flush=True)
