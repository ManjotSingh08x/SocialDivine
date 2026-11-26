"""Portable HTML gallery: correct top-1, distant failures, raw-to-centred CLS regressions.

Reads existing CSVs, query previews and tile PNGs. No model, embedding arrays,
source GeoTIFFs, GPU or retrieval rerun required. Default baseline: raw CLS.
"""
import argparse
import base64
from functools import lru_cache
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


FOLDERS = {"cls": "cls", "patch_concat": "", "pca_patch_cls": "pca_patch_cls"}
CSV = "per_frame_dinov3_l16.csv"


def read_results(path, variant="raw"):
    if not path.is_file():
        raise FileNotFoundError(f"Missing results: {path}. Finish this retrieval run first.")
    d = pd.read_csv(path)
    d = d[d.level == "auto_cover"]
    if "variant" in d:
        d = d[d.variant == variant]
    if d.filename.duplicated().any():
        raise ValueError(f"Expected one auto_cover result per query in {path}")
    return d.set_index("filename")


def distance_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2)**2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2)**2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def with_distances(results, tiles, truth):
    d = results.copy()
    if not d.index.isin(truth.index).all():
        raise ValueError("Result filenames do not match selected_frames.csv")
    chosen = d.top_tile.fillna("").ne("")
    if not d.loc[chosen, "top_tile"].isin(tiles.index).all():
        raise ValueError("Result top_tile names do not match tiles.csv")
    d["distance_m"] = distance_m(d.top_tile.map(tiles.center_lat), d.top_tile.map(tiles.center_lon),
                                  truth.lat_gtruth.reindex(d.index), truth.lon_gtruth.reindex(d.index))
    return d


def select_groups(baseline, raw, centred, n, far_m, seed):
    valid = baseline.top_tile.fillna("").ne("")
    good = baseline[valid & baseline["rank"].eq(1)]
    good = good.sample(min(n, len(good)), random_state=seed)
    far = baseline[valid & ~baseline["rank"].eq(1) & baseline.distance_m.ge(far_m)]
    far = far.sort_values(["distance_m"], ascending=False, kind="stable").head(n)
    pair = raw[["rank", "selected_gsd", "n_candidates"]].join(
        centred[["rank", "selected_gsd", "n_candidates"]], how="inner", lsuffix="_raw", rsuffix="_centred")
    same = (np.isclose(pair.selected_gsd_raw, pair.selected_gsd_centred)
            & pair.n_candidates_raw.eq(pair.n_candidates_centred))
    regressed = pair[same & pair.rank_raw.eq(1) & ~pair.rank_centred.eq(1)].index
    regressed = centred.loc[regressed]
    regressed = regressed[regressed.top_tile.fillna("").ne("")]
    regressed = regressed.sort_values("distance_m", ascending=False, kind="stable").head(n)
    return good, far, regressed


@lru_cache(maxsize=16)
def transformer(crs):
    from pyproj import Transformer
    return Transformer.from_crs("EPSG:4326", crs, always_xy=True)


def ground_xy(crs, lat, lon):
    if str(crs).upper() in ("EPSG:4326", "OGC:CRS84"):
        return lon, lat
    return transformer(str(crs)).transform(lon, lat)


def truth_tile(tiles, row, gsd):
    candidates = tiles[np.isclose(tiles.gsd, gsd)]
    matches = []
    for crs, group in candidates.groupby("crs"):
        x, y = ground_xy(crs, row.lat_gtruth, row.lon_gtruth)
        match = group[(group.left <= x) & (x <= group.right) & (group.bottom <= y) & (y <= group.top)]
        matches.extend(match.index)
    if not matches:
        return None
    subset = candidates.loc[matches]
    if "valid_fraction" in subset:
        subset = subset.sort_values("valid_fraction", ascending=False, kind="stable")
    return subset.index[0]


def safe_image(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Image path escapes its input folder: {relative}")
    return path


def panel(path, caption, tile=None, truth=None):
    """Embed image bytes in HTML; mark unshifted tile centre and truth if inside."""
    if not path.is_file():
        return f'<figure><div class="missing">Missing image: {escape(str(path))}</div><figcaption>{escape(caption)}</figcaption></figure>'
    with Image.open(path) as source:
        im = source.convert("RGB")
    if tile is not None:
        draw = ImageDraw.Draw(im)
        w, h = im.size
        cx, cy = (w - 1) / 2, (h - 1) / 2
        draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), outline="#00ffff", width=2)
        x, y = ground_xy(tile.crs, truth.lat_gtruth, truth.lon_gtruth)
        inside = tile.left <= x <= tile.right and tile.bottom <= y <= tile.top
        if inside:
            px = (x - tile.left) / (tile.right - tile.left) * (w - 1)
            py = (tile.top - y) / (tile.top - tile.bottom) * (h - 1)
            draw.line((px - 7, py, px + 7, py), fill="#ff4545", width=3)
            draw.line((px, py - 7, px, py + 7), fill="#ff4545", width=3)
        caption += " · GT inside tile" if inside else " · GT outside tile"
    buf = BytesIO()
    im.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f'<figure><a href="data:image/png;base64,{encoded}" target="_blank"><img src="data:image/png;base64,{encoded}" alt="{escape(caption, quote=True)}"></a><figcaption>{escape(caption)}</figcaption></figure>'


def description(label, result):
    rank = "no correct candidate" if pd.isna(result["rank"]) else f"GT rank {int(result['rank'])}"
    return f"{label}: {rank}; top centre distance {result.distance_m:.1f} m; tile {result.top_tile}"


def build_gallery(run, output, baseline_name="cls", n=10, far_m=1000, seed=42):
    tiles = pd.read_csv(run / "tiles.csv").set_index("file", verify_integrity=True)
    truth = pd.read_csv(run / "selected_frames.csv").set_index("filename", verify_integrity=True)
    raw = with_distances(read_results(run / "cls" / CSV), tiles, truth)
    centred = with_distances(read_results(run / "cls_centred" / CSV, "centred"), tiles, truth)
    baseline = raw if baseline_name == "cls" else with_distances(
        read_results(run / FOLDERS[baseline_name] / CSV), tiles, truth)
    good, far, regressed = select_groups(baseline, raw, centred, n, far_m, seed)
    groups = [("Correct top-1", f"{baseline_name}: top tile contains ground truth; seeded sample.", good),
              ("Distant incorrect top-1", f"{baseline_name}: top centre is at least {far_m:g} m from truth; farthest first.", far),
              ("Correct raw CLS → incorrect centred CLS", "Same query, covering GSD and candidate count; largest centred distances first.", regressed)]
    content, selected = [], []
    for group_id, (title, rule, examples) in enumerate(groups):
        content.append(f"<section><h2>{escape(title)} ({len(examples)}/{n})</h2><p>{escape(rule)}</p>")
        if len(examples) < n:
            content.append(f'<p class="notice">Only {len(examples)} qualifying examples are available; no duplicates added.</p>')
        for filename, result in examples.iterrows():
            gt = truth.loc[filename]
            content.append(f'<article><h3>{escape(str(filename))}</h3><p>Altitude {gt.alt:.1f} m · selected GSD {result.selected_gsd:g} m/px · {int(result.n_candidates)} candidates</p><div class="images">')
            query_path = safe_image(run / "queries", str(Path(Path(filename).stem) / "north_up_preview.png"))
            content.append(panel(query_path, "Thermal query — north-up encoder preview"))
            selections = [("Raw CLS", raw.loc[filename]), ("Centred CLS", result)] if group_id == 2 else [(baseline_name, result)]
            for label, match in selections:
                tile = tiles.loc[match.top_tile]
                content.append(panel(safe_image(run / "tiles", match.top_tile), description(label, match), tile, gt))
            if group_id != 2:
                correct = truth_tile(tiles, gt, result.selected_gsd)
                if correct is not None:
                    content.append(panel(safe_image(run / "tiles", correct), "Reference tile containing GT (context)", tiles.loc[correct], gt))
                else:
                    content.append('<figure><div class="missing">No tile at this GSD contains ground truth.</div></figure>')
            content.append("</div></article>")
            selected.append(dict(group=title, filename=filename, top_tile=result.top_tile,
                                 selected_gsd=result.selected_gsd, rank=result["rank"], distance_m=result.distance_m,
                                 raw_top_tile=raw.loc[filename].top_tile if group_id == 2 else ""))
        content.append("</section>")
    html = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ref2 retrieval matches</title><style>
body{font-family:system-ui,sans-serif;margin:24px;background:#111827;color:#e5e7eb;max-width:1300px}h1,h2{color:#fff}
article{background:#1f2937;padding:18px;margin:16px 0;border-radius:10px}h3{overflow-wrap:anywhere}
.images{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}figure{margin:0;min-width:0}
img{width:100%;height:auto;background:#000;image-rendering:auto}figcaption{font-size:13px;margin-top:8px;overflow-wrap:anywhere}
.missing,.notice{color:#fcd34d}.missing{padding:40px 12px;border:1px dashed #6b7280}section{margin:40px 0}
@media(max-width:700px){.images{grid-template-columns:1fr}}@media print{body{background:white;color:black}article{break-inside:avoid;background:#eee}h1,h2{color:black}}
</style></head><body><h1>Ref2 retrieval matches</h1>
<p>Red cross: ground truth, shown only when inside the tile. Cyan circle: unshifted tile centre.
Distances are top-1 tile-centre to ground-truth distances, without query offset correction.
Query and tile images are north-up; their ground footprints may differ. The context tile is one valid example, not a ranked prediction.</p>
""" + "".join(content) + "</body></html>"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    pd.DataFrame(selected, columns=["group", "filename", "top_tile", "selected_gsd", "rank", "distance_m", "raw_top_tile"]) \
        .to_csv(output.with_suffix(".csv"), index=False)
    print(f"Saved {output.resolve()} (self-contained; copy to any PC and open in a browser)")
    print(f"Examples: {len(good)} correct, {len(far)} distant, {len(regressed)} harmed by centring")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=Path("artifacts/ref2-dinov3-l16-patch-concat-top450"))
    ap.add_argument("--output", type=Path, help="Default: <run>/match_gallery.html")
    ap.add_argument("--baseline", choices=list(FOLDERS), default="cls", help="Experiment for the first two groups")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--far-m", type=float, default=1000, help="Minimum centre distance for distant failures (metres)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.n < 1 or not np.isfinite(args.far_m) or args.far_m <= 0:
        ap.error("Require n >= 1 and finite far-m > 0")
    build_gallery(args.run, args.output or args.run / "match_gallery.html", args.baseline, args.n, args.far_m, args.seed)


if __name__ == "__main__":
    main()
