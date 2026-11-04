"""Option B multi-scale retrieval: thermal frame -> north-up valid square -> DINOv3 CLS -> satellite tiles.

Three sub-commands, run in this order:

  levels  For every frame in metadata.csv, project the image border onto flat ground (tilt + lens distortion),
          find the largest north-up square fully inside that footprint, and the GSD that fits the square into
          --size pixels. Build a GSD ladder (default sqrt(2) spacing) covering those GSDs.
  build   Cut the satellite map into --size x --size tiles (50% overlap) at every level, encode each tile
          with DINOv3 and store L2-normalised CLS vectors and tile centres per level.
  query   For each frame: pick the finest level whose GSD >= the needed GSD, render the square from the raw
          thermal frame at that GSD, encode it, rank that level's tiles by cosine similarity and convert the
          best tile centre to a WGS84 estimate of the point below the UAV.

Assumptions: flat ground at take-off height (height above ground = alt); camera model and mount as in the
problem statement. Ground truth (lat_gtruth/lon_gtruth) is read only by `query` to report errors.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds


# ---------------------------------------------------------------- geometry

def wrap(a):
    """Angles stored as 0-360 deg -> -180..180 deg."""
    return (np.asarray(a, float) + 180) % 360 - 180


def rot_x(a):
    a = np.radians(a); c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    a = np.radians(a); c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    a = np.radians(a); c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# Camera axes (x right, y down, z optical) in body FRD axes: image right = UAV left, image down = UAV front.
R_BODY_CAM = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)


def camera(row):
    """Intrinsics K, distortion (OpenCV order k1 k2 p1 p2 k3) and camera-to-NED rotation for one frame."""
    K = np.array([[row.cam_fx, 0, row.cam_cx], [0, row.cam_fy, row.cam_cy], [0, 0, 1]])
    dist = np.array([row.cam_k1, row.cam_k2, row.cam_p1, row.cam_p2, row.cam_k3])
    R = rot_z(row.yaw) @ rot_y(wrap(row.pitch)) @ rot_x(wrap(row.roll)) @ R_BODY_CAM
    return K, dist, R


def footprint(row, frame_wh, margin_px, n_per_edge=100):
    """Image border projected onto flat ground row.alt below the camera, as (N, E) metres from the nadir."""
    w, h = frame_wh
    x0, x1, y0, y1 = margin_px - 0.5, w - 0.5 - margin_px, margin_px - 0.5, h - 0.5 - margin_px
    t = np.linspace(0, 1, n_per_edge, endpoint=False)
    border = np.concatenate([np.c_[x0 + t * (x1 - x0), np.full(n_per_edge, y0)],
                             np.c_[np.full(n_per_edge, x1), y0 + t * (y1 - y0)],
                             np.c_[x1 - t * (x1 - x0), np.full(n_per_edge, y1)],
                             np.c_[np.full(n_per_edge, x0), y1 - t * (y1 - y0)]])
    K, dist, R = camera(row)
    xn = cv2.undistortPoints(border.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    rays = R @ np.c_[xn, np.ones(len(xn))].T
    if (rays[2] <= 0).any():
        raise ValueError(f"{row.filename}: part of the image border looks above the horizon")
    return (rays[:2] * row.alt / rays[2]).T


def inscribed_square(ne, res_m):
    """Largest north-up square inside polygon ne = (N, E). Returns (centre_N, centre_E, side_m)."""
    N, E = ne[:, 0], ne[:, 1]
    e0, n0 = E.min(), N.max()  # grid origin: west and north edges
    rows = int(np.ceil((n0 - N.min()) / res_m)) + 1
    cols = int(np.ceil((E.max() - e0) / res_m)) + 1
    mask = np.zeros((rows, cols), np.uint8)
    pts = np.round(np.c_[(E - e0) / res_m, (n0 - N) / res_m]).astype(np.int32)
    cv2.fillPoly(mask, [pts], 1)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)

    def fits(k):
        return cv2.erode(mask, np.ones((k, k), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)

    lo, hi = 1, min(rows, cols)
    while lo < hi:  # largest k for which some k x k block of cells is fully inside
        k = (lo + hi + 1) // 2
        lo, hi = (k, hi) if fits(k).any() else (lo, k - 1)
    cells = np.argwhere(fits(lo))
    r, c = cells[np.argmin(((cells - cells.mean(0)) ** 2).sum(1))]  # most central admissible position
    centre_r, centre_c = r - lo // 2 + (lo - 1) / 2, c - lo // 2 + (lo - 1) / 2  # cv2 kernel anchor = k // 2
    return n0 - centre_r * res_m, e0 + centre_c * res_m, lo * res_m


def square_geometry(row, cfg):
    ne = footprint(row, cfg["frame_wh"], cfg["margin_px"])
    return inscribed_square(ne, cfg["square_res_px"] * row.alt / row.cam_fx)


def choose_level(levels, gsd_needed):
    """Index of the finest level with GSD >= gsd_needed (the coarsest level if none is coarse enough)."""
    return np.minimum(np.searchsorted(levels, np.asarray(gsd_needed) * (1 - 1e-9)), len(levels) - 1)


# ---------------------------------------------------------------- satellite map and encoder

def stretch_to_uint8(img, low, high):
    return np.clip((img.astype(np.float32) - low) / (high - low) * 255, 0, 255).astype(np.uint8)


class SatMap:
    def __init__(self, path, rgb_bands, percentiles, sample_step=32):
        self.src = rasterio.open(path)
        interp = [ci.name for ci in self.src.colorinterp]
        self.bands = list(rgb_bands) if rgb_bands else [interp.index(c) + 1 for c in ("red", "green", "blue")]
        sample = self.src.read(self.bands, out_shape=(3, self.src.height // sample_step,
                                                      self.src.width // sample_step),
                               resampling=Resampling.average)
        valid = np.any(sample != 0, axis=0)
        self.low = [float(np.percentile(b[valid], percentiles[0])) for b in sample]
        self.high = [float(np.percentile(b[valid], percentiles[1])) for b in sample]

    def read(self, E, N, side_m, px):
        """North-up RGB uint8 tile of px x px centred on (E, N) covering side_m metres; area-averaged."""
        win = from_bounds(E - side_m / 2, N - side_m / 2, E + side_m / 2, N + side_m / 2, self.src.transform)
        raw = self.src.read(self.bands, window=win, out_shape=(3, px, px), resampling=Resampling.average)
        valid = np.any(raw != 0, axis=0)
        rgb = np.stack([stretch_to_uint8(raw[i], self.low[i], self.high[i]) for i in range(3)], axis=2)
        rgb[~valid] = 0
        return rgb, float(valid.mean())


def tile_centres(lo, hi, side, stride):
    """Centres of tiles of `side` metres stepping by `stride` from lo, plus one tile flush with hi."""
    if hi - lo <= side:
        return np.array([(lo + hi) / 2])
    starts = np.arange(lo, hi - side, stride)
    if hi - side - starts[-1] > 1e-6:
        starts = np.append(starts, hi - side)
    return starts + side / 2


class Encoder:
    """DINOv3 (Hugging Face transformers) -> L2-normalised CLS vector per image."""

    def __init__(self, model, device, precision, local_files_only):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        self.torch = torch
        self.device = torch.device(device)
        if precision == "auto":
            precision = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if self.device.type == "cuda" else "fp32"
        self.precision = precision
        self.dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
        self.processor = AutoImageProcessor.from_pretrained(model, local_files_only=local_files_only)
        self.model = AutoModel.from_pretrained(model, dtype=self.dtype,
                                               local_files_only=local_files_only).to(self.device).eval()
        self.patch = getattr(self.model.config, "patch_size", 16)

    def __call__(self, images):
        """images: list of H x W x 3 uint8 arrays of one size (multiples of the patch size)."""
        from PIL import Image
        h, w = images[0].shape[:2]
        pixels = self.processor(images=[Image.fromarray(im) for im in images], size={"height": h, "width": w},
                                do_resize=True, do_center_crop=False, return_tensors="pt")["pixel_values"]
        with self.torch.inference_mode():
            cls = self.model(pixel_values=pixels.to(self.device, self.dtype)).last_hidden_state[:, 0].float()
            cls = self.torch.nn.functional.normalize(cls, dim=1)
        return cls.cpu().numpy()


def make_encoder(args):
    return Encoder(args.model, args.device, args.precision, args.local_files_only)


# ---------------------------------------------------------------- query rendering

def render_square(img, row, centre_n, centre_e, gsd, px):
    """Resample the raw frame onto a north-up px x px grid at `gsd` m/px centred (centre_n, centre_e) m
    from the nadir. Returns float32 image with NaN where the grid falls outside the frame."""
    K, dist, R = camera(row)
    ratio = gsd / (row.alt / row.cam_fx)  # output pixel size in frame pixels (at the image centre)
    if ratio > 1:  # low-pass before downsampling to limit aliasing
        img = cv2.GaussianBlur(img, (0, 0), 0.5 * np.sqrt(ratio ** 2 - 1))
    off = (np.arange(px) - (px - 1) / 2) * gsd
    E, N = np.meshgrid(centre_e + off, centre_n - off)  # image rows run south
    rays = np.stack([N.ravel(), E.ravel(), np.full(N.size, row.alt)])  # NED, camera at origin
    cam = (R.T @ rays).T
    uv, _ = cv2.projectPoints(cam, np.zeros(3), np.zeros(3), K, dist)
    uv = uv.reshape(px, px, 2).astype(np.float32)
    out = cv2.remap(img, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    out[cam[:, 2].reshape(px, px) <= 0] = np.nan
    return out


def to_rgb(view, percentiles):
    valid = np.isfinite(view)
    low, high = np.percentile(view[valid], percentiles)
    gray = stretch_to_uint8(np.where(valid, view, low), low, high if high > low else low + 1)
    return np.repeat(gray[..., None], 3, axis=2)


def read_frame(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    return (img[..., 0] if img.ndim == 3 else img).astype(np.float32)


# ---------------------------------------------------------------- sub-commands

def cmd_levels(args):
    meta = pd.read_csv(args.metadata)
    cfg = {"size": args.size, "frame_wh": list(args.frame_size), "margin_px": args.margin_px,
           "square_res_px": args.square_res_px, "step": args.step, "metadata": str(args.metadata)}
    recs = []
    for row in meta.itertuples():
        cn, ce, side = square_geometry(row, cfg)
        recs.append({"filename": row.filename, "alt": row.alt, "square_centre_N_m": cn,
                     "square_centre_E_m": ce, "square_side_m": side, "gsd_needed": side / args.size})
    frames = pd.DataFrame(recs)
    if args.gsd:
        levels = np.sort(np.array(args.gsd, float))
    else:
        g_lo, g_hi = frames.gsd_needed.min(), frames.gsd_needed.max()
        n = int(np.floor(np.log(g_hi / g_lo) / np.log(args.step))) + 1
        levels = g_hi / args.step ** np.arange(n)[::-1]
    frames["level"] = choose_level(levels, frames.gsd_needed)
    frames["gsd_level"] = levels[frames.level]
    frames["fill"] = frames.gsd_needed / frames.gsd_level  # query width / tile width
    cfg["gsd_m"] = [float(g) for g in levels]
    args.work.mkdir(parents=True, exist_ok=True)
    (args.work / "levels.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    frames.to_csv(args.work / "frames.csv", index=False)
    for k, g in enumerate(levels):
        f = frames[frames.level == k]
        print(f"L{k}: {g:6.3f} m/px  tile {args.size * g:7.1f} m  frames {len(f):4d}"
              + (f"  alt {f.alt.min():.0f}-{f.alt.max():.0f} m  fill {f.fill.min():.2f}-{f.fill.max():.2f}"
                 if len(f) else ""))
    print(f"Wrote {args.work / 'levels.json'} and {args.work / 'frames.csv'}")


def cmd_build(args):
    cfg = json.loads((args.work / "levels.json").read_text(encoding="utf-8"))
    sat = SatMap(args.tif, args.rgb_bands, args.percentiles)
    enc = make_encoder(args)
    # "size" from this script's levels; "tile_px" from tools/option_b/satellite_grid.py levels (used by infer.py)
    size, b = int(cfg.get("size", cfg.get("tile_px", 0))), sat.src.bounds
    qdb = None
    if args.qdrant_url or args.qdrant_path:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "option_b"))
        import vector_db as vdb
        qdb = vdb.connect(args.qdrant_url, args.qdrant_path)
        if args.recreate and qdb.collection_exists(args.collection):
            qdb.delete_collection(args.collection)
        map_id = args.map_id or Path(args.tif).stem
    for k, g in enumerate(cfg["gsd_m"]):
        side = size * g
        stride = side * (1 - args.overlap)
        Es = tile_centres(b.left, b.right, side, stride)
        Ns = tile_centres(b.bottom, b.top, side, stride)[::-1]  # north first
        recs, descs, batch = [], [], []
        for i, N in enumerate(Ns):
            for j, E in enumerate(Es):
                rgb, valid = sat.read(E, N, side, size)
                if valid < args.min_valid:
                    continue
                batch.append(rgb)
                recs.append({"row": i, "col": j, "centre_E": E, "centre_N": N, "valid_fraction": valid})
                if len(batch) == args.batch_size:
                    descs.append(enc(batch)); batch = []
        if batch:
            descs.append(enc(batch))
        D, T = np.concatenate(descs), pd.DataFrame(recs)
        np.save(args.work / f"L{k}_desc.npy", D.astype(np.float16))
        T.to_csv(args.work / f"L{k}_tiles.csv", index=False)
        if qdb is not None:  # also push this level to Qdrant (tools/option_b/vector_db.py)
            vdb.upsert_level(qdb, args.collection, D, T, k, g, size, sat.src.crs.to_string(), map_id, args.model)
        print(f"L{k}: {g:.3f} m/px  {len(recs)} tiles of {side:.0f} m, stride {stride:.0f} m", flush=True)
    info = {"tif": str(args.tif), "crs": sat.src.crs.to_string(), "bands": sat.bands, "stretch_low": sat.low,
            "stretch_high": sat.high, "percentiles": args.percentiles, "overlap": args.overlap,
            "min_valid": args.min_valid, "model": args.model, "precision": enc.precision}
    (args.work / "build.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Wrote tile descriptors to {args.work}")


def cmd_query(args):
    cfg = json.loads((args.work / "levels.json").read_text(encoding="utf-8"))
    build = json.loads((args.work / "build.json").read_text(encoding="utf-8"))
    levels = np.array(cfg["gsd_m"])
    descs = [np.load(args.work / f"L{k}_desc.npy").astype(np.float32) for k in range(len(levels))]
    tiles = [pd.read_csv(args.work / f"L{k}_tiles.csv") for k in range(len(levels))]
    to_map = Transformer.from_crs("EPSG:4326", build["crs"], always_xy=True)
    to_wgs = Transformer.from_crs(build["crs"], "EPSG:4326", always_xy=True)
    enc = make_encoder(args)
    meta = pd.read_csv(args.metadata or args.images / "metadata.csv")
    if args.frames:
        meta = meta[meta.filename.isin(args.frames)]
    meta = meta.iloc[:args.limit] if args.limit else meta
    views = args.work / "query_views"
    views.mkdir(exist_ok=True)

    recs, topk_recs = [], []
    for row in meta.itertuples():
        cn, ce, side = square_geometry(row, cfg)
        k = int(choose_level(levels, side / cfg["size"]))
        g = levels[k]
        px = max(enc.patch, min(cfg["size"], int(side / g) // enc.patch * enc.patch))
        view = render_square(read_frame(args.images / row.filename), row, cn, ce, g, px)
        rgb = to_rgb(view, args.percentiles)
        cv2.imwrite(str(views / row.filename), rgb)
        sim = descs[k] @ enc([rgb])[0]
        cand = tiles[k]
        keep = np.ones(len(cand), bool)
        if args.radius_m:
            e0, n0 = to_map.transform(row.lon_sc, row.lat_sc)
            keep = np.hypot(cand.centre_E - e0, cand.centre_N - n0) <= args.radius_m
        idx = np.flatnonzero(keep)[np.argsort(-sim[keep])[:args.top_k]]
        if len(idx) == 0:  # no stored tile within --radius-m (or the level has no tiles): no estimate
            rec = {"filename": row.filename, "alt": row.alt, "level": k, "gsd_m": g, "query_px": px,
                   "square_side_m": side, "n_candidates": 0, "top1_cos": np.nan, "margin_cos": np.nan,
                   "est_lat": np.nan, "est_lon": np.nan, "est_E": np.nan, "est_N": np.nan}
            if hasattr(row, "lat_gtruth"):  # counted as a miss at every tolerance
                rec.update(err_top1_m=np.nan, err_best_topk_m=np.nan,
                           tile_stride_m=cfg["size"] * g * (1 - build["overlap"]))
            recs.append(rec)
            print(f"{row.filename}  L{k} {g:.2f} m/px  no candidate tiles"
                  + (f" within {args.radius_m:g} m of (lat_sc, lon_sc)" if args.radius_m else ""), flush=True)
            continue
        est_E = cand.centre_E.values[idx] - ce  # tile centre = square centre -> shift back to the nadir
        est_N = cand.centre_N.values[idx] - cn
        lon, lat = to_wgs.transform(est_E[0], est_N[0])
        rec = {"filename": row.filename, "alt": row.alt, "level": k, "gsd_m": g, "query_px": px,
               "square_side_m": side, "n_candidates": int(keep.sum()), "top1_cos": float(sim[idx[0]]),
               "margin_cos": float(sim[idx[0]] - sim[idx[1]]) if len(idx) > 1 else np.nan,
               "est_lat": lat, "est_lon": lon, "est_E": est_E[0], "est_N": est_N[0]}
        # Top-k tiles: idx indexes L{k}_tiles.csv rows (row 0 = north, col 0 = west); tiles below
        # --min-valid were skipped at build time, so idx is not a row-major grid id.
        side_tile = cfg["size"] * g
        top = cand.iloc[idx]
        topk = pd.DataFrame({"filename": row.filename, "rank": np.arange(1, len(idx) + 1), "level": k,
                             "desc_index": idx, "tile_row": top["row"].values, "tile_col": top["col"].values,
                             "tile_centre_E": top.centre_E.values, "tile_centre_N": top.centre_N.values,
                             "tile_left": top.centre_E.values - side_tile / 2,
                             "tile_right": top.centre_E.values + side_tile / 2,
                             "tile_bottom": top.centre_N.values - side_tile / 2,
                             "tile_top": top.centre_N.values + side_tile / 2,
                             "tile_valid_fraction": top.valid_fraction.values,
                             "cos": sim[idx], "est_E": est_E, "est_N": est_N})
        if hasattr(row, "lat_gtruth"):  # evaluation only
            gE, gN = to_map.transform(row.lon_gtruth, row.lat_gtruth)
            err = np.hypot(est_E - gE, est_N - gN)
            rec.update(err_top1_m=err[0], err_best_topk_m=err.min(), tile_stride_m=cfg["size"] * g * (1 - build["overlap"]))
            topk["err_m"] = err
        recs.append(rec)
        topk_recs.append(topk)
        print(f"{row.filename}  L{k} {g:.2f} m/px {px}px  cos {rec['top1_cos']:.3f}"
              + (f"  err {rec['err_top1_m']:.0f} m (best of top-{args.top_k}: {rec['err_best_topk_m']:.0f} m)"
                 if "err_top1_m" in rec else ""), flush=True)

    res = pd.DataFrame(recs)
    res.to_csv(args.work / "results.csv", index=False)
    (pd.concat(topk_recs, ignore_index=True) if topk_recs else pd.DataFrame()).to_csv(args.work / "topk.csv", index=False)
    n_empty = int((res.n_candidates == 0).sum())
    if n_empty:
        print(f"{n_empty} of {len(res)} frames had no candidate tiles (no estimate; counted as misses below)")
    if "err_top1_m" in res:
        for tol in args.tolerances:  # NaN <= tol is False, so frames without candidates count as misses
            print(f"within {tol:g} m: top-1 {(res.err_top1_m <= tol).mean():.3f}  "
                  f"top-{args.top_k} {(res.err_best_topk_m <= tol).mean():.3f}")
        print(f"median top-1 error {res.err_top1_m.median():.0f} m over {res.err_top1_m.notna().sum()} frames "
              "with an estimate")
    print(f"Wrote {args.work / 'results.csv'}, {args.work / 'topk.csv'} and rendered queries to {views}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--work", type=Path, default=Path("artifacts/option-b"),
                       help="Directory for levels.json, tile descriptors and results.")

    def encoder_args(p):
        p.add_argument("--model", default="artifacts/dinov3/model-sat",
                       help="Local dir or HF id, e.g. facebook/dinov3-vitl16-pretrain-sat493m")
        p.add_argument("--local-files-only", action="store_true")
        p.add_argument("--device", default="cuda")
        p.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
        p.add_argument("--percentiles", type=float, nargs=2, default=[2, 98])

    p = sub.add_parser("levels", help="Per-frame needed GSD and the level ladder.")
    common(p)
    p.add_argument("--metadata", type=Path, default=Path("data-reference/d1/images/metadata.csv"))
    p.add_argument("--size", type=int, default=256, help="Tile and maximum query size in pixels.")
    p.add_argument("--step", type=float, default=2 ** 0.5, help="Ratio between neighbouring level GSDs.")
    p.add_argument("--gsd", type=float, nargs="+", help="Explicit level GSDs (m/px) instead of the ladder.")
    p.add_argument("--frame-size", type=int, nargs=2, default=[320, 256], metavar=("W", "H"))
    p.add_argument("--margin-px", type=float, default=2, help="Frame border pixels treated as invalid.")
    p.add_argument("--square-res-px", type=float, default=2,
                   help="Grid cell for the inscribed-square search, in frame pixels at the image centre.")
    p.set_defaults(func=cmd_levels)

    p = sub.add_parser("build", help="Encode satellite tiles at every level.")
    common(p)
    encoder_args(p)
    p.add_argument("--tif", type=Path,
                   default=Path("data-reference/small_sat_area/PNEO3_acq20260114_dela3b31007.tif"))
    p.add_argument("--rgb-bands", type=int, nargs=3, metavar=("R", "G", "B"))
    p.add_argument("--overlap", type=float, default=0.5)
    p.add_argument("--min-valid", type=float, default=0.5, help="Skip tiles with less valid map data.")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--qdrant-url", help="Also write tiles to this Qdrant server (API key: $QDRANT_API_KEY)")
    p.add_argument("--qdrant-path", type=Path, help="Also write tiles to an embedded Qdrant folder")
    p.add_argument("--collection", default="sat_tiles")
    p.add_argument("--map-id", help="Map name stored with every tile (default: GeoTIFF file stem)")
    p.add_argument("--recreate", action="store_true", help="Delete the Qdrant collection first")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("query", help="Localise thermal frames against the stored tiles.")
    common(p)
    encoder_args(p)
    p.add_argument("--images", type=Path, default=Path("data-reference/d1/images"))
    p.add_argument("--metadata", type=Path, help="Default: <images>/metadata.csv")
    p.add_argument("--frames", nargs="+", help="Only these filenames.")
    p.add_argument("--limit", type=int)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--radius-m", type=float, help="Only tiles within this distance of (lat_sc, lon_sc).")
    p.add_argument("--tolerances", type=float, nargs="+", default=[25, 50, 100])
    p.set_defaults(func=cmd_query)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
