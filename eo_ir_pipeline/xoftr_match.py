#!/usr/bin/env python3
"""Fine matching with XoFTR: thermal north-up query vs satellite patch -> UAV position.

Ported from the XoFTR cells of the preprocessing + XoFTR notebook. For one stage-1 frame folder (--frame) or
every frame under a stage-1 output root (--stage1):
  1. Query = north_up.npy + north_up_valid.png. Satellite patch on the same north-up grid: sat_crop_gray.npy
     (--sat-source rgb) or stage 2's sat_ir_gray.npy (--sat-source ir).
  2. Invalid pixels filled with the valid mean, long side resized to --long-side (multiple of 8), XoFTR.
  3. Matches mapped back to original pixels, dropped within --margin px of invalid pixels, MAGSAC homography
     thermal -> satellite (--ransac-px in original satellite pixels).
  4. UAV query pixel (north_up_info.json) through the homography -> satellite pixel -> raster easting/northing
     from the crop bounds in metadata.json -> WGS84 latitude/longitude.

The satellite crop is centred on the position from stage 1's --position-columns. With stage 1's default
(lat_gtruth lon_gtruth) the crop is cut around the true position, so the result tests fine registration only,
not localisation. Status 'ok' is an inlier-count rule (--min-inliers), not a calibrated accept/reject.

Run setup_xoftr.py once first. Example:
    python xoftr_match.py --frame lwir_sat_out/2029f1fd97eb4cf491ea016599c62834 --plot
    python xoftr_match.py --stage1 lwir_sat_out --sat-source ir --gt-csv /path/to/metadata.csv

Outputs, in <frame>/xoftr_<sat-source>/:
    result.json    status, match counts, homography, UAV pixel in both images, E/N, latitude/longitude
    matches.npz    filtered matches (original pixels), confidences, inlier mask, homography
    matches.png, overlay.png   with --plot
With --stage1, also <root>/xoftr_<sat-source>_results.csv.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from rasterio.warp import transform as warp_transform

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "xoftr_assets" / "xoftr_config.json"


def lower_config(c):
    """yacs CfgNode -> nested dict with lower-case keys (XoFTR's src.utils.misc.lower_config, which would
    pull in training-only Lightning imports)."""
    from yacs.config import CfgNode

    return {k.lower(): lower_config(v) for k, v in c.items()} if isinstance(c, CfgNode) else c


class XoFTRMatcher:
    """Pretrained XoFTR in inference mode. Images are (H, W) float32 in [0, 1] with a validity mask."""

    def __init__(self, repo_dir, checkpoint, device, long_side=640, coarse_thr=0.3, fine_thr=0.1):
        repo_dir = Path(repo_dir).resolve()
        loaded = sys.modules.get("src")
        if loaded is not None and not str(Path(getattr(loaded, "__file__", "") or "").resolve()).startswith(
                str(repo_dir)):
            raise RuntimeError("Another package named 'src' is already imported; XoFTR needs its own src.")
        sys.path.insert(0, str(repo_dir))
        from src.config.default import get_cfg_defaults
        from src.xoftr import XoFTR

        cfg = lower_config(get_cfg_defaults(inference=True))["xoftr"]
        cfg["match_coarse"]["thr"] = coarse_thr
        cfg["fine"]["thr"] = fine_thr
        cfg["fine"]["denser"] = False
        model = XoFTR(config=cfg)
        # Official checkpoint only (trusted file), hence weights_only=False for its Lightning extras.
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict(state, strict=True)
        self.model = model.eval().to(device)
        self.device = device
        self.long_side = long_side

    def prepare(self, image, mask):
        """Fill invalid pixels with the valid mean and resize the long side to long_side (multiple of 8).

        Returns (filled (H, W), mask, tensor (1, 1, h, w), scale [sx, sy] network / original)."""
        if image.ndim != 2 or image.shape != mask.shape:
            raise ValueError("Image and mask must be matching 2D arrays")
        mask = mask & np.isfinite(image)
        if not mask.any():
            raise ValueError("No valid image content")
        if image[mask].min() < -1e-6 or image[mask].max() > 1 + 1e-6:
            raise ValueError("Expected a normalized [0, 1] image")
        if np.ptp(image[mask]) < 1e-6:
            raise ValueError("Valid image is constant; inspect the satellite crop bounds")
        filled = np.array(image, dtype=np.float32, copy=True)
        filled[~mask] = float(filled[mask].mean())
        h, w = filled.shape
        scale = self.long_side / max(h, w)
        rw, rh = max(8, round(w * scale / 8) * 8), max(8, round(h * scale / 8) * 8)
        resized = cv2.resize(filled, (rw, rh), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(resized)[None, None].to(self.device)
        return filled, mask, tensor, np.array([rw / w, rh / h])

    @torch.inference_mode()
    def __call__(self, query, query_valid, satellite, sat_valid):
        """Raw XoFTR matches in ORIGINAL pixel coordinates (x, y), pixel centres.

        Returns dict(pts_query (N, 2), pts_sat (N, 2), conf (N,), seconds, filled_query)."""
        q_filled, _, q_tensor, q_scale = self.prepare(query, query_valid)
        _, _, s_tensor, s_scale = self.prepare(satellite, sat_valid)
        batch = {"image0": q_tensor, "image1": s_tensor}
        if self.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        self.model(batch)
        if self.device == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        # Pixel centres: x_orig = (x_net + 0.5) / scale - 0.5.
        pts_q = (batch["mkpts0_f"].cpu().numpy().astype(np.float64) + 0.5) / q_scale - 0.5
        pts_s = (batch["mkpts1_f"].cpu().numpy().astype(np.float64) + 0.5) / s_scale - 0.5
        conf = batch["mconf_f"].cpu().numpy().reshape(-1).astype(np.float64)
        return dict(pts_query=pts_q, pts_sat=pts_s, conf=conf, seconds=seconds, filled_query=q_filled)


def valid_matches(points, valid_mask, margin):
    """True for points inside the image and at least `margin` px from invalid pixels and the border."""
    mask = cv2.erode(valid_mask.astype(np.uint8), np.ones((2 * margin + 1, 2 * margin + 1), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    h, w = mask.shape
    inside = np.isfinite(points).all(1) & (points[:, 0] >= 0) & (points[:, 0] <= w - 1)
    inside &= (points[:, 1] >= 0) & (points[:, 1] <= h - 1)
    keep = np.zeros(len(points), dtype=bool)
    xy = np.rint(points[inside]).astype(int)
    keep[inside] = mask[xy[:, 1], xy[:, 0]] > 0
    return keep


def estimate_homography(pts_query, pts_sat, ransac_px):
    """MAGSAC (RANSAC if unavailable) homography query -> satellite. Returns (H or None, inlier mask)."""
    inliers = np.zeros(len(pts_query), dtype=bool)
    if len(pts_query) < 4:
        return None, inliers
    cv2.setRNGSeed(0)
    try:
        H, mask = cv2.findHomography(pts_query, pts_sat, getattr(cv2, "USAC_MAGSAC", cv2.RANSAC), ransac_px,
                                     maxIters=10000, confidence=0.9999)
    except cv2.error:
        return None, inliers
    if H is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H) != 3:
        return None, inliers
    return H, mask.ravel().astype(bool)


def crop_pixel_to_world(xy, crop_bounds, shape, crs):
    """Satellite-crop pixel (x, y), pixel centres -> (easting, northing) in the raster CRS and (lat, lon).

    crop_bounds = [left, bottom, right, top] that stage 1 read onto `shape` = (Ho, Wo) pixels."""
    left, bottom, right, top = crop_bounds
    h, w = shape
    easting = left + (xy[0] + 0.5) * (right - left) / w
    northing = top - (xy[1] + 0.5) * (top - bottom) / h
    lons, lats = warp_transform(crs, "EPSG:4326", [easting], [northing])
    return easting, northing, lats[0], lons[0]


def load_frame(frame_dir, sat_source, ir_sample):
    """Query, satellite patch, masks and georeferencing from one stage-1 (and stage-2) frame folder."""
    meta = json.loads((frame_dir / "metadata.json").read_text())
    info = json.loads((frame_dir / "north_up_info.json").read_text())
    query = np.load(frame_dir / "north_up.npy")[0].astype(np.float32)
    query_valid = cv2.imread(str(frame_dir / "north_up_valid.png"), cv2.IMREAD_GRAYSCALE)
    if query_valid is None:
        raise ValueError(f"Cannot read {frame_dir / 'north_up_valid.png'}")
    query_valid = query_valid > 0

    sat_gray = np.load(frame_dir / "sat_crop_gray.npy")[0].astype(np.float32)
    # Stage 1 fills outside the raster with 0. With no empty pixels everything is valid; otherwise use the
    # notebook's rule (gray > 0), which also drops the darkest pixels clipped to 0 by the 2-98 % stretch.
    sat_valid = (np.ones(sat_gray.shape, dtype=bool) if meta["satellite"]["empty_fraction"] == 0
                 else np.isfinite(sat_gray) & (sat_gray > 0))
    if sat_source == "rgb":
        satellite = sat_gray
    else:
        path = frame_dir / "sat_ir_gray.npy"
        if not path.is_file():
            raise ValueError(f"{path} not found; run stage2_style_transfer.py or use --sat-source rgb")
        ir = np.load(path)
        if not 0 <= ir_sample < ir.shape[0]:
            raise ValueError(f"--ir-sample {ir_sample} out of range; {path} has {ir.shape[0]} sample(s)")
        satellite = ir[ir_sample].astype(np.float32)

    shape = tuple(info["shape"])
    for name, a in (("north_up", query), ("north_up_valid", query_valid), ("satellite", satellite)):
        if a.shape != shape:
            raise ValueError(f"{name} shape {a.shape} differs from north_up_info.json shape {shape}")
    uav_query = np.asarray(info["uav_pixel_xy"], dtype=np.float64)
    if uav_query.shape != (2,) or not np.isfinite(uav_query).all():
        raise ValueError("Invalid uav_pixel_xy in north_up_info.json")
    return dict(meta=meta, info=info, query=query, query_valid=query_valid, satellite=satellite,
                sat_valid=sat_valid, uav_query=uav_query)


def ground_truth(meta, gt_rows):
    """(lat, lon, source) for evaluation only, or None. Never used to produce the prediction."""
    position = meta["position"]
    if list(position["columns"]) == ["lat_gtruth", "lon_gtruth"]:
        return position["latitude"], position["longitude"], "stage-1 position columns (lat_gtruth, lon_gtruth)"
    if gt_rows is not None:
        row = gt_rows.get(Path(meta["source_image"]).name)
        if row and row.get("lat_gtruth") not in (None, "") and row.get("lon_gtruth") not in (None, ""):
            return float(row["lat_gtruth"]), float(row["lon_gtruth"]), "--gt-csv lat_gtruth, lon_gtruth"
    return None


def localise_frame(frame_dir, matcher, args, gt_rows=None):
    data = load_frame(frame_dir, args.sat_source, args.ir_sample)
    meta, sat_meta = data["meta"], data["meta"]["satellite"]
    out = frame_dir / f"xoftr_{args.sat_source}"
    out.mkdir(exist_ok=True)

    raw = matcher(data["query"], data["query_valid"], data["satellite"], data["sat_valid"])
    keep = (valid_matches(raw["pts_query"], data["query_valid"], args.margin)
            & valid_matches(raw["pts_sat"], data["sat_valid"], args.margin) & np.isfinite(raw["conf"]))
    pts_q, pts_s, conf = raw["pts_query"][keep], raw["pts_sat"][keep], raw["conf"][keep]
    H, inliers = estimate_homography(pts_q, pts_s, args.ransac_px)

    status = "ok" if H is not None and inliers.sum() >= args.min_inliers else "no_match"
    uav_sat = None
    if status == "ok":
        projected = H @ np.r_[data["uav_query"], 1.0]
        if not np.isfinite(projected).all() or abs(projected[2]) < 1e-8:
            status = "no_match"
        else:
            uav_sat = projected[:2] / projected[2]

    result = dict(
        status=status, frame=frame_dir.name, sat_source=args.sat_source,
        ir_sample=args.ir_sample if args.sat_source == "ir" else None,
        checkpoint=str(args.checkpoint), checkpoint_sha256=args.checkpoint_sha256,
        long_side=args.long_side, coarse_thr=args.coarse_thr, fine_thr=args.fine_thr,
        ransac_px=args.ransac_px, min_inliers=args.min_inliers, margin_px=args.margin,
        raw_matches=len(raw["conf"]), mask_filtered_matches=len(conf), inliers=int(inliers.sum()),
        inlier_ratio=float(inliers.mean()) if len(inliers) else 0.0, inference_seconds=raw["seconds"],
        homography_thermal_to_satellite=H.tolist() if H is not None else None,
        uav_query_pixel_xy=data["uav_query"].tolist(),
        uav_satellite_pixel_xy=uav_sat.tolist() if uav_sat is not None else None,
        coordinate_system="original north-up pixels (x, y), pixel centres",
        crop_centre=dict(columns=meta["position"]["columns"], latitude=meta["position"]["latitude"],
                         longitude=meta["position"]["longitude"]),
        note="Status is an inlier-count rule, not a calibrated correctness guarantee.")
    if list(meta["position"]["columns"]) == ["lat_gtruth", "lon_gtruth"]:
        result["warning"] = ("satellite crop is centred on the ground-truth position: this measures fine "
                             "registration, not localisation")
    if H is not None and inliers.any():
        proj = cv2.perspectiveTransform(pts_q[inliers][None], H)[0]
        result["median_inlier_error_px"] = float(np.median(np.linalg.norm(proj - pts_s[inliers], axis=1)))
    if uav_sat is not None:
        h, w = data["satellite"].shape
        inside = bool(0 <= uav_sat[0] <= w - 1 and 0 <= uav_sat[1] <= h - 1)
        result["uav_inside_satellite_patch"] = inside
        if not inside:
            result["status"] = "outside_patch"  # extrapolated beyond the matched patch
        e, n, lat, lon = crop_pixel_to_world(uav_sat, sat_meta["crop_bounds"], (h, w), sat_meta["crs"])
        result.update(crs=sat_meta["crs"], easting=e, northing=n, latitude=lat, longitude=lon)
        gt = ground_truth(meta, gt_rows)
        if gt is not None:
            # Grid distance in the projected raster CRS (UTM scale error <= ~0.1 %); evaluation only.
            xs, ys = warp_transform("EPSG:4326", sat_meta["crs"], [gt[1]], [gt[0]])
            result["evaluation"] = dict(gt_latitude=gt[0], gt_longitude=gt[1], gt_source=gt[2],
                                        error_m=float(np.hypot(e - xs[0], n - ys[0])))

    arrays = dict(mkpts_thermal=pts_q, mkpts_satellite=pts_s, confidence=conf, inliers=inliers)
    if H is not None:
        arrays["homography_thermal_to_satellite"] = H
    np.savez_compressed(out / "matches.npz", **arrays)
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    if args.plot:
        plot(out, data, raw["filled_query"], pts_q, pts_s, conf, inliers, H, uav_sat, result["status"],
             args.max_lines)
    return result


def plot(out, data, query_filled, pts_q, pts_s, conf, inliers, H, uav_sat, status, max_lines):
    """Inlier matches side by side, and the warped thermal over the satellite patch (notebook cell 6)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import ConnectionPatch

    query, satellite, query_valid = data["query"], data["satellite"], data["query_valid"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    axes[0].imshow(np.where(query_valid, query, np.nan), cmap="gray", vmin=0, vmax=1)
    axes[1].imshow(satellite, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Thermal north-up")
    axes[1].set_title("Satellite patch: green = inlier matches, red + = estimated UAV")
    axes[0].plot(*data["uav_query"], "r+", markersize=16, markeredgewidth=2)
    ids = np.flatnonzero(inliers)
    for i in ids[np.argsort(-conf[ids])[:max_lines]]:
        a, b = pts_q[i], pts_s[i]
        axes[0].plot(*a, ".", color="lime", markersize=3)
        axes[1].plot(*b, ".", color="lime", markersize=3)
        fig.add_artist(ConnectionPatch(xyA=a, xyB=b, coordsA="data", coordsB="data", axesA=axes[0],
                                       axesB=axes[1], color="lime", alpha=0.35, linewidth=0.5))
    if uav_sat is not None:
        axes[1].plot(*uav_sat, "r+", markersize=16, markeredgewidth=2)
    fig.suptitle(f"XoFTR: {status} | {int(inliers.sum())}/{len(conf)} inliers")
    plt.tight_layout()
    plt.savefig(out / "matches.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    if H is None:
        return
    sh, sw = satellite.shape
    warped = cv2.warpPerspective(query_filled, H, (sw, sh))
    warp_mask = cv2.warpPerspective(query_valid.astype(np.float32), H, (sw, sh)) >= 0.999
    overlay = np.repeat(satellite[..., None], 3, axis=2)
    overlay[warp_mask, 0] = warped[warp_mask]  # red = thermal, cyan = satellite
    fig = plt.figure(figsize=(8, 7))
    plt.imshow(np.clip(overlay, 0, 1))
    if uav_sat is not None:
        plt.plot(*uav_sat, "r+", markersize=16, markeredgewidth=2)
    plt.title("Estimated alignment: red = thermal, cyan = satellite")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out / "overlay.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--frame", type=Path, help="One stage-1 frame folder")
    src.add_argument("--stage1", type=Path, help="Stage-1 output root: match every finished frame")
    p.add_argument("--sat-source", choices=["rgb", "ir"], default="rgb",
                   help="rgb: sat_crop_gray.npy (default); ir: stage 2's synthetic IR sat_ir_gray.npy")
    p.add_argument("--ir-sample", type=int, default=0, help="Which stage-2 sample to use with --sat-source ir")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="xoftr_config.json from setup_xoftr.py")
    p.add_argument("--long-side", type=int, default=640, help="Network input long side (checkpoint: 640)")
    p.add_argument("--coarse-thr", type=float, default=0.3, help="XoFTR coarse match threshold")
    p.add_argument("--fine-thr", type=float, default=0.1, help="XoFTR fine match threshold")
    p.add_argument("--ransac-px", type=float, default=3.0, help="Homography reprojection threshold (original px)")
    p.add_argument("--min-inliers", type=int, default=8, help="Inliers for status 'ok' (diagnostic, uncalibrated)")
    p.add_argument("--margin", type=int, default=3, help="Drop matches within this many px of invalid pixels")
    p.add_argument("--gt-csv", type=Path, help="metadata.csv with lat_gtruth/lon_gtruth, for error_m only")
    p.add_argument("--plot", action="store_true", help="Also write matches.png and overlay.png")
    p.add_argument("--max-lines", type=int, default=80, help="Match lines drawn in matches.png")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.config.is_file():
        sys.exit(f"{args.config} not found; run setup_xoftr.py first")
    config = json.loads(args.config.read_text())
    args.checkpoint, args.checkpoint_sha256 = config["checkpoint"], config.get("checkpoint_sha256")

    if args.frame is not None:
        frames = [args.frame.resolve()]
    else:
        root = args.stage1.resolve()
        frames = sorted(d for d in root.iterdir() if (d / "metadata.json").is_file())
        if not frames:
            sys.exit(f"No finished stage-1 frames (metadata.json) under {root}")
    gt_rows = None
    if args.gt_csv is not None:
        with open(args.gt_csv, newline="") as f:
            gt_rows = {Path(r["filename"]).name: r for r in csv.DictReader(f)}

    matcher = XoFTRMatcher(config["repo_dir"], config["checkpoint"], args.device, args.long_side,
                           args.coarse_thr, args.fine_thr)
    print(f"XoFTR ready on {args.device}; {len(frames)} frame(s), satellite source: {args.sat_source}")

    rows, failures = [], []
    for frame_dir in frames:
        try:
            r = localise_frame(frame_dir, matcher, args, gt_rows)
        except Exception as e:  # keep going on one bad frame
            failures.append((frame_dir, e))
            print(f"[failed] {frame_dir.name}: {e}")
            continue
        err = r.get("evaluation", {}).get("error_m")
        print(f"{frame_dir.name}: {r['status']} | {r['inliers']}/{r['mask_filtered_matches']} inliers | "
              + (f"lat {r['latitude']:.7f} lon {r['longitude']:.7f}" if "latitude" in r else "no position")
              + (f" | error {err:.2f} m" if err is not None else ""))
        rows.append(dict(frame=r["frame"], status=r["status"], latitude=r.get("latitude"),
                         longitude=r.get("longitude"), easting=r.get("easting"), northing=r.get("northing"),
                         inliers=r["inliers"], matches=r["mask_filtered_matches"],
                         median_inlier_error_px=r.get("median_inlier_error_px"),
                         inference_seconds=r["inference_seconds"], error_m=err))

    if args.stage1 is not None and rows:
        summary = args.stage1.resolve() / f"xoftr_{args.sat_source}_results.csv"
        with open(summary, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {summary}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
