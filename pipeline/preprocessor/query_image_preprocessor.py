"""Preprocess one 16-bit LWIR query frame (logic of preprocessing-2.ipynb).

Steps, per frame:
  1. read the 16-bit PNG (first channel if 3-channel; uint8 is scaled by 257 and flagged);
  2. undistort with the supplied K and distortion (same K and size as the input), validity from coverage;
  3. percentile-normalise the valid pixels to 0..1 (default 2-98 %);
  4. per-pixel viewing rays in local NED from the undistorted pinhole camera, R = Rz(yaw) Ry(pitch) Rx(roll)
     with the nominal mount (image right = UAV left, image down = UAV front);
  5. one height above ground (AGL): height above sea level H = alt + alt_takeoff_pt_dem minus the mean DEM terrain
     under the footprint (fixed-point ray/terrain iteration around the approximate position lat_sc, lon_sc);
     falls back to alt (flat ground at take-off height) without a DEM;
  6. warp to a north-up image at a fixed m/px (default AGL / fx), flat ground at that AGL; row 0 = north edge,
     column 0 = west edge; the UAV nadir pixel is recorded.

Ground truth (lat_gtruth, lon_gtruth) is never read here.
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# camera x = image right, y = image down, z = optical axis  ->  body FRD (nominal nadir mount)
R_BODY_FROM_CAM = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
M_PER_DEG_LAT = 111320.0
MODEL_PX = 256  # north_up_preview.png is stretched to the encoder input size.


def body_to_ned(yaw_deg, pitch_deg, roll_deg):
    y, p, r = np.deg2rad([yaw_deg, pitch_deg, roll_deg])
    cy, sy, cp, sp, cr, sr = np.cos(y), np.sin(y), np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def camera_from_row(row):
    K = np.array([[row.cam_fx, 0, row.cam_cx], [0, row.cam_fy, row.cam_cy], [0, 0, 1]], dtype=np.float64)
    dist = np.array([row.cam_k1, row.cam_k2, row.cam_p1, row.cam_p2, row.cam_k3], dtype=np.float64)
    return K, dist


def read_frame(path):
    """16-bit frame as float32 (H, W) and a note on its original dtype."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Cannot read image {path}")
    if raw.ndim == 3:  # keep one channel if saved as RGB
        raw = raw[..., 0]
    if raw.dtype == np.uint8:
        return raw.astype(np.float32) * 257, "uint8 scaled by 257 (display-scaled, not raw counts)"
    if raw.dtype != np.uint16:
        raise ValueError(f"Unsupported dtype {raw.dtype}")
    return raw.astype(np.float32), "native uint16"


def undistort(raw, K, dist):
    """Undistorted image (NaN outside), validity mask and the remap tables (source pixel per output pixel)."""
    h, w = raw.shape
    map_x, map_y = cv2.initUndistortRectifyMap(K, dist, np.eye(3), K, (w, h), cv2.CV_32FC1)
    image = cv2.remap(raw, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    coverage = cv2.remap(np.ones_like(raw), map_x, map_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = coverage >= 1 - 1e-6  # pixels fully inside the original image
    image[~valid] = np.nan
    return image, valid, map_x, map_y


def normalise(image, valid, percentiles=(2., 98.)):
    lo, hi = np.percentile(image[valid], percentiles)
    norm = np.zeros(image.shape, np.float32)
    if hi > lo:
        norm[valid] = np.clip((image[valid] - lo) / (hi - lo), 0, 1)
    return norm, float(lo), float(hi)


def viewing_rays(K, valid, R_ned_from_cam):
    """Unit viewing direction of every undistorted pixel in local NED, (H, W, 3); NaN where invalid."""
    h, w = valid.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    pix = np.stack((u, v, np.ones_like(u)), axis=-1).astype(np.float64)
    rays = pix @ np.linalg.inv(K).T
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    rays_ned = (rays @ R_ned_from_cam.T).astype(np.float32)
    rays_ned[~valid] = np.nan
    return rays_ned


def estimate_agl(row, rays_ned, valid, dem_path=None, iterations=8, step=4):
    """Single height above ground for the frame.

    With a DEM: H = alt + alt_takeoff_pt_dem (above sea level); for every `step`-th valid pixel, intersect its ray
    with the terrain by fixed-point iteration starting at the approximate position (lat_sc, lon_sc); AGL = H minus
    the mean terrain under those pixels. Without a DEM: AGL = alt (flat ground at take-off height).
    Returns (agl_m, info dict).
    """
    if dem_path is None:
        return float(row.alt), {"agl_source": "alt (flat ground at take-off height)"}
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import Window, from_bounds

    H = float(row.alt) + float(row.alt_takeoff_pt_dem)
    lat0, lon0 = float(row.lat_sc), float(row.lon_sc)
    m_lon = M_PER_DEG_LAT * np.cos(np.deg2rad(lat0))
    radius = 2 * float(row.alt) + 500  # covers the footprint
    with rasterio.open(dem_path) as ds:
        to_dem = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
        corners = to_dem.transform([lon0 - radius / m_lon, lon0 + radius / m_lon],
                                   [lat0 - radius / M_PER_DEG_LAT, lat0 + radius / M_PER_DEG_LAT])
        win = from_bounds(min(corners[0]), min(corners[1]), max(corners[0]), max(corners[1]), ds.transform)
        win = Window(math.floor(win.col_off), math.floor(win.row_off), math.ceil(win.width) + 2,
                     math.ceil(win.height) + 2)
        dem = ds.read(1, window=win, boundless=True, fill_value=np.nan).astype(np.float32)
        wt = ds.window_transform(win)
        nodata = ds.nodata
    if nodata is not None:
        dem[dem == nodata] = np.nan
    inv = ~wt

    def sample(lat, lon):
        x, y = to_dem.transform(lon, lat)
        col, row_ = inv * (np.asarray(x), np.asarray(y))
        return cv2.remap(dem, (col - 0.5).astype(np.float32).reshape(-1, 1),
                         (row_ - 0.5).astype(np.float32).reshape(-1, 1),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()

    sub = np.zeros_like(valid)
    sub[::step, ::step] = True
    rn, re, rd = (rays_ned[..., i][valid & sub] for i in range(3))
    ok = np.isfinite(rd) & (rd > 1e-3)
    rn, re, rd = rn[ok], re[ok], rd[ok]
    terr = np.full(rd.shape, float(sample(np.array([lat0]), np.array([lon0]))[0]))
    for _ in range(iterations):
        t = (H - terr) / rd  # distance along each ray to the current terrain guess
        terr = sample(lat0 + t * rn / M_PER_DEG_LAT, lon0 + t * re / m_lon)
    if not np.isfinite(terr).any():
        return float(row.alt), {"agl_source": "alt (DEM has no data under the footprint)"}
    agl = float(H - np.nanmean(terr))
    info = {"agl_source": "DEM mean terrain under footprint", "height_asl_m": H,
            "terrain_mean_m": float(np.nanmean(terr)), "terrain_min_m": float(np.nanmin(terr)),
            "terrain_max_m": float(np.nanmax(terr)), "dem": str(dem_path)}
    if agl <= 0:
        return float(row.alt), {**info, "agl_source": "alt (DEM terrain above the UAV; prior or altitude off)"}
    return agl, info


def north_up(norm, valid, rays_ned, K, R_ned_from_cam, agl_m, gsd=None, max_px=1500):
    """North-up image of the frame on flat ground agl_m below the camera.

    Returns (image 0..1 float32, validity mask, info) where info has gsd_m_per_px, the extent in metres
    relative to the UAV nadir (north_max, north_min, east_min, east_max) and uav_pixel_xy.
    """
    down = rays_ned[..., 2]
    g = valid & np.isfinite(down) & (down > 1e-3)
    n_off = rays_ned[..., 0][g] * agl_m / down[g]
    e_off = rays_ned[..., 1][g] * agl_m / down[g]
    n_min, n_max, e_min, e_max = n_off.min(), n_off.max(), e_off.min(), e_off.max()

    gsd = gsd or agl_m / K[0, 0]  # nadir GSD of the camera
    wo, ho = math.ceil((e_max - e_min) / gsd), math.ceil((n_max - n_min) / gsd)
    if max(wo, ho) > max_px:  # cap size for very tilted or high frames
        gsd *= max(wo, ho) / max_px
        wo, ho = math.ceil((e_max - e_min) / gsd), math.ceil((n_max - n_min) / gsd)

    E, N = np.meshgrid(e_min + (np.arange(wo) + 0.5) * gsd,  # east increases to the right
                       n_max - (np.arange(ho) + 0.5) * gsd)  # north increases upward
    d_cam = np.stack((N, E, np.full_like(N, agl_m)), axis=-1) @ R_ned_from_cam  # = R^T d (NED -> camera)
    x, y, z = d_cam[..., 0], d_cam[..., 1], d_cam[..., 2]
    front = z > 1e-6
    zs = np.where(front, z, 1.0)
    map_u = (K[0, 0] * x / zs + K[0, 2]).astype(np.float32)
    map_v = (K[1, 1] * y / zs + K[1, 2]).astype(np.float32)

    image = cv2.remap(norm.astype(np.float32), map_u, map_v, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    cover = cv2.remap(valid.astype(np.float32), map_u, map_v, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = (cover >= 1 - 1e-6) & front
    image[~mask] = 0
    info = {"gsd_m_per_px": float(gsd), "shape": [ho, wo],
            "extent_m": {"north_max": float(n_max), "north_min": float(n_min),
                         "east_min": float(e_min), "east_max": float(e_max)},
            "uav_pixel_xy": [float(-e_min / gsd - 0.5), float(n_max / gsd - 0.5)],
            "grid": "row 0 = north edge, column 0 = west edge; offsets in metres from the UAV nadir"}
    return image, mask, info


def preprocess(row, image_path, dem_path=None, agl_m=None, percentiles=(2., 98.), gsd=None, max_px=1500):
    """Run the whole notebook pipeline for one metadata row. Returns a dict of arrays and metadata."""
    raw, dtype_note = read_frame(image_path)
    K, dist = camera_from_row(row)
    undist, valid, map_x, map_y = undistort(raw, K, dist)
    norm, lo, hi = normalise(undist, valid, percentiles)
    R = body_to_ned(row.yaw, row.pitch, row.roll) @ R_BODY_FROM_CAM
    rays = viewing_rays(K, valid, R)
    if agl_m is None:
        agl_m, agl_info = estimate_agl(row, rays, valid, dem_path)
    else:
        agl_info = {"agl_source": "given explicitly"}
    nu, nu_mask, nu_info = north_up(norm, valid, rays, K, R, agl_m, gsd, max_px)
    meta = {"image": str(image_path), "input_dtype": dtype_note, "shape": list(raw.shape),
            "valid_fraction": float(valid.mean()), "yaw_deg": float(row.yaw), "pitch_deg": float(row.pitch),
            "roll_deg": float(row.roll), "altitude_above_takeoff_m": float(row.alt),
            "approx_location_wgs84": {"lat": float(row.lat_sc), "lon": float(row.lon_sc)},
            "K": K.tolist(), "distortion": dist.tolist(),
            "normalization": {"method": "percentile", "percentiles": list(percentiles), "low": lo, "high": hi},
            "R_ned_from_camera": R.tolist(), "agl_m": float(agl_m), **agl_info, "north_up": nu_info,
            "notes": "Ground truth excluded. Lens undistortion keeps the input K and size, so the outer field of "
                     "view of the barrel-distorted lens is cropped. North-up warp assumes flat ground at agl_m."}
    return {"raw": raw, "undistorted": undist, "valid": valid, "normalised": norm, "rays_ned": rays,
            "source_pixel_map": np.stack((map_x, map_y), -1), "north_up": nu, "north_up_valid": nu_mask,
            "meta": meta}


def model_preview(result, size=MODEL_PX):
    """Return the encoder preview, its aligned validity mask, and its ground scale."""
    preview = np.rint(result["north_up"] * 255).astype(np.uint8)
    ho, wo = preview.shape
    interp = cv2.INTER_AREA if min(ho, wo) >= size else cv2.INTER_LINEAR
    preview = cv2.resize(preview, (size, size), interpolation=interp)
    valid = cv2.resize(result["north_up_valid"].astype(np.uint8), (size, size),
                       interpolation=cv2.INTER_NEAREST).astype(bool)
    gsd = result["meta"]["north_up"]["gsd_m_per_px"]
    gx, gy = wo * gsd / size, ho * gsd / size
    meta = {
        "file": "north_up_preview.png", "mask_file": "north_up_preview_valid.png", "size_px": [size, size],
        "ground_extent_m": [wo * gsd, ho * gsd],  # [width (east-west), height (north-south)]
        "gsd_m_per_px_x": gx, "gsd_m_per_px_y": gy, "gsd_m_per_px": math.sqrt(gx * gy),
        "note": "north_up_preview.png is the whole north-up image stretched to a square, so one pixel here is "
                "larger than north_up.gsd_m_per_px; gsd_m_per_px is the geometric mean of the x and y values."}
    return preview, valid, meta


def save(result, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "undistorted.npy", result["undistorted"])
    np.save(out / "model_input.npy", result["normalised"][None])
    np.save(out / "rays_ned.npy", result["rays_ned"])
    np.save(out / "source_pixel_map.npy", result["source_pixel_map"])
    np.save(out / "north_up.npy", result["north_up"][None])
    cv2.imwrite(str(out / "valid_mask.png"), result["valid"].astype(np.uint8) * 255)
    cv2.imwrite(str(out / "preview.png"), np.rint(result["normalised"] * 255).astype(np.uint8))
    cv2.imwrite(str(out / "north_up_valid.png"), result["north_up_valid"].astype(np.uint8) * 255)
    preview, valid, result["meta"]["north_up_preview"] = model_preview(result)
    cv2.imwrite(str(out / "north_up_preview.png"), preview)
    cv2.imwrite(str(out / "north_up_preview_valid.png"), valid.astype(np.uint8) * 255)
    (out / "metadata.json").write_text(json.dumps(result["meta"], indent=2), encoding="utf-8")


def metadata_row(metadata_csv, filename):
    meta = pd.read_csv(metadata_csv)
    rows = meta[meta.filename == filename]
    if rows.empty:
        raise ValueError(f"{filename} not found in {metadata_csv}")
    return next(rows.itertuples(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path, help="Path to one LWIR query image (16-bit PNG).")
    parser.add_argument("--metadata", type=Path,
                        help="Metadata CSV containing this image's row. Default: metadata.csv in the image's folder.")
    parser.add_argument("--dem", type=Path, default=None,
                        help="Optional DEM GeoTIFF for the AGL estimate. Default: none (alt is used as AGL).")
    parser.add_argument("--agl-m", type=float, help="Use this AGL instead of estimating it.")
    parser.add_argument("--gsd", type=float, help="North-up m/px (default: AGL / fx).")
    parser.add_argument("--percentiles", type=float, nargs=2, default=[2., 98.])
    parser.add_argument("--out", type=Path, default=Path("/home/box/dataset/post_processed_query"))
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image file not found: {args.image}")
    metadata_csv = args.metadata or args.image.parent / "metadata.csv"
    if not metadata_csv.is_file():
        parser.error(f"Metadata CSV not found: {metadata_csv} (pass --metadata)")
    row = metadata_row(metadata_csv, args.image.name)

    dem = None if args.dem is None or str(args.dem).lower() == "none" else args.dem
    if dem is not None and not dem.exists():
        parser.error(f"DEM file not found: {dem}")
    if dem is None:
        print("No DEM: using alt (height above take-off) as AGL.")

    res = preprocess(row, args.image, dem, args.agl_m, tuple(args.percentiles), args.gsd)
    save(res, args.out)
    m = res["meta"]
    print(f"{args.image.name}: AGL {m['agl_m']:.1f} m ({m['agl_source']}), north-up {m['north_up']['shape']} "
          f"at {m['north_up']['gsd_m_per_px']:.2f} m/px; preview {MODEL_PX}x{MODEL_PX} "
          f"at {m['north_up_preview']['gsd_m_per_px']:.2f} m/px", flush=True)
    print(f"Wrote outputs to {args.out}")


if __name__ == "__main__":
    main()
