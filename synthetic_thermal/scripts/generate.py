"""Generate paired (synthetic UAV LWIR frame, Cartosat-3 PAN EO crop) samples with exact correspondence.

Output layout (--out):
  thermal/<id>.png      16-bit 1-band 320x256 raw-style frame (distorted, same intrinsics as the real camera)
  eo/<id>.tif           1-band uint16 Cartosat PAN DN, GeoTIFF in the map CRS (UTM 42N), axis-aligned crop
                        around the frame footprint (+margin), GSD 0.28 m x 2^k: the coarsest level that is <= the thermal
                        centre GSD (alt / fx), long side <= --eo-max-px
  corr/<id>.npy         float32 (256, 320, 2): (col, row) in eo/<id>.tif of every thermal pixel (NaN = no ground)
  metadata.csv          team-kit schema (filename, lat_sc, lon_sc, lat_gtruth, lon_gtruth, alt, yaw, pitch, roll, cam_*)
  pairs.csv             per sample: split, altitude band, scoring GSD and sigma, footprint centre, EO GSD,
                        satellite scene date, thermal-model donor and parameters, polarity

Modes:
  default   random poses over the satellite coverage (altitude bands / attitude as configured)
  --twin    one sample at the exact pose of every real frame (thermal donor = another frame), for side-by-side
            comparison with the real camera
"""
import argparse
import csv
import hashlib
import math
import os
import shutil
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from st.core import (WGS84, Camera, SatMosaic, alt_band, ground_offsets, gsd_score, haversine_m,  # noqa
                     local_to_latlon, render_camera_dn, sigma_m)
from st.thermal import ThermalModel  # noqa

REF = os.path.expanduser("~/SocialDivine/refdata")
CAM_KEYS = ["cam_fx", "cam_fy", "cam_cx", "cam_cy", "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2"]
META_KEYS = ["filename", "lat_sc", "lon_sc", "lat_gtruth", "lon_gtruth", "alt", "alt_takeoff_pt_dem",
             "yaw", "pitch", "roll"] + CAM_KEYS
G = {}


def signed(a):
    a = float(a) % 360
    return a - 360 if a > 180 else a


def split_of(lat, lon, cell_km, frac):
    cell = (math.floor(lat * 111.0 / cell_km), math.floor(lon * 99.0 / cell_km))
    u = int(hashlib.md5(str(cell).encode()).hexdigest()[:8], 16) / 2 ** 32
    return "train" if u < frac[0] else ("val" if u < frac[0] + frac[1] else "test")


def init_worker(a):
    G["a"] = a
    G["mos"] = SatMosaic(a.sat)
    G["tm"] = ThermalModel(a.calib)
    G["dev"] = list(csv.DictReader(open(os.path.join(a.drone, "metadata.csv"))))
    G["dev_ll"] = np.array([[float(r["lat_gtruth"]), float(r["lon_gtruth"])] for r in G["dev"]])
    G["cam_row"] = G["dev"][0]


def sample_pose(rng, a):
    w = np.array(a.band_weights, float)
    bands = [(100, 300), (300, 1000), (1000, 2000), (2000, a.max_alt)]
    lo, hi = bands[rng.choice(4, p=w / w.sum())]
    alt = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
    d = G["dev"][rng.integers(len(G["dev"]))]
    pitch = signed(d["pitch"]) + rng.normal(0, a.att_jitter)
    roll = signed(d["roll"]) + rng.normal(0, a.att_jitter)
    yaw = float(rng.uniform(0, 360))
    # location: uniform in a random scene's box, kept only if it is fully covered (checked after render)
    s = G["mos"].scenes[rng.integers(len(G["mos"].scenes))]
    w_, s_, e_, n_ = s.bounds_ll
    mlat, mlon = 0.12 * (n_ - s_), 0.12 * (e_ - w_)
    lat = float(rng.uniform(s_ + mlat, n_ - mlat))
    lon = float(rng.uniform(w_ + mlon, e_ - mlon))
    return lat, lon, alt, yaw % 360, pitch % 360, roll % 360


def make_camera(rng, a):
    m = dict(G["cam_row"])
    if a.fx_jitter > 0:
        k = float(math.exp(rng.uniform(-a.fx_jitter, a.fx_jitter)))
        m["cam_fx"], m["cam_fy"] = float(m["cam_fx"]) * k, float(m["cam_fy"]) * k
    return Camera.from_meta(m), m


def eo_crop(mos, cam, lat, lon, alt, yaw, pitch, roll, a):
    e, n, ok = ground_offsets(cam, yaw, pitch, roll, alt, 1)
    la, lo = local_to_latlon(np.where(ok, e, 0), np.where(ok, n, 0), lat, lon)
    to = Transformer.from_crs(WGS84, mos.crs, always_xy=True)
    X, Y = to.transform(lo, la)
    X, Y = np.where(ok, X, np.nan), np.where(ok, Y, np.nan)
    x0, x1, y0, y1 = np.nanmin(X), np.nanmax(X), np.nanmin(Y), np.nanmax(Y)
    mx, my = a.eo_margin * (x1 - x0), a.eo_margin * (y1 - y0)
    x0, x1, y0, y1 = x0 - mx, x1 + mx, y0 - my, y1 + my
    side = max(x1 - x0, y1 - y0)
    # EO at least as sharp as the thermal centre pixel (coarsest 0.28 m * 2^k <= alt / fx), capped in size
    k_res = math.floor(math.log2(max(alt / cam.fx, mos.res) / mos.res))
    k_cap = math.ceil(math.log2(side / (a.eo_max_px * mos.res)))
    gsd = mos.res * 2 ** max(0, k_res, k_cap)
    x0, y1 = math.floor(x0 / gsd) * gsd, math.ceil(y1 / gsd) * gsd
    W, H = int(math.ceil((x1 - x0) / gsd)), int(math.ceil((y1 - y0) / gsd))
    cx = x0 + (np.arange(W) + 0.5) * gsd
    cy = y1 - (np.arange(H) + 0.5) * gsd
    CX, CY = np.meshgrid(cx, cy)
    inv = Transformer.from_crs(mos.crs, WGS84, always_xy=True)
    glon, glat = inv.transform(CX, CY)
    dn, valid, used = mos.sample_latlon(glat, glon, gsd / mos.res)
    eo = np.where(valid, np.rint(dn), 0).astype(np.uint16)
    corr = np.stack([(X - x0) / gsd - 0.5, (y1 - Y) / gsd - 0.5], -1).astype(np.float32)
    return eo, from_origin(x0, y1, gsd, gsd), gsd, corr, used


def one(job):
    a, mos, tm = G["a"], G["mos"], G["tm"]
    idx, seed, twin = job
    rng = np.random.default_rng(seed)
    for attempt in range(40):
        if twin is not None:
            lat, lon = float(twin["lat_gtruth"]), float(twin["lon_gtruth"])
            alt, yaw, pitch, roll = (float(twin[k]) for k in ("alt", "yaw", "pitch", "roll"))
            cam, cam_m = Camera.from_meta(twin), twin
        else:
            lat, lon, alt, yaw, pitch, roll = sample_pose(rng, a)
            cam, cam_m = make_camera(rng, a)
            if a.exclude_dev_km > 0 and haversine_m(G["dev_ll"][:, 0], G["dev_ll"][:, 1], lat, lon).min() \
                    < a.exclude_dev_km * 1000:
                continue
        dn, valid, used, _ = render_camera_dn(mos, cam, lat, lon, alt, yaw, pitch, roll, ss=a.ss)
        if twin is None and valid.mean() < 0.995:
            continue
        break
    else:
        return None
    polarity = -1 if (twin is None and rng.random() < a.p_night) else +1
    frame, tp = tm.render(dn, valid, alt, rng, polarity=polarity,
                          exclude=twin["filename"] if twin is not None else None)
    eo, transform, eo_gsd, corr, eo_used = eo_crop(mos, cam, lat, lon, alt, yaw, pitch, roll, a)

    sid = (os.path.splitext(twin["filename"])[0] if twin is not None else f"syn_{idx:06d}")
    cv2.imwrite(os.path.join(a.out, "thermal", sid + ".png"), frame)
    with rasterio.open(os.path.join(a.out, "eo", sid + ".tif"), "w", driver="GTiff", width=eo.shape[1],
                       height=eo.shape[0], count=1, dtype="uint16", crs=mos.crs, transform=transform, nodata=0,
                       compress="deflate", predictor=2, tiled=True) as ds:
        ds.write(eo, 1)
    np.save(os.path.join(a.out, "corr", sid + ".npy"), corr)
    if twin is not None:
        shutil.copy(os.path.join(a.drone, "frames", twin["filename"]), os.path.join(a.out, "real", sid + ".png"))

    # footprint centre (mean ground point of the image centre ray)
    e, n, ok = ground_offsets(cam, yaw, pitch, roll, alt, 1)
    ce, cn = float(e[cam.h // 2, cam.w // 2]), float(n[cam.h // 2, cam.w // 2])
    fla, flo = local_to_latlon(ce, cn, lat, lon)
    if a.prior_km > 0 and twin is None:
        r, th = a.prior_km * 1000 * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
        sla, slo = local_to_latlon(r * math.cos(th), r * math.sin(th), lat, lon)
    else:
        sla, slo = lat, lon
    meta = {"filename": sid + ".png", "lat_sc": f"{float(sla):.7f}", "lon_sc": f"{float(slo):.7f}",
            "lat_gtruth": f"{lat:.7f}", "lon_gtruth": f"{lon:.7f}", "alt": f"{alt:.2f}",
            "alt_takeoff_pt_dem": twin["alt_takeoff_pt_dem"] if twin is not None else "",
            "yaw": f"{yaw:.4f}", "pitch": f"{pitch:.4f}", "roll": f"{roll:.4f}"}
    for k in CAM_KEYS:
        meta[k] = cam_m[k] if isinstance(cam_m[k], str) else f"{cam_m[k]:.6f}"
    fx = float(meta["cam_fx"])
    pair = {"id": sid, "split": "real_twin" if twin is not None else split_of(lat, lon, a.split_cell_km, a.split),
            "alt": round(alt, 2), "alt_band": alt_band(alt), "gsd_score_m": round(gsd_score(alt, fx), 4),
            "sigma_m": round(sigma_m(alt, fx), 3), "fov_h_deg": round(math.degrees(2 * math.atan(cam.w / 2 / fx)), 2),
            "footprint_lat": f"{float(fla):.7f}", "footprint_lon": f"{float(flo):.7f}",
            "valid_frac": round(float(valid.mean()), 4), "eo_gsd_m": eo_gsd, "eo_w": eo.shape[1],
            "eo_h": eo.shape[0], "sat_scene_dates": "|".join(sorted(set(used + eo_used))),
            "polarity": "night_inverted" if polarity < 0 else "day", **{f"tm_{k}": v for k, v in tp.items()}}
    return meta, pair


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--sat", default=os.path.join(REF, "satellite/cartosat3_pan"))
    ap.add_argument("--drone", default=os.path.join(REF, "drone/d1"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--twin", action="store_true", help="render at the poses of the real frames instead")
    ap.add_argument("--twin-n", type=int, default=0, help="only this many real poses (spread over altitude)")
    ap.add_argument("--band-weights", type=float, nargs=4, default=[0.25, 0.25, 0.25, 0.25],
                    help="share of samples in the score bands 100-300, 300-1000, 1000-2000, >=2000 m")
    ap.add_argument("--max-alt", type=float, default=2500.0)
    ap.add_argument("--att-jitter", type=float, default=1.0, help="deg added to dev pitch/roll draws")
    ap.add_argument("--fx-jitter", type=float, default=0.0, help="log-uniform focal-length (FOV) jitter, 0.1=+-10%%")
    ap.add_argument("--p-night", type=float, default=0.0,
                    help="extra share with inverted polarity (night-like augmentation; real d1 is daytime)")
    ap.add_argument("--prior-km", type=float, default=0.0, help="random search-centre offset written to lat_sc")
    ap.add_argument("--exclude-dev-km", type=float, default=2.0, help="no samples within this of a dev frame")
    ap.add_argument("--split", type=float, nargs=2, default=[0.8, 0.1], help="train, val share; rest test")
    ap.add_argument("--split-cell-km", type=float, default=4.0)
    ap.add_argument("--eo-max-px", type=int, default=2048)
    ap.add_argument("--eo-margin", type=float, default=0.15)
    ap.add_argument("--ss", type=int, default=3, help="supersampling of the camera render")
    a = ap.parse_args()
    for d in ("thermal", "eo", "corr") + (("real",) if a.twin else ()):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    if a.twin:
        rows = sorted(csv.DictReader(open(os.path.join(a.drone, "metadata.csv"))), key=lambda r: float(r["alt"]))
        if a.twin_n:
            rows = [rows[i] for i in np.linspace(0, len(rows) - 1, a.twin_n).round().astype(int)]
        jobs = [(i, a.seed * 100003 + i, r) for i, r in enumerate(rows)]
    else:
        jobs = [(i, a.seed * 100003 + i, None) for i in range(a.n)]
    metas, pairs = [], []
    with Pool(a.workers, initializer=init_worker, initargs=(a,)) as pool:
        for k, res in enumerate(pool.imap(one, jobs, chunksize=1)):
            if res:
                metas.append(res[0])
                pairs.append(res[1])
            if k % 50 == 0:
                print(f"{k}/{len(jobs)}", flush=True)
    with open(os.path.join(a.out, "metadata.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=META_KEYS)
        w.writeheader()
        w.writerows(metas)
    with open(os.path.join(a.out, "pairs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0]))
        w.writeheader()
        w.writerows(pairs)
    print(f"wrote {len(pairs)} samples to {a.out}")


if __name__ == "__main__":
    main()
