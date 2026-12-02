"""Simulated drone frame -> production-preprocessed query, paired with a production-rendered satellite crop, with the
exact ground-truth homography between them. This replaces "warp a crop and call it a query": every step the real
query goes through is reproduced with the production code.

Per pair:
  1. Camera: altitude (log-uniform over a fixed range, default 100-2500 m, plus a share drawn from the high band;
     that variation is what changes the query GSD from ~0.3 to ~6 m/px), yaw uniform, pitch / roll from the validation frames' spread, intrinsics K
     and distortion of a validation frame (the same camera model the metadata gives).
  2. Ideal (undistorted pinhole) sensor image rendered from the satellite map through the flat-ground camera model
     (cre.vendor.query conventions: NED, R = Rz(yaw) Ry(pitch) Rx(roll) @ R_BODY_FROM_CAM, ground at AGL), from a
     satellite render at half the sensor GSD (anti-aliased), then lens distortion applied -> raw sensor frame.
  3. Modality: thermal synthesis (fre.thermal) on the raw sensor frame at sensor resolution, scaled to 16-bit counts.
  4. Production query preparation (`prepare_raw` = cre.vendor.query.prepare minus the file read; a test asserts they
     are identical): undistort, 2-98 % stretch over valid pixels, north-up warp with the *metadata* attitude, which
     differs from the true one by small random errors (altitude, yaw, pitch, roll), as real metadata does.
  5. Production matching geometry: geometry.match_geometry (with the gsd_margin variant of live.py) at the tile level
     a frame at that altitude gets (tile_m of the nearest-altitude validation frame), query resized with
     geometry.resize_query.
  6. Satellite crop: rendered by the production map renderer (MapSet.render) at g_m, size (wc, hc), centred on the
     true footprint centre plus a coarse-candidate offset (uniform in the true-tile disc, radius tile_m / 2).
  7. H_0to1: resized query px -> north-up px -> metadata ground -> ideal sensor px (metadata camera) -> true ground
     (true camera) -> crop px. Lens distortion cancels between steps 2 and 4 (undistort inverts it to sub-pixel).

Only validation-split metadata (camera, altitude, attitude spread, tile level) parameterises this; no drone image
content is used, and test frames contribute nothing except their positions to the exclusion zone (fre.sites).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import thermal

META_ERR = dict(alt_frac=0.02, yaw_deg=1.5, tilt_deg=0.5)   # metadata vs truth (guesses; documented in README)
WIDE_META_ERR = dict(alt_frac=0.08, yaw_deg=6.0, tilt_deg=2.0)


# ---- production query preparation, in memory ----------------------------------------------------------------------

def prepare_raw(meta, raw):
    """cre.vendor.query.prepare(meta, path) for an already-loaded raw frame (float32 counts). Same maths, same order;
    returns {"image", "valid", "info"}."""
    from cre.vendor import query as Q
    from cre.vendor import settings
    h, w = raw.shape
    K = np.array([[Q.fnum(meta, "cam_fx"), 0, Q.fnum(meta, "cam_cx")],
                  [0, Q.fnum(meta, "cam_fy"), Q.fnum(meta, "cam_cy")], [0, 0, 1]])
    dist = np.array([Q.fnum(meta, k) for k in ("cam_k1", "cam_k2", "cam_p1", "cam_p2", "cam_k3")])
    map_x, map_y, valid = Q._undistort_maps(tuple(K.ravel()), tuple(dist), w, h)
    und = cv2.remap(raw, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    lo, hi = np.percentile(und[valid], settings.QUERY_PERCENTILES)
    norm = np.zeros_like(und)
    if hi > lo:
        norm[valid] = np.clip((und[valid] - lo) / (hi - lo), 0, 1)
    R = Q.body_to_ned(Q.fnum(meta, "yaw"), Q.fnum(meta, "pitch"), Q.fnum(meta, "roll")) @ Q.R_BODY_FROM_CAM
    agl = Q.fnum(meta, "alt")
    if agl <= 1:
        raise ValueError(f"unusable altitude {agl}")
    img, mask, info = Q.north_up(norm, valid, K, R, agl)
    return {"image": img, "valid": mask, "info": info}


# ---- camera maths (homogeneous, all planar) -----------------------------------------------------------------------

def cam_R(yaw, pitch, roll):
    from cre.vendor import query as Q
    return Q.body_to_ned(yaw, pitch, roll) @ Q.R_BODY_FROM_CAM


def H_ground_from_sensor(K, R, agl):
    """ideal sensor px (u, v, 1) -> ground (N, E, 1) relative to the nadir, flat ground at agl (NED)."""
    return np.diag([1.0, 1.0, 1.0 / agl]) @ R @ np.linalg.inv(K)


def H_sensor_from_ground(K, R, agl):
    """ground (N, E, 1) -> ideal sensor px: p ~ K R^T [N, E, agl]."""
    return K @ R.T @ np.diag([1.0, 1.0, agl])


def H_px_from_ground(g, w, h, dn=0.0, de=0.0):
    """ground (N, E, 1) -> pixel of a north-up render of w x h at gsd g centred at (dn, de) from the nadir
    (MapSet.render convention, also ablate.gt_shift: x = east / g + w/2 - 0.5, y = h/2 - 0.5 - north / g)."""
    return np.array([[0, 1 / g, w / 2 - 0.5 - de / g], [-1 / g, 0, h / 2 - 0.5 + dn / g], [0, 0, 1]], float)


def H_ground_from_northup(info):
    e_min, _, _, n_max = info["extent_m"]
    g = info["gsd"]
    return np.array([[0, -g, n_max - 0.5 * g], [g, 0, e_min + 0.5 * g], [0, 0, 1]], float)


def H_northup_from_resized(info, rw, rh):
    ho, wo = info["shape"]
    sx, sy = rw / wo, rh / ho
    return np.array([[1 / sx, 0, 0.5 / sx - 0.5], [0, 1 / sy, 0.5 / sy - 0.5], [0, 0, 1]], float)


def _norm(H):
    return H / H[2, 2]


# ---- distortion ----------------------------------------------------------------------------------------------------

_DIST_CACHE = {}


def distort_maps(K, dist, w, h):
    """For each raw (distorted) pixel, the ideal (undistorted) pixel it images -> remap maps raw <- ideal."""
    key = (tuple(np.round(K.ravel(), 6)), tuple(np.round(dist, 9)), w, h)
    if key not in _DIST_CACHE:
        u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        pts = np.stack([u.ravel(), v.ravel()], 1)[:, None, :]
        und = cv2.undistortPoints(pts, K, dist, P=K).reshape(h, w, 2)
        _DIST_CACHE[key] = (und[..., 0].astype(np.float32), und[..., 1].astype(np.float32))
    return _DIST_CACHE[key]


# ---- one sample ----------------------------------------------------------------------------------------------------

def sample_camera(cam, rng, alt=None):
    """cam: fre.sites camera model (from validation metadata). -> dict of true camera parameters."""
    i = int(rng.integers(len(cam["K"])))
    lo, hi = cam["alt_range"]
    if alt is not None:
        a = alt
    elif cam.get("p_high", 0) > 0 and rng.random() < cam["p_high"]:
        a = rng.uniform(*cam["high_range"])                       # oversampled high band (uniform in altitude)
    else:
        a = math.exp(rng.uniform(math.log(lo), math.log(hi)))     # log-uniform: even coverage of GSD octaves
    return dict(K=np.array(cam["K"][i], float), dist=np.array(cam["dist"][i], float), w=int(cam["wh"][0]),
                h=int(cam["wh"][1]), alt=a, yaw=rng.uniform(0, 360),
                pitch=float(rng.normal(0, cam["tilt_std"][0])), roll=float(rng.normal(0, cam["tilt_std"][1])))


def tile_m_for(cam, alt):
    alts = np.array(cam["tile_alt"])
    return float(np.array(cam["tile_m"])[np.argmin(np.abs(np.log(alts) - math.log(alt)))])


def metadata_of(c, rng, err=META_ERR):
    """What the metadata would say: true parameters plus errors. -> meta dict as cre.vendor.query expects (strings
    are not needed: fnum accepts floats)."""
    if err is None:
        err = META_ERR
    K, d = c["K"], c["dist"]
    return {"cam_fx": K[0, 0], "cam_fy": K[1, 1], "cam_cx": K[0, 2], "cam_cy": K[1, 2],
            "cam_k1": d[0], "cam_k2": d[1], "cam_p1": d[2], "cam_p2": d[3], "cam_k3": d[4] if len(d) > 4 else 0.0,
            "alt": c["alt"] * (1 + rng.normal(0, err["alt_frac"])), "yaw": c["yaw"] + rng.normal(0, err["yaw_deg"]),
            "pitch": c["pitch"] + rng.normal(0, err["tilt_deg"]), "roll": c["roll"] + rng.normal(0, err["tilt_deg"])}


def footprint_radius_m(c):
    """Half-diagonal of the ground footprint (true camera), generous for tilt."""
    return 0.5 * math.hypot(c["w"] * c["alt"] / c["K"][0, 0], c["h"] * c["alt"] / c["K"][1, 1]) * 1.3


def simulate(maps, lat, lon, c, rng, margin_ov, match_upsample, cam, modality="thermal", thermal_cfg=None,
             translator=None, meta_err=None, return_debug=False):
    """One pair at nadir (lat, lon) with true camera c. maps: object with render(lat, lon, gsd, w, h) -> (img, valid)
    (cre.vendor.mapsrc.MapSet). margin_ov: {"crop_margin": m, "gsd_margin": g or None}. -> dict or None if the
    renders are not usable (outside the map, camera sees no ground, ...)."""
    from cre.vendor import geo
    from . import prodgeom as FG
    K, R, agl = c["K"], cam_R(c["yaw"], c["pitch"], c["roll"]), c["alt"]
    w, h = c["w"], c["h"]

    # 2. ideal sensor image from the satellite (rendered at half the sensor GSD around the nadir)
    g_sensor = agl / K[0, 0]
    g_r = max(g_sensor / 2, 0.3)
    corners = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1]], float).T
    gc = H_ground_from_sensor(K, R, agl) @ corners
    if (gc[2] <= 0).any():
        return None
    gc = gc[:2] / gc[2]
    half = float(np.abs(gc).max()) * 1.1 + 4 * g_r
    S = int(math.ceil(2 * half / g_r))
    if S > 4096:
        return None
    sat_r, val_r = maps.render(lat, lon, g_r, S, S)
    if sat_r is None or val_r.mean() < 0.95:
        return None
    sat_r = cv2.GaussianBlur(np.nan_to_num(sat_r).astype(np.float32), (0, 0), 0.5 * g_sensor / g_r)   # anti-alias
    H_r_s = _norm(H_px_from_ground(g_r, S, S) @ H_ground_from_sensor(K, R, agl))       # sensor -> sat_r px
    ideal = cv2.warpPerspective(sat_r, H_r_s, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_REFLECT)
    mx, my = distort_maps(K, c["dist"], w, h)
    raw_opt = cv2.remap(ideal, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # 3. modality on the raw sensor frame, as 16-bit counts
    ones = np.ones((h, w), bool)
    if modality == "thermal":
        x = thermal.to_thermal(raw_opt, ones, rng, thermal_cfg, translator)
    else:
        x = thermal.optical_jitter(raw_opt, ones, rng)
    span = rng.uniform(600, 6000)
    raw = np.round(rng.uniform(2000, 20000) + x * span).astype(np.float32)          # uint16-like counts

    # 4. production preparation with metadata attitude
    meta = metadata_of(c, rng, META_ERR if meta_err is None else meta_err)
    try:
        q = prepare_raw(meta, raw)
    except ValueError:
        return None

    # 5. production matching geometry at the tile level of this altitude
    tile_m = tile_m_for(cam, c["alt"])
    level_gsd = tile_m / FG.S.TILE_PX
    with FG.patched(FG.geometry_patches(margin_ov, match_upsample)):
        g = FG.geometry.match_geometry(q["info"], level_gsd)
    qimg, qmask = FG.geometry.resize_query(q["image"], q["valid"], g["rw"], g["rh"])
    if qmask.sum() < 256:
        return None

    # 6. crop centred on the true footprint centre + coarse-candidate offset
    centre = H_ground_from_sensor(K, R, agl) @ np.array([(w - 1) / 2, (h - 1) / 2, 1.0])
    cn, ce = centre[:2] / centre[2]
    r = tile_m / 2 * math.sqrt(rng.uniform())
    t = rng.uniform(0, 2 * math.pi)
    dn, de = cn + r * math.sin(t), ce + r * math.cos(t)
    m_lat, m_lon = geo.m_per_deg(lat)
    lat_c, lon_c = lat + dn / m_lat, lon + de / m_lon
    crop, cval = maps.render(lat_c, lon_c, g["g_m"], g["wc"], g["hc"])
    if crop is None or cval.mean() < FG.S.MIN_CROP_VALID:
        return None

    # 7. exact H: resized query -> crop
    Rm = cam_R(meta["yaw"], meta["pitch"], meta["roll"])
    Km = np.array([[meta["cam_fx"], 0, meta["cam_cx"]], [0, meta["cam_fy"], meta["cam_cy"]], [0, 0, 1]])
    H01 = (H_px_from_ground(g["g_m"], g["wc"], g["hc"], dn, de) @ H_ground_from_sensor(K, R, agl)
           @ H_sensor_from_ground(Km, Rm, meta["alt"]) @ H_ground_from_northup(q["info"])
           @ H_northup_from_resized(q["info"], g["rw"], g["rh"]))
    out = dict(img0=qimg.astype(np.float32), mask0=qmask, img1=np.nan_to_num(crop).astype(np.float32),
               mask1=cval.astype(bool), H_0to1=_norm(H01), modality=modality, alt=c["alt"], g_m=g["g_m"],
               g_query=q["info"]["gsd"], tile_m=tile_m, crop_lat=lat_c, crop_lon=lon_c,
               crop_radius_m=0.5 * math.hypot(g["wc"], g["hc"]) * g["g_m"], sensor_radius_m=float(np.hypot(*gc).max()))
    if return_debug:
        out.update(raw=raw, meta=meta, ideal=ideal, quav=g["quav"])
    return out
