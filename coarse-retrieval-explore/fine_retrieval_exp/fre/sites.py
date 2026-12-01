"""Frames (the ablation's 180 tune / 320 test split), the training exclusion zone, the camera model, and the
on-the-fly pair dataset.

Frames. The ablation's CAEVL split is kept: 180 tune frames (everything that is tuned or selected: thresholds,
settings, margins, checkpoint gates) and 320 test frames (scored once per frozen choice). Keeping it makes every
result here directly comparable with fine-retrieval-ablation (DISK x1.5 5.45, production 2.62) on the same frames,
with nothing ever tuned on test. In this module "val" means the 180 tune frames.

Exclusion. Training pixels never come from near a query: a sample is rejected unless BOTH rendered regions (the disc
around the nadir that feeds the simulated drone frame, and the disc around the satellite crop) stay at least
`buffer_m` away from every d1 frame's footprint disc (GT position, radius = that frame's footprint half-diagonal from
its own altitude and intrinsics, x1.3 for tilt). All 500 frames (tune and test) are excluded. So no training crop
contains any query's ground-truth position or any part of its footprint.

Camera model. Intrinsics, distortion, image size, attitude spread and the altitude -> tile level map come from the 180
tune frames' metadata only (no image content). The simulated altitude range is fixed (default 100-2500 m, log-uniform,
plus a share drawn uniformly from the high band) rather than taken from the frames, so the training GSD range covers
altitudes the final evaluation may fly that d1 does not.

Spatial train / val. Training-time validation pairs come from held-out map cells (cell_km grid, 1 in val_every);
every sample's rendered regions must lie entirely inside cells of its own class.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pickle

import numpy as np

from . import paths

# crop configs / query upsamples sampled in training = the evaluation grid of the 9.1 sweep (plain margins at x1.0,
# with x1.5 kept at a lower weight so the production geometry is also seen)
DEFAULT_MARGINS = ("m0.05", "m0.10", "m0.15", "m0.20", "m0.30")
DEFAULT_UPSAMPLES = (1.0, 1.5)
DEFAULT_UPSAMPLE_WEIGHTS = (0.75, 0.25)
ALT_RANGE = (100.0, 2500.0)          # simulated altitude, log-uniform
HIGH_RANGE = (1200.0, 2500.0)        # oversampled band (most points are lost at >= 1200 m)
P_HIGH = 0.35


# ---- frames --------------------------------------------------------------------------------------------------------

def _ms():
    paths.setup()
    import margin_sweep as MS
    return MS


def all_frames():
    """[(ctx, L)] of all 500 d1 frames (180 tune + 320 test, each with its own coarse lists)."""
    MS = _ms()
    return MS.frames("tune") + MS.frames("test")


def split_frames(name, limit=None, frame_ids=None):
    """[(ctx, L)] of "val" (= the ablation's 180 tune frames) or "test" (its 320 test frames)."""
    return _ms().frames({"val": "tune", "tune": "tune", "test": "test"}[name], limit, frame_ids)


def tune_ids():
    return {c["frame_id"] for c, _ in split_frames("val")}


# ---- sites: exclusion zone + camera model + map bounds ------------------------------------------------------------

def _fnum(meta, k, d=0.0):
    try:
        return float(meta.get(k, d) or d)
    except ValueError:
        return d


def _wrap180(a):
    return float((a + 180.0) % 360.0 - 180.0)


def build_sites(out_dir, buffer_m=1000.0, alt_range=ALT_RANGE, high_range=HIGH_RANGE, p_high=P_HIGH, log=print):
    import cv2
    paths.setup()
    import margin_sweep as MS
    from cre.vendor.mapsrc import MapSet
    val_ids = tune_ids()
    fr = all_frames()
    c0 = next(c for c, _ in fr if c["frame_id"] in val_ids)
    shape = cv2.imread(c0["image_path"], cv2.IMREAD_UNCHANGED).shape[:2]          # (h, w) of the camera
    h, w = int(shape[0]), int(shape[1])
    excl, cam = [], {"K": [], "dist": [], "alt": [], "pitch": [], "roll": [], "tile_alt": [], "tile_m": []}
    for c, L in fr:
        m = c["meta"]
        alt, fx, fy = _fnum(m, "alt"), _fnum(m, "cam_fx"), _fnum(m, "cam_fy")
        r = 0.5 * math.hypot(w * alt / fx, h * alt / fy) * 1.3
        excl.append({"frame_id": c["frame_id"], "lat": float(L["lat_gt"]), "lon": float(L["lon_gt"]), "r_m": r})
        if c["frame_id"] in val_ids:                                                 # camera model: val only
            cam["K"].append([[fx, 0, _fnum(m, "cam_cx")], [0, fy, _fnum(m, "cam_cy")], [0, 0, 1]])
            cam["dist"].append([_fnum(m, k) for k in ("cam_k1", "cam_k2", "cam_p1", "cam_p2", "cam_k3")])
            cam["alt"].append(alt)
            cam["pitch"].append(_wrap180(_fnum(m, "pitch")))     # metadata angles are in [0, 360): 357 = -3 deg
            cam["roll"].append(_wrap180(_fnum(m, "roll")))
            cam["tile_alt"].append(alt)
            cam["tile_m"].append(float(c["tile_m"]))
    cam["wh"] = [w, h]
    cam["alt_range"] = [float(x) for x in alt_range]
    cam["high_range"] = [float(x) for x in high_range]
    cam["p_high"] = float(p_high)
    cam["tune_alt_range"] = [min(cam["alt"]), max(cam["alt"])]
    cam["tilt_std"] = [float(np.std(cam["pitch"]) or 1.0), float(np.std(cam["roll"]) or 1.0)]
    if max(cam["tilt_std"]) > 20:
        raise SystemExit(f"tilt spread {cam['tilt_std']} deg: attitude convention not understood, check the metadata")
    p = MS.paths()
    maps = MapSet.from_index(json.load(open(os.path.join(p["processed_dir"], "map_index.json"))), p["sat_dir"],
                             p["processed_dir"])
    bounds = [list(map(float, s.bounds_wgs84)) for s in maps.sources]
    site = dict(exclusion=excl, camera=cam, bounds=bounds, buffer_m=buffer_m,
                lat0=float(np.mean([e["lat"] for e in excl])), lon0=float(np.mean([e["lon"] for e in excl])))
    os.makedirs(out_dir, exist_ok=True)
    cells = valid_cells(maps, bounds, Excluder(site), log=log)
    np.save(os.path.join(out_dir, "valid_cells.npy"), cells)
    site["valid_cells"] = {"file": "valid_cells.npy", "cell_m": VALID_CELL_M, "n": int(len(cells))}
    json.dump(site, open(os.path.join(out_dir, "sites.json"), "w"), indent=1)
    log(f"sites: {len(excl)} excluded footprints (r {min(e['r_m'] for e in excl):.0f}-"
        f"{max(e['r_m'] for e in excl):.0f} m, + buffer {buffer_m:.0f} m); camera from {len(cam['alt'])} tune frames "
        f"(tune altitudes {cam['tune_alt_range'][0]:.0f}-{cam['tune_alt_range'][1]:.0f} m); simulated altitude "
        f"{alt_range[0]:.0f}-{alt_range[1]:.0f} m log-uniform, {p_high:.0%} from {high_range[0]:.0f}-"
        f"{high_range[1]:.0f} m; image {w}x{h}")
    return site


VALID_CELL_M = 250.0          # sampling grid: nadirs are drawn only from cells with imagery all around them


def valid_cells(maps, bounds, ex, cell_m=VALID_CELL_M, log=print):
    """Sampling grid over all map bounds: per cell with imagery -> (lat, lon, distance to the nearest nodata in m,
    clearance from the exclusion zone in m = distance to the nearest excluded footprint disc minus the buffer).
    -> (N, 4) float64, cells with clearance > 0 only. The dataset then draws a camera first and a nadir only from cells
    whose nodata distance and clearance fit that camera's footprint, so rejections cost nothing and the altitude mix
    stays as sampled (uniform draws in the scenes' bounding boxes mostly land on nodata of the rotated strips)."""
    import cv2
    from cre.vendor import geo
    b = np.array(bounds)
    w_, s_, e_, n_ = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    lat0, lon0 = (s_ + n_) / 2, (w_ + e_) / 2
    m_lat, m_lon = geo.m_per_deg(lat0)
    W, H = int(math.ceil((e_ - w_) * m_lon / cell_m)) + 2, int(math.ceil((n_ - s_) * m_lat / cell_m)) + 2
    _, valid = maps.render(lat0, lon0, cell_m, W, H)
    pad = cv2.copyMakeBorder(valid.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1] * cell_m - 0.5 * cell_m
    yy, xx = np.nonzero(valid)
    east, north = (xx + 0.5 - W / 2) * cell_m, (H / 2 - yy - 0.5) * cell_m
    lat, lon = (np.asarray(v, float) for v in geo.local_to_latlon(east, north, lat0, lon0))
    x, y = ex.xy(lat, lon)
    clear = np.empty(len(lat))
    for i in range(0, len(lat), 5000):                    # chunked: cells x exclusion discs
        d = np.hypot(x[i:i + 5000, None] - ex.x[None, :], y[i:i + 5000, None] - ex.y[None, :]) - ex.r[None, :]
        clear[i:i + 5000] = d.min(1) - ex.buffer
    keep = clear > 0
    out = np.stack([lat, lon, dist[yy, xx], clear], 1)[keep]
    for r in (500, 1000, 2000, 3000, 4000):
        log(f"sites: cells fitting a {r} m disc (imagery and clearance): {int(((out[:, 2] >= r) & (out[:, 3] >= r)).sum())}")
    log(f"sites: {int(valid.sum())} cells with imagery ({cell_m:.0f} m grid), {len(out)} outside the exclusion zone")
    return out


class Excluder:
    def __init__(self, site):
        self.lat0, self.lon0 = site["lat0"], site["lon0"]
        e = site["exclusion"]
        self.x, self.y = self.xy(np.array([v["lat"] for v in e]), np.array([v["lon"] for v in e]))
        self.r = np.array([v["r_m"] for v in e])
        self.buffer = float(site["buffer_m"])

    def xy(self, lat, lon):
        k = 111_320.0
        return (np.asarray(lon) - self.lon0) * k * math.cos(math.radians(self.lat0)), (np.asarray(lat) - self.lat0) * k

    def clearance(self, lat, lon, radius_m):
        """Distance (m) between a disc and the nearest excluded footprint disc, minus the buffer (>= 0 = allowed)."""
        x, y = self.xy(lat, lon)
        return float(np.min(np.hypot(self.x - x, self.y - y) - self.r - radius_m) - self.buffer)

    def contains_gt(self, lat, lon, radius_m):
        x, y = self.xy(lat, lon)
        return bool((np.hypot(self.x - x, self.y - y) <= radius_m).any())


def cell_class(ex, lat, lon, cell_km=5.0, val_every=10):
    x, y = ex.xy(lat, lon)
    cell = (int(math.floor(float(x) / (cell_km * 1000))), int(math.floor(float(y) / (cell_km * 1000))))
    h = int.from_bytes(hashlib.blake2b(f"{cell[0]},{cell[1]}".encode(), digest_size=8).digest(), "little")
    return "val" if h % val_every == 0 else "train"


def disc_class(ex, lat, lon, radius_m, **kw):
    """Class of a disc if all 4 bounding-box corners and the centre share one class, else None."""
    k = 111_320.0
    dlat, dlon = radius_m / k, radius_m / (k * math.cos(math.radians(lat)))
    cls = {cell_class(ex, lat + a * dlat, lon + b * dlon, **kw) for a in (-1, 0, 1) for b in (-1, 0, 1)
           if abs(a) + abs(b) != 1}
    return cls.pop() if len(cls) == 1 else None


# ---- dataset -------------------------------------------------------------------------------------------------------

def load_maps():
    if os.environ.get("FRE_FAKE_MAP"):                  # tests / laptop smoke runs only
        from .fakemap import FakeMap
        return FakeMap()
    paths.setup()
    import margin_sweep as MS
    from cre.vendor.mapsrc import MapSet
    p = MS.paths()
    return MapSet.from_index(json.load(open(os.path.join(p["processed_dir"], "map_index.json"))), p["sat_dir"],
                             p["processed_dir"])


class SimDataset:
    """Item i of epoch e: deterministic in (seed, e, i). Rejection-samples nadir positions until the simulated pair
    is usable, outside the exclusion zone, and inside cells of `split`. Returns camsim.simulate dicts."""

    def __init__(self, sites_dir, split="train", epoch_len=10000, seed=0, p_visible=0.15, margins=DEFAULT_MARGINS,
                 upsamples=DEFAULT_UPSAMPLES, upsample_weights=None, thermal_cfg=None, translator=None, maps=None,
                 max_tries=2000, meta_err=None):
        self.site = json.load(open(os.path.join(sites_dir, "sites.json")))
        self.ex = Excluder(self.site)
        self.split, self.epoch_len, self.seed, self.epoch = split, epoch_len, seed, 0
        self.p_visible, self.margins, self.upsamples = p_visible, list(margins), list(upsamples)
        w = upsample_weights
        if w is None:
            w = DEFAULT_UPSAMPLE_WEIGHTS if tuple(self.upsamples) == DEFAULT_UPSAMPLES else [1.0] * len(self.upsamples)
        if len(w) != len(self.upsamples):
            raise ValueError(f"upsample_weights {w} do not match upsamples {self.upsamples}")
        self.upsample_p = np.asarray(w, float) / float(np.sum(w))
        self.thermal_cfg, self.translator, self._maps, self.max_tries = thermal_cfg, translator, maps, max_tries
        self.meta_err = meta_err
        b = self.site["bounds"]
        self.areas = np.array([(x[2] - x[0]) * (x[3] - x[1]) for x in b])
        self.rejects = {"exclusion": 0, "cell": 0, "render": 0}
        vc = self.site.get("valid_cells")
        self.cells = np.load(os.path.join(sites_dir, vc["file"])) if vc else None
        self.cell_m = float(vc["cell_m"]) if vc else 0.0

    def __len__(self):
        return self.epoch_len

    @property
    def maps(self):
        if self._maps is None:
            self._maps = load_maps()
        return self._maps

    def sample(self, rng, meta_err=None):
        import margin_sweep as MS
        from . import camsim
        cam = self.site["camera"]
        c = camsim.sample_camera(cam, rng)
        r_pre = camsim.footprint_radius_m(c) + camsim.tile_m_for(cam, c["alt"])
        if self.cells is not None and len(self.cells):
            from cre.vendor import geo
            fit = np.nonzero((self.cells[:, 2] >= camsim.footprint_radius_m(c) * 1.1 + self.cell_m)
                             & (self.cells[:, 3] >= r_pre + self.cell_m))[0]
            if not len(fit):
                self.rejects["coverage"] = self.rejects.get("coverage", 0) + 1
                return None
            lat, lon = self.cells[fit[rng.integers(len(fit))], :2]
            m_lat, m_lon = geo.m_per_deg(lat)
            lat += rng.uniform(-0.5, 0.5) * self.cell_m / m_lat
            lon += rng.uniform(-0.5, 0.5) * self.cell_m / m_lon
        else:                                                           # no grid (tests / fake map): bounding boxes
            b = self.site["bounds"][rng.choice(len(self.areas), p=self.areas / self.areas.sum())]
            lat, lon = rng.uniform(b[1], b[3]), rng.uniform(b[0], b[2])
        if self.ex.clearance(lat, lon, r_pre) < 0:                     # cheap pre-check before any render
            self.rejects["exclusion"] += 1
            return None
        if disc_class(self.ex, lat, lon, r_pre) != self.split:
            self.rejects["cell"] += 1
            return None
        mo = MS.CONFIGS[self.margins[rng.integers(len(self.margins))]]
        up = self.upsamples[rng.choice(len(self.upsamples), p=self.upsample_p)]
        mod = "visible" if rng.random() < self.p_visible else "thermal"
        d = camsim.simulate(self.maps, lat, lon, c, rng, mo, up, cam, mod, self.thermal_cfg, self.translator,
                            meta_err=self.meta_err if meta_err is None else meta_err)
        if d is None:
            self.rejects["render"] += 1
            return None
        sensor_disc = (lat, lon, d["sensor_radius_m"] * 1.1 + 50)
        crop_disc = (d["crop_lat"], d["crop_lon"], d["crop_radius_m"] + 50)
        for disc in (sensor_disc, crop_disc):                          # exact check on what was rendered
            if self.ex.clearance(*disc) < 0 or self.ex.contains_gt(*disc):
                self.rejects["exclusion"] += 1
                return None
            if disc_class(self.ex, *disc) != self.split:
                self.rejects["cell"] += 1
                return None
        d.update(nadir_lat=lat, nadir_lon=lon, margin=mo, upsample=up)
        return d

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i])
        for _ in range(self.max_tries):
            d = self.sample(rng)
            if d is not None:
                return d
        raise RuntimeError(f"no usable {self.split} sample after {self.max_tries} tries ({self.rejects}); "
                           f"lower --buffer-m or check the map coverage")


def val_samples(sites_dir, n=300, seed=12345, **kw):
    """Fixed validation pairs (held-out cells), generated once and cached as a pickle next to sites.json."""
    p = os.path.join(sites_dir, f"val_{n}_s{seed}.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    ds = SimDataset(sites_dir, "val", epoch_len=n, seed=seed, **kw)
    out = [ds[i] for i in range(n)]
    for d in out:
        for k in ("raw", "meta", "ideal"):
            d.pop(k, None)
    pickle.dump(out, open(p + ".tmp", "wb"))
    os.replace(p + ".tmp", p)
    return out


def check(sites_dir, n=200, seed=7, log=print):
    """Draw n training samples; report rejection counts, altitude / GSD coverage, and assert none contains a GT."""
    ds = SimDataset(sites_dir, "train", epoch_len=n, seed=seed)
    rows = []
    for i in range(n):
        d = ds[i]
        for lat, lon, r in ((d["nadir_lat"], d["nadir_lon"], d["sensor_radius_m"]),
                            (d["crop_lat"], d["crop_lon"], d["crop_radius_m"])):
            assert not ds.ex.contains_gt(lat, lon, r), "a training render contains a query ground truth"
            assert ds.ex.clearance(lat, lon, r) >= 0
        rows.append((d["alt"], d["g_query"], d["g_m"], d["img0"].shape, d["img1"].shape, d["modality"]))
    alt = np.array([r[0] for r in rows])
    gq = np.array([r[1] for r in rows])
    gm = np.array([r[2] for r in rows])
    rep = {"n": n, "rejects": ds.rejects, "alt_m_pct5_50_95": np.percentile(alt, [5, 50, 95]).round(0).tolist(),
           "query_gsd_pct5_50_95": np.percentile(gq, [5, 50, 95]).round(2).tolist(),
           "match_gsd_pct5_50_95": np.percentile(gm, [5, 50, 95]).round(2).tolist(),
           "query_px_median": np.median([r[3] for r in rows], 0).tolist(),
           "crop_px_median": np.median([r[4] for r in rows], 0).tolist(), "no_gt_in_any_render": True,
           "accept_rate": round(n / max(1, n + sum(ds.rejects.values())), 3),
           "share_ge_1200m": round(float((alt >= 1200).mean()), 3)}
    log(json.dumps(rep))
    json.dump(rep, open(os.path.join(sites_dir, "check.json"), "w"), indent=1)
    return rep
