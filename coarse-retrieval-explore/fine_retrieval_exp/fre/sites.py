"""Frame split (100 val / 400 test), the training exclusion zone, the camera model, and the on-the-fly pair dataset.

Split. The 500 d1 frames (the ablation's 180 tune + 320 test) are re-split once, stratified by altitude band, seed 0,
into splits/val.txt (100) and splits/test.txt (400), tracked in git. val = everything that is tuned or selected
(thresholds, settings, checkpoint gates); test = scored once. Each frame keeps its own coarse candidate lists.

Exclusion. Training pixels never come from near a query: a sample is rejected unless BOTH rendered regions (the disc
around the nadir that feeds the simulated drone frame, and the disc around the satellite crop) stay at least
`buffer_m` away from every d1 frame's footprint disc (GT position, radius = that frame's footprint half-diagonal from
its own altitude and intrinsics, x1.3 for tilt). All 500 frames (val and test) are excluded. So no training crop
contains any query's ground-truth position or any part of its footprint.

Camera model. Intrinsics, distortion, image size, altitude range, attitude spread and the altitude -> tile level map
come from the 100 val frames' metadata only.

Spatial train / val. Training-time validation pairs come from held-out map cells (cell_km grid, 1 in val_every);
every sample's rendered regions must lie entirely inside cells of its own class.
"""
from __future__ import annotations

import json
import math
import os
import pickle

import numpy as np

from . import paths

SPLITS_DIR = os.path.join(paths.HERE, "splits")
N_VAL = 100
DEFAULT_MARGINS = ("m0.20_g0.50", "m0.10_g0.50")
DEFAULT_UPSAMPLES = (1.0, 1.5)


# ---- frames and split ---------------------------------------------------------------------------------------------

def all_frames():
    """[(ctx, L)] of all 500 d1 frames, from the ablation's two CAEVL splits (each with its own lists)."""
    paths.setup()
    import margin_sweep as MS
    load = getattr(MS, "_orig_frames", MS.frames)       # exp.py re-points MS.frames at the val / test split
    return load("tune") + load("test")


def make_splits(seed=0, n_val=N_VAL, force=False, log=print):
    """Stratified (altitude band) 100 / 400 split -> splits/{val,test}.txt. Refuses to overwrite unless force."""
    pv, pt = os.path.join(SPLITS_DIR, "val.txt"), os.path.join(SPLITS_DIR, "test.txt")
    if os.path.exists(pv) and not force:
        log(f"split exists: {pv}")
        return read_split("val"), read_split("test")
    fr = all_frames()
    ids = np.array([c["frame_id"] for c, _ in fr])
    band = np.array([str(L["band"]) for _, L in fr])    # altitude-band label, e.g. "ge1200"
    rng = np.random.default_rng(seed)
    n = len(ids)
    val = []
    bands = sorted(set(band.tolist()))
    quota = {b: (band == b).sum() * n_val / n for b in bands}
    take = {b: int(math.floor(q)) for b, q in quota.items()}
    for b in sorted(bands, key=lambda b: quota[b] - take[b], reverse=True)[:n_val - sum(take.values())]:
        take[b] += 1                                          # largest remainders
    for b in bands:
        pool = ids[band == b]
        val += list(rng.choice(pool, take[b], replace=False))
    val = sorted(val)
    test = sorted(set(ids) - set(val))
    os.makedirs(SPLITS_DIR, exist_ok=True)
    open(pv, "w").write("\n".join(val) + "\n")
    open(pt, "w").write("\n".join(test) + "\n")
    log(f"split: {len(val)} val / {len(test)} test, per band val {take}")
    return val, test


def read_split(name):
    p = os.path.join(SPLITS_DIR, f"{name}.txt")
    if not os.path.exists(p):
        raise SystemExit(f"no {p}: run `python train.py sites` (it makes the split) first")
    return [x.strip() for x in open(p) if x.strip()]


def split_frames(name, limit=None, frame_ids=None, _cache={}):
    """[(ctx, L)] of the val / test split (frame-id order), loaded from the original splits."""
    if "all" not in _cache:
        _cache["all"] = {c["frame_id"]: (c, L) for c, L in all_frames()}
    ids = read_split(name)
    if frame_ids:
        ids = [i for i in ids if any(i.startswith(f) for f in frame_ids)]
    ids = ids[:limit] if limit else ids
    return [_cache["all"][i] for i in ids]


# ---- sites: exclusion zone + camera model + map bounds ------------------------------------------------------------

def _fnum(meta, k, d=0.0):
    try:
        return float(meta.get(k, d) or d)
    except ValueError:
        return d


def build_sites(out_dir, buffer_m=1000.0, log=print):
    import cv2
    paths.setup()
    import margin_sweep as MS
    from cre.vendor.mapsrc import MapSet
    make_splits(log=log)
    val_ids = set(read_split("val"))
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
            cam["pitch"].append(_fnum(m, "pitch"))
            cam["roll"].append(_fnum(m, "roll"))
            cam["tile_alt"].append(alt)
            cam["tile_m"].append(float(c["tile_m"]))
    cam["wh"] = [w, h]
    cam["alt_range"] = [min(cam["alt"]) * 0.9, max(cam["alt"]) * 1.1]
    cam["tilt_std"] = [float(np.std(cam["pitch"]) or 1.0), float(np.std(cam["roll"]) or 1.0)]
    p = MS.paths()
    maps = MapSet.from_index(json.load(open(os.path.join(p["processed_dir"], "map_index.json"))), p["sat_dir"],
                             p["processed_dir"])
    bounds = [list(map(float, s.bounds_wgs84)) for s in maps.sources]
    site = dict(exclusion=excl, camera=cam, bounds=bounds, buffer_m=buffer_m,
                lat0=float(np.mean([e["lat"] for e in excl])), lon0=float(np.mean([e["lon"] for e in excl])))
    os.makedirs(out_dir, exist_ok=True)
    json.dump(site, open(os.path.join(out_dir, "sites.json"), "w"), indent=1)
    log(f"sites: {len(excl)} excluded footprints (r {min(e['r_m'] for e in excl):.0f}-"
        f"{max(e['r_m'] for e in excl):.0f} m, + buffer {buffer_m:.0f} m); camera from {len(cam['alt'])} val frames, "
        f"altitude {cam['alt_range'][0]:.0f}-{cam['alt_range'][1]:.0f} m, image {w}x{h}")
    return site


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
    return "val" if hash(cell) % val_every == 0 else "train"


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
                 upsamples=DEFAULT_UPSAMPLES, thermal_cfg=None, translator=None, maps=None, max_tries=200):
        self.site = json.load(open(os.path.join(sites_dir, "sites.json")))
        self.ex = Excluder(self.site)
        self.split, self.epoch_len, self.seed, self.epoch = split, epoch_len, seed, 0
        self.p_visible, self.margins, self.upsamples = p_visible, list(margins), list(upsamples)
        self.thermal_cfg, self.translator, self._maps, self.max_tries = thermal_cfg, translator, maps, max_tries
        b = self.site["bounds"]
        self.areas = np.array([(x[2] - x[0]) * (x[3] - x[1]) for x in b])
        self.rejects = {"exclusion": 0, "cell": 0, "render": 0}

    def __len__(self):
        return self.epoch_len

    @property
    def maps(self):
        if self._maps is None:
            self._maps = load_maps()
        return self._maps

    def sample(self, rng):
        import margin_sweep as MS
        from . import camsim
        cam = self.site["camera"]
        b = self.site["bounds"][rng.choice(len(self.areas), p=self.areas / self.areas.sum())]
        lat, lon = rng.uniform(b[1], b[3]), rng.uniform(b[0], b[2])
        c = camsim.sample_camera(cam, rng)
        r_pre = camsim.footprint_radius_m(c) + camsim.tile_m_for(cam, c["alt"])
        if self.ex.clearance(lat, lon, r_pre) < 0:                     # cheap pre-check before any render
            self.rejects["exclusion"] += 1
            return None
        if disc_class(self.ex, lat, lon, r_pre) != self.split:
            self.rejects["cell"] += 1
            return None
        mo = MS.CONFIGS[self.margins[rng.integers(len(self.margins))]]
        up = self.upsamples[rng.integers(len(self.upsamples))]
        mod = "visible" if rng.random() < self.p_visible else "thermal"
        d = camsim.simulate(self.maps, lat, lon, c, rng, mo, up, cam, mod, self.thermal_cfg, self.translator)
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
           "crop_px_median": np.median([r[4] for r in rows], 0).tolist(), "no_gt_in_any_render": True}
    log(json.dumps(rep))
    json.dump(rep, open(os.path.join(sites_dir, "check.json"), "w"), indent=1)
    return rep
