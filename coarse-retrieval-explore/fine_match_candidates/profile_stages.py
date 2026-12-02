#!/usr/bin/env python3
"""LATENCY ONLY: where SP+LightGlue's per-candidate time goes, one level below bench.py.

    python profile_stages.py [--n-frames 30] [--k 16] [--variants splg_2048_adapt_cache,splg_2048_noadapt_cache]
                             [--splg-weights stock|minima] [--coarse-dir results/coarse_k64] [--torch-profile 2]
                             [--out-dir results/<jetson|laptop>_stages] [--allow-non-jetson]

bench.py times four blocks per candidate (render, SuperPoint, LightGlue, MAGSAC). This script splits each into its
steps, on the same frames, crops and models:

  query prep : imread, undistort remap, percentile stretch, north-up warp, DINO preview, match resize
  render     : control grid (CRS transform), source read (pyramid memmap or GeoTIFF window), stretch,
               interpolated remap grid, remap image, remap validity, MapSet compose
  SuperPoint : fill invalid (CPU), upload, encoder convs, detector head, NMS, threshold, top-k, descriptor head,
               descriptor sampling, keep keypoints on valid pixels
  LightGlue  : input projection, positional encoding, each transformer layer, each confidence head,
               the glue between them (stop check, pruning, filter_matches), final assignment, copy to CPU
  MAGSAC     : mask filtering vs findHomography

Every step ends with a CUDA synchronise, so the instrumented sum is larger than the plain run: the plain
(bench.py-style) feat/match times of the same pairs are recorded next to it to show the overhead. The instrumented
paths are copies of the vendored code with timers; on the first frame their outputs are checked against the plain
code (they must be identical). --torch-profile N adds a torch.profiler pass over N frames: GPU kernel time vs wall
time per block, i.e. whether a block is GPU-bound or launch/CPU-bound.

On a Jetson it refuses to run unless the board is at 15 W with unlocked clocks (guard of scripts/jetson_timing.py).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import platform
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CRE_ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(CRE_ROOT)
for p in (HERE, CRE_ROOT, os.path.join(CRE_ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import fmc_settings as S  # noqa: E402
import geometry  # noqa: E402
import bench  # noqa: E402  (load_inputs, VARIANTS, weights, thermal/guard helpers)

LABEL = "timing only, not accuracy"


class Timer:
    """t.mark(name): ms since the previous mark (after a CUDA sync), accumulated under name."""

    def __init__(self, device, sync=True):
        self.device, self.do_sync = device, sync
        self.ms = defaultdict(float)
        self.t = None

    def _sync(self):
        if self.do_sync and self.device.type == "cuda":
            import torch
            torch.cuda.synchronize(self.device)

    def start(self):
        self._sync()
        self.t = time.perf_counter()

    def mark(self, name):
        self._sync()
        now = time.perf_counter()
        self.ms[name] += (now - self.t) * 1e3
        self.t = now


# ---------------------------------------------------------------- query prep (copy of cre.vendor.query.prepare)
def query_prep_timed(meta, path, level):
    import cv2
    from cre.vendor import query as sdq
    from cre.vendor import settings as qs
    ms = {}
    t = time.perf_counter()

    def mark(n):
        nonlocal t
        now = time.perf_counter()
        ms[n] = (now - t) * 1e3
        t = now

    raw = sdq.read_frame(path)
    mark("q_imread")
    h, w = raw.shape
    f = sdq.fnum
    K = np.array([[f(meta, "cam_fx"), 0, f(meta, "cam_cx")], [0, f(meta, "cam_fy"), f(meta, "cam_cy")], [0, 0, 1]])
    dist = np.array([f(meta, k) for k in ("cam_k1", "cam_k2", "cam_p1", "cam_p2", "cam_k3")])
    map_x, map_y, valid = sdq._undistort_maps(tuple(K.ravel()), tuple(dist), w, h)
    und = cv2.remap(raw, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mark("q_undistort")
    lo, hi = np.percentile(und[valid], qs.QUERY_PERCENTILES)
    norm = np.zeros_like(und)
    if hi > lo:
        norm[valid] = np.clip((und[valid] - lo) / (hi - lo), 0, 1)
    mark("q_stretch")
    R = sdq.body_to_ned(f(meta, "yaw"), f(meta, "pitch"), f(meta, "roll")) @ sdq.R_BODY_FROM_CAM
    img, mask, info = sdq.north_up(norm, valid, K, R, f(meta, "alt"))
    mark("q_northup")
    u8 = np.rint(img * 255).astype(np.uint8)
    ho, wo = u8.shape
    interp = cv2.INTER_AREA if min(ho, wo) >= sdq.PREVIEW_PX else cv2.INTER_LINEAR
    cv2.resize(u8, (sdq.PREVIEW_PX, sdq.PREVIEW_PX), interpolation=interp)
    mark("q_preview")
    geo_ = geometry.match_geometry(info, level)
    qimg, qmask = geometry.resize_query(img, mask, geo_["rw"], geo_["rh"])
    mark("q_resize")
    return qimg, qmask, geo_, ms, (ho, wo)


# ---------------------------------------------------------------- render (copy of cre.vendor.mapsrc render)
def _source_render_timed(src, lat0, lon0, gsd, w, h, ms, info):
    import cv2
    from cre.vendor import geo, mapsrc
    from cre.vendor import settings as ms_settings
    t = time.perf_counter()

    def mark(n):
        nonlocal t
        now = time.perf_counter()
        ms[n] += (now - t) * 1e3
        t = now

    C = mapsrc.CTRL
    u = np.linspace(0, w - 1, C)
    v = np.linspace(0, h - 1, C)
    uu, vv = np.meshgrid(u, v)
    east = (uu + 0.5 - w / 2) * gsd
    north = (h / 2 - vv - 0.5) * gsd
    x, y = geo.local_to_crs(east, north, lat0, lon0, src.crs)
    col, row = src.inv * (np.asarray(x), np.asarray(y))
    cmin, cmax, rmin, rmax = col.min(), col.max(), row.min(), row.max()
    mark("r_grid")
    if cmax < 0 or rmax < 0 or cmin > src.ds.width or rmin > src.ds.height:
        return None, None
    s = max(float(np.hypot(col[0, -1] - col[0, 0], row[0, -1] - row[0, 0])) / max(w - 1, 1), 1e-9)
    c0, r0 = max(0, int(math.floor(cmin)) - 2), max(0, int(math.floor(rmin)) - 2)
    c1, r1 = min(src.ds.width, int(math.ceil(cmax)) + 3), min(src.ds.height, int(math.ceil(rmax)) + 3)
    if c1 <= c0 or r1 <= r0:
        return None, None
    factors = [f for f in src.pyramid if f <= s]
    info["src_px_per_out_px"] = round(s, 3)
    if s > ms_settings.MAX_NATIVE_DECIMATION + 1 and factors:
        f = max(factors)
        p = src.pyramid[f]
        pc0, pr0 = c0 // f, r0 // f
        pc1, pr1 = min(p.shape[1], -(-c1 // f)), min(p.shape[0], -(-r1 // f))
        block = np.asarray(p[pr0:pr1, pc0:pc1])
        mark("r_read")
        src_img = np.where(block > 0, (block.astype(np.float32) - 1) / 254, 0).astype(np.float32)
        valid = block > 0
        mx = (col / f - pc0 - 0.5)
        my = (row / f - pr0 - 0.5)
        mark("r_stretch")
        info["path"] = f"pyramid/{f}"
        info["read_px"] = int(block.size)
    else:
        q = int(min(ms_settings.MAX_NATIVE_DECIMATION, max(1, math.floor(s))))
        # copy of MapSource._native, split into read and stretch
        from rasterio.enums import Resampling
        from rasterio.windows import Window
        win = Window(c0, r0, c1 - c0, r1 - r0)
        oh, ow = max(1, math.ceil((r1 - r0) / q)), max(1, math.ceil((c1 - c0) / q))
        data = src.ds.read(src.bands, window=win, out_shape=(len(src.bands), oh, ow),
                           resampling=Resampling.average if q > 1 else Resampling.nearest).astype(np.float32)
        mark("r_read")
        valid = data[0] != (src.nodata if src.nodata is not None else 0)
        grey = data.mean(axis=0)
        lo, hi = src.stretch
        src_img = np.clip((grey - lo) / (hi - lo), 0, 1)
        src_img[~valid] = 0
        sx, sy = (c1 - c0) / ow, (r1 - r0) / oh
        mx = (col - c0) / sx - 0.5
        my = (row - r0) / sy - 0.5
        mark("r_stretch")
        info["path"] = f"native/q{q}"
        info["read_px"] = int((c1 - c0) * (r1 - r0))
    map_x, map_y = mapsrc._interp_grid(mx, h, w), mapsrc._interp_grid(my, h, w)
    mark("r_interp_grid")
    img = cv2.remap(src_img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mark("r_remap_img")
    cov = cv2.remap(valid.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    out = cov >= 0.999
    mark("r_remap_valid")
    return img, out


def render_timed(maps, lat0, lon0, gsd, w, h):
    from cre.vendor import geo
    ms, info = defaultdict(float), {"n_sources": 0}
    t0 = time.perf_counter()
    img = np.zeros((h, w), np.float32)
    valid = np.zeros((h, w), bool)
    half_m = 0.5 * math.hypot(w, h) * gsd
    m_lat, m_lon = geo.m_per_deg(lat0)
    dlat, dlon = half_m / m_lat, half_m / m_lon
    for src in maps.sources:
        bw, bs, be, bn = src.bounds_wgs84
        if lon0 + dlon < bw or lon0 - dlon > be or lat0 + dlat < bs or lat0 - dlat > bn:
            continue
        i, m = _source_render_timed(src, lat0, lon0, gsd, w, h, ms, info)
        if i is None:
            continue
        info["n_sources"] += 1
        tc = time.perf_counter()
        take = m & ~valid
        img[take] = i[take]
        valid |= take
        ms["r_compose"] += (time.perf_counter() - tc) * 1e3
        if valid.all():
            break
    total = (time.perf_counter() - t0) * 1e3
    ms["r_other"] = max(0.0, total - sum(ms.values()))
    return img, valid, ms, info


# ---------------------------------------------------------------- SuperPoint (copy of vendor superpoint.forward)
def sp_timed(m, image, mask, T):
    """m: SPLGMatcher. Same result as m._extract([m._img(image, mask)], ...) with a mark after every step."""
    import torch
    from matchers import fill_invalid
    from vendor.lightglue.superpoint import simple_nms, top_k_keypoints, sample_descriptors
    sp = m.sp
    T.start()
    filled = fill_invalid(image, mask, 8)
    T.mark("sp_fill_cpu")
    img = torch.from_numpy(filled)[None, None].to(m.device)
    mt = torch.from_numpy(np.ascontiguousarray(mask)).to(m.device)
    T.mark("sp_upload")
    with torch.autocast("cuda", dtype=torch.float16, enabled=m.amp):
        x = sp.relu(sp.conv1a(img))
        x = sp.relu(sp.conv1b(x))
        x = sp.pool(x)
        T.mark("sp_enc_1_fullres")
        x = sp.relu(sp.conv2a(x))
        x = sp.relu(sp.conv2b(x))
        x = sp.pool(x)
        T.mark("sp_enc_2_half")
        x = sp.relu(sp.conv3a(x))
        x = sp.relu(sp.conv3b(x))
        x = sp.pool(x)
        x = sp.relu(sp.conv4a(x))
        x = sp.relu(sp.conv4b(x))
        T.mark("sp_enc_3_4")
        cPa = sp.relu(sp.convPa(x))
        scores = sp.convPb(cPa)
        scores = torch.nn.functional.softmax(scores, 1)[:, :-1]
        b, _, h, w = scores.shape
        scores = scores.permute(0, 2, 3, 1).reshape(b, h, w, 8, 8)
        scores = scores.permute(0, 1, 3, 2, 4).reshape(b, h * 8, w * 8)
        T.mark("sp_det_head")
        scores = simple_nms(scores, sp.conf.nms_radius)
        T.mark("sp_nms")
        if sp.conf.remove_borders:
            pad = sp.conf.remove_borders
            scores[:, :pad] = -1
            scores[:, :, :pad] = -1
            scores[:, -pad:] = -1
            scores[:, :, -pad:] = -1
        best_kp = torch.where(scores > sp.conf.detection_threshold)
        scores = scores[best_kp]
        keypoints = [torch.stack(best_kp[1:3], dim=-1)[best_kp[0] == i] for i in range(b)]
        scores = [scores[best_kp[0] == i] for i in range(b)]
        n_cand = int(keypoints[0].shape[0])
        T.mark("sp_threshold")
        if sp.conf.max_num_keypoints is not None:
            keypoints, scores = list(zip(*[top_k_keypoints(k, s, sp.conf.max_num_keypoints)
                                           for k, s in zip(keypoints, scores)]))
        keypoints = [torch.flip(k, [1]).float() for k in keypoints]
        T.mark("sp_topk")
        cDa = sp.relu(sp.convDa(x))
        descriptors = sp.convDb(cDa)
        descriptors = torch.nn.functional.normalize(descriptors, p=2, dim=1)
        T.mark("sp_desc_head")
        descriptors = [sample_descriptors(k[None], d[None], 8)[0] for k, d in zip(keypoints, descriptors)]
        kp = keypoints[0] + sp.coords_offset
        desc = descriptors[0].transpose(-1, -2).contiguous()
        T.mark("sp_desc_sample")
    keep = m._keep_valid(kp, mt)
    size = (image.shape[1], image.shape[0])
    feat = {"keypoints": kp[keep][None].float(), "descriptors": desc[keep][None].float(),
            "image_size": torch.tensor([size], device=m.device, dtype=torch.float32)}
    T.mark("sp_keep_valid")
    return feat, n_cand


# ---------------------------------------------------------------- LightGlue (hooks on submodules + residual)
class LGHooks:
    """Forward pre/post hooks with a sync on LightGlue's modules; time outside them is the glue."""

    def __init__(self, lg, device):
        import torch
        self.device, self.ms, self.handles, self._t = device, defaultdict(float), [], {}
        self.enabled = False
        named = [("lg_input_proj", lg.input_proj), ("lg_posenc", lg.posenc)]
        named += [(f"lg_layer{i}", mod) for i, mod in enumerate(lg.transformers)]
        named += [(f"lg_conf{i}", mod) for i, mod in enumerate(lg.token_confidence)]
        named += [("lg_assign", mod) for mod in lg.log_assignment]
        for name, mod in named:
            self.handles.append(mod.register_forward_pre_hook(self._pre(name)))
            self.handles.append(mod.register_forward_hook(self._post(name)))
        self.torch = torch

    def _sync(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def _pre(self, name):
        def f(mod, args):
            if self.enabled:
                self._sync()
                self._t[name] = time.perf_counter()
        return f

    def _post(self, name):
        def f(mod, args, out):
            if self.enabled:
                self._sync()
                self.ms[name] += (time.perf_counter() - self._t.pop(name)) * 1e3
        return f

    def reset(self):
        self.ms = defaultdict(float)


def lg_timed(m, hooks, qf, sf, T):
    import torch
    hooks.reset()
    hooks.enabled = True
    T.start()
    r = m.lg({"image0": qf, "image1": sf})
    T.mark("lg_forward")
    hooks.enabled = False
    mt = r["matches"][0]
    p0 = qf["keypoints"][0][mt[:, 0]].cpu().numpy().astype(np.float64)
    p1 = sf["keypoints"][0][mt[:, 1]].cpu().numpy().astype(np.float64)
    T.mark("lg_to_cpu")
    ms = dict(hooks.ms)
    fwd = T.ms.pop("lg_forward")
    ms["lg_glue"] = max(0.0, fwd - sum(ms.values()))  # stop checks, pruning, filter_matches, index building
    return p0, p1, int(r["stop"]), ms


# ---------------------------------------------------------------- MAGSAC split
def magsac_timed(p0, p1, qmask, smask):
    t = time.perf_counter()
    keep = geometry.valid_points(p0, qmask, S.VALID_MARGIN_PX) & geometry.valid_points(p1, smask, S.VALID_MARGIN_PX)
    a, b = p0[keep], p1[keep]
    t1 = time.perf_counter()
    _, inl = geometry.homography(a, b)
    t2 = time.perf_counter()
    return {"ms_mask_filter": (t1 - t) * 1e3, "ms_findhomography": (t2 - t1) * 1e3}, int(len(a)), int(inl.sum())


# ---------------------------------------------------------------- torch.profiler pass
def torch_profile(m, fd, out_dir, name):
    """GPU kernel time vs wall per block for one frame of one variant (plain code, no timers)."""
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if m.device.type == "cuda" else [])
    with profile(activities=acts) as prof:
        with record_function("prepare_query"):
            m.prepare_query(fd["qimg"], fd["qmask"])
        for c in fd["crops"]:
            with record_function("superpoint"):
                sf = m._extract(m._img(c["sat"], c["smask"]),
                                [torch.from_numpy(np.ascontiguousarray(c["smask"])).to(m.device)],
                                [(c["sat"].shape[1], c["sat"].shape[0])])[0]
                bench_sync(m.device)
            with record_function("lightglue"):
                r = m.lg({"image0": m._qfeat, "image1": sf})
                r["matches"][0].cpu()
                bench_sync(m.device)
    tab = prof.key_averages().table(sort_by="cuda_time_total" if m.device.type == "cuda" else "cpu_time_total",
                                    row_limit=40)
    with open(os.path.join(out_dir, f"torch_profile_{name}.txt"), "w") as f:
        f.write(tab)
    blocks = {}
    for ev in prof.key_averages():
        if ev.key in ("superpoint", "lightglue", "prepare_query"):
            blocks[ev.key] = {"calls": ev.count, "wall_ms_total": ev.cpu_time_total / 1e3}
    # GPU busy time per block: sum of kernel durations whose CPU launch lies inside the block's ranges
    ranges = defaultdict(list)
    kernels = []
    for ev in prof.events():
        if ev.name in ("superpoint", "lightglue", "prepare_query") and ev.device_type.name == "CPU":
            ranges[ev.name].append((ev.time_range.start, ev.time_range.end))
    for ev in prof.events():
        dur = getattr(ev, "device_time", None) or getattr(ev, "cuda_time", 0) or 0
        if ev.device_type.name == "CUDA" and dur:
            kernels.append((ev.time_range.start, dur))
    n_launch = defaultdict(int)
    for ev in prof.events():
        if ev.name in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC"):
            for b, rs in ranges.items():
                if any(s <= ev.time_range.start <= e for s, e in rs):
                    n_launch[b] += 1
    for b, rs in ranges.items():
        gpu = 0.0
        for st, dur in kernels:
            if any(s <= st <= e + 50_000 for s, e in rs):  # kernel start may trail the launch a little (us)
                gpu += dur
        blocks.setdefault(b, {})["gpu_kernel_ms_total"] = gpu / 1e3
        blocks[b]["kernel_launches"] = n_launch[b]
    return blocks


def bench_sync(device):
    if device.type == "cuda":
        import torch
        torch.cuda.synchronize(device)


# ---------------------------------------------------------------- main
def verify_equal(m, maps, fd, crop_cands, geo_):
    """Instrumented copies must give the plain code's outputs exactly."""
    import torch
    c = crop_cands[0]
    img_a, val_a = maps.render(float(c["lat"]), float(c["lon"]), geo_["g_m"], geo_["wc"], geo_["hc"])
    img_b, val_b, _, _ = render_timed(maps, float(c["lat"]), float(c["lon"]), geo_["g_m"], geo_["wc"], geo_["hc"])
    assert np.array_equal(img_a, img_b) and np.array_equal(val_a, val_b), "render copy differs"
    cr = fd["crops"][0]
    ref = m._extract(m._img(cr["sat"], cr["smask"]), [torch.from_numpy(np.ascontiguousarray(cr["smask"])).to(m.device)],
                     [(cr["sat"].shape[1], cr["sat"].shape[0])])[0]
    T = Timer(m.device)
    got, _ = sp_timed(m, cr["sat"], cr["smask"], T)
    assert torch.equal(ref["keypoints"], got["keypoints"]), "SuperPoint copy: keypoints differ"
    assert torch.allclose(ref["descriptors"], got["descriptors"], atol=1e-3), "SuperPoint copy: descriptors differ"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coarse", default="p0_cls")
    ap.add_argument("--coarse-dir", default=os.path.join(HERE, "results", "coarse_k64"))
    ap.add_argument("--split", default="test", choices=["tune", "test"])
    ap.add_argument("--n-frames", type=int, default=30)
    ap.add_argument("--k", type=int, default=16, help="candidates per frame")
    ap.add_argument("--variants", default="splg_2048_adapt_cache,splg_2048_noadapt_cache")
    ap.add_argument("--splg-weights", default="stock", choices=sorted(bench.SPLG_WEIGHTS))
    ap.add_argument("--weights-dir", default=bench.WEIGHTS_DIR)
    ap.add_argument("--processed-dir", default=os.path.join(CRE_ROOT, "processed_data"))
    ap.add_argument("--drone-dir", default=os.environ.get("CRE_DRONE", os.path.join(REPO, "refdata", "drone", "d1")))
    ap.add_argument("--sat-dir", default=os.environ.get("CRE_SAT", os.path.join(REPO, "refdata", "satellite", "cartosat3_pan")))
    ap.add_argument("--torch-profile", type=int, default=2, help="frames for the torch.profiler pass (0 = off)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--allow-non-jetson", action="store_true")
    a = ap.parse_args(argv)
    a.k_max_splg, a.k_max_xoftr = a.k, 0

    from jetson_timing import GuardError, enforce_guard
    try:
        guard = enforce_guard(a.allow_non_jetson)
    except GuardError as e:
        raise SystemExit(f"REFUSED: {e}")
    out_dir = a.out_dir or os.path.join(HERE, "results", "jetson_stages" if guard["jetson"] else "laptop_stages")
    os.makedirs(out_dir, exist_ok=True)
    names = [v.strip() for v in a.variants.split(",") if v.strip()]
    for n in names:
        if n not in bench.VARIANTS or bench.VARIANTS[n][0] != "splg":
            raise SystemExit(f"{n}: only SP+LG variants of bench.VARIANTS")
        if bench.VARIANTS[n][1].get("batch", 1) != 1 or not bench.VARIANTS[n][1].get("cache_query", True):
            raise SystemExit(f"{n}: batch/nocache variants are not split here (bench.py covers them)")

    import torch
    torch.manual_seed(S.SEED)
    torch.backends.cudnn.benchmark = False
    import cv2
    cv2.setRNGSeed(S.SEED)
    from cre.vendor.mapsrc import MapSet, load_index
    from matchers import SPLGMatcher, pick_device
    device = pick_device(a.device)

    frames, level_of, cands, meta_of = bench.load_inputs(a)
    pre = os.path.join(a.processed_dir, "sd_preprocess")
    maps = MapSet.from_index(load_index(pre), a.sat_dir, pre)
    sp_w, lg_w = (os.path.join(a.weights_dir, f) for f in bench.SPLG_WEIGHTS[a.splg_weights])
    models = {n: SPLGMatcher(sp_w, lg_w, device=device, **bench.VARIANTS[n][1]) for n in names}
    hooks = {n: LGHooks(models[n].lg, device) for n in names}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    temp0 = bench.thermal_c()
    print(f"[{LABEL}] {guard['label']} | {len(frames)} frames x {a.k} candidates | {names}", flush=True)

    qrows, crows = [], []
    verified = False
    prof_blocks = {}
    t_all = time.time()
    for i, fr in enumerate(frames):
        fid = fr["frame_id"]
        if guard["jetson"]:
            try:
                g2 = enforce_guard(False)
            except GuardError as e:
                raise SystemExit(f"REFUSED mid-run before frame {i + 1}: {e}")
            if g2["clocks"] != guard["clocks"]:
                raise SystemExit(f"REFUSED mid-run: clock limits changed {guard['clocks']} -> {g2['clocks']}")
        meta = dict(meta_of[fid])
        meta["lat_sc"], meta["lon_sc"] = fr["lat_sc"], fr["lon_sc"]
        qimg, qmask, geo_, qms, north_shape = query_prep_timed(
            meta, os.path.join(a.drone_dir, "frames", fr["filename"]), level_of[fid])
        crops = []
        for c in cands[fid][:a.k]:
            img, val, rms, rinfo = render_timed(maps, float(c["lat"]), float(c["lon"]), geo_["g_m"], geo_["wc"], geo_["hc"])
            if val.mean() < S.MIN_CROP_VALID:
                continue
            crops.append({"rank": int(c["rank"]), "hit": int(c["hit"]), "sat": img, "smask": val,
                          "rms": rms, "rinfo": rinfo})
        if not crops:
            continue
        fd = {"qimg": qimg, "qmask": qmask, "crops": crops}
        if not verified:
            verify_equal(models[names[0]], maps, fd, cands[fid][:a.k], geo_)
            verified = True
            print("instrumented copies match the plain code (render, SuperPoint)", flush=True)
        qrows.append({"frame_id": fid, "band": fr["band"], "alt": fr["alt"], "north_h": north_shape[0],
                      "north_w": north_shape[1], "q_w": geo_["rw"], "q_h": geo_["rh"],
                      **{k: round(v, 3) for k, v in qms.items()}})
        rot = i % len(names)
        for n in names[rot:] + names[:rot]:
            m, hk = models[n], hooks[n]
            if i == 0:  # untimed warm-up
                m.prepare_query(qimg, qmask)
                m.match_crops([c["sat"] for c in crops[:4]], [c["smask"] for c in crops[:4]])
            # plain (bench.py-style) timings of the same pairs, for the instrumentation overhead
            plain_q = m.prepare_query(qimg, qmask)
            plain = m.match_crops([c["sat"] for c in crops], [c["smask"] for c in crops])
            # instrumented
            Tq = Timer(device)
            qf, n_cand_q = sp_timed(m, qimg, qmask, Tq)
            for c, pl in zip(crops, plain):
                T = Timer(device)
                sf, n_cand = sp_timed(m, c["sat"], c["smask"], T)
                p0, p1, layers, lgms = lg_timed(m, hk, qf, sf, T)
                mms, n_matches, inl = magsac_timed(p0, p1, qmask, c["smask"])
                row = {"variant": n, "frame_id": fid, "band": fr["band"], "alt": fr["alt"], "rank": c["rank"],
                       "hit": c["hit"], "crop_w": c["sat"].shape[1], "crop_h": c["sat"].shape[0],
                       "render_path": c["rinfo"].get("path"), "src_px_per_out_px": c["rinfo"].get("src_px_per_out_px"),
                       "read_px": c["rinfo"].get("read_px"), "n_sources": c["rinfo"]["n_sources"],
                       "n_kp_q": int(qf["keypoints"].shape[1]), "n_kp_s_raw": n_cand,
                       "n_kp_s": int(sf["keypoints"].shape[1]), "lg_layers": layers, "n_matches": n_matches,
                       "inliers": inl, "plain_qfeat_ms": round(plain_q, 3),
                       "plain_feat_ms": round(pl["parts_ms"]["feat"], 3),
                       "plain_match_ms": round(pl["parts_ms"]["match"], 3)}
                row.update({k: round(v, 3) for k, v in c["rms"].items()})
                row.update({f"q{k}": round(v, 3) for k, v in Tq.ms.items()})
                row.update({k: round(v, 3) for k, v in T.ms.items()})
                row.update({k: round(v, 3) for k, v in lgms.items()})
                row.update({k: round(v, 3) for k, v in mms.items()})
                crows.append(row)
            if a.torch_profile and i < a.torch_profile:
                try:
                    b = torch_profile(m, fd, out_dir, f"{n}_f{i}")
                    for blk, d in b.items():
                        acc = prof_blocks.setdefault(n, {}).setdefault(blk, defaultdict(float))
                        for kk, vv in d.items():
                            acc[kk] += vv
                except Exception as e:  # profiler support on Jetson varies; the timers above do not depend on it
                    print(f"torch.profiler pass failed: {e!r}", flush=True)
                    a.torch_profile = 0
        print(f"{i + 1}/{len(frames)} ({fr['band']}, {len(crops)} crops) {(time.time() - t_all) / 60:.1f} min, "
              f"temp {bench.thermal_c()}", flush=True)

    def dump(rows, path):
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    dump(qrows, os.path.join(out_dir, "query_stages.csv"))
    dump(crows, os.path.join(out_dir, "candidate_stages.csv"))
    run = {"label": LABEL, "guard": guard, "date": datetime.datetime.now().isoformat(timespec="seconds"),
           "host": platform.node(), "args": vars(a), "variants": {n: bench.VARIANTS[n] for n in names},
           "torch": torch.__version__, "cuda": torch.version.cuda, "device": str(device),
           "temp_c_start": temp0, "temp_c_end": bench.thermal_c(),
           "cuda_peak_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device.type == "cuda" else None,
           "torch_profile_blocks": prof_blocks, "minutes": round((time.time() - t_all) / 60, 1)}
    with open(os.path.join(out_dir, f"run_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"), "w") as f:
        json.dump(run, f, indent=1, default=str)
    print(f"wrote {out_dir}/query_stages.csv, candidate_stages.csv ({run['minutes']} min)\nPROFILE_DONE", flush=True)


if __name__ == "__main__":
    main()
