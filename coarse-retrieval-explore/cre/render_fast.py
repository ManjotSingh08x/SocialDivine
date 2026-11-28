"""Faster satellite crop rendering: strategies to compare against `cre.vendor.mapsrc.MapSet.render` (S0).

Every renderer has the same interface:

    r = make_renderer(name, maps)                 # maps: cre.vendor.mapsrc.MapSet
    r.begin_frame(lat0, lon0, gsd, w, h)          # once per frame: search centre + the frame's crop geometry
    img, valid, lat_c, lon_c = r.render(lat, lon, gsd, w, h)

img/valid follow MapSet.render (float32 [0, 1], bool; (None, None) if the crop misses every map). (lat_c, lon_c)
is the crop centre actually used: the candidate itself, except for s4 (mosaic), which snaps it to the frame grid
and returns the snapped centre, so the localisation stays exact.

  s0  baseline MapSet.render
  s1  exact micro-optimisations: control-grid upsampling as two matmuls (cached weights), uint8 -> float32 by a
      lookup table, image + validity remapped in one 2-channel cv2.remap, a second map scene remapped only over
      the rows/columns the first left empty. Same output up to float rounding.
  s2  s1 + approximations: affine warp fitted to the control grid (cv2.warpAffine), and the first scene whose
      coarse pyramid mask covers the whole crop is used alone (no compositing across scenes).
  s3  s1 + per-frame shared source: pyramid windows are converted once per frame over the union of the frame's
      candidates and every crop remaps from a view of it (exact; the native GeoTIFF path falls back to s1).
  s4  mosaic: one north-up grid per frame at g_m centred on the search centre; candidate centres snap to the
      nearest grid pixel; the grid is cached for the frame in BxB blocks. A crop's missing blocks are rendered in
      one call over their bounding rectangle (s1 maths, frame-grid control points), then the crop is sliced from
      the blocks. s4_128 / s4_256 / s4_512 pick B. Differs from s0 by the sub-pixel offset between the frame grid
      and the candidate's own local grid (<= 0.35 px measured over 7 km) and at scene seams.
  s5  s3 with the remap on the GPU (torch grid_sample); the frame's pyramid windows are uploaded once. The crop is
      copied back to the CPU (the harness matches from numpy).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .vendor import geo, mapsrc
from .vendor import settings as vs

CTRL = mapsrc.CTRL
_LUT = np.where(np.arange(256) > 0, (np.arange(256, dtype=np.float32) - 1) / 254, 0).astype(np.float32)
_W = {}


def interp_weights(n):
    """(n, CTRL) bilinear weights: interp_weights(h) @ g @ interp_weights(w).T == mapsrc._interp_grid(g, h, w)."""
    w = _W.get(n)
    if w is None:
        xs = np.linspace(0, CTRL - 1, n)
        x0 = np.minimum(xs.astype(int), CTRL - 2)
        f = xs - x0
        w = np.zeros((n, CTRL))
        w[np.arange(n), x0] = 1 - f
        w[np.arange(n), x0 + 1] += f
        _W[n] = w
    return w


def interp_grid_fast(g, h, w):
    return (interp_weights(h) @ g @ interp_weights(w).T).astype(np.float32)


def crop_offsets(w, h, gsd):
    """Control-point east/north (m) of a w x h crop centred on its origin, as in MapSource.render."""
    u = np.linspace(0, w - 1, CTRL)
    v = np.linspace(0, h - 1, CTRL)
    uu, vv = np.meshgrid(u, v)
    return (uu + 0.5 - w / 2) * gsd, (h / 2 - vv - 0.5) * gsd


def latlon_to_local(lat, lon, lat0, lon0, iters=3):
    """Inverse of geo.local_to_latlon (east, north in metres of (lat0, lon0)) by fixed-point refinement."""
    e, n = geo.approx_offsets_m(lat, lon, lat0, lon0)
    e, n = float(e), float(n)
    for _ in range(iters):
        la, lo = geo.local_to_latlon(e, n, lat0, lon0)
        de, dn = geo.approx_offsets_m(lat, lon, la, lo)
        e, n = e + float(de), n + float(dn)
    return e, n


# ---- one scene ---------------------------------------------------------------------------------------------------

class _Src:
    """Per-scene helpers around a mapsrc.MapSource (coarsest pyramid mask for coverage tests)."""

    def __init__(self, src):
        self.src = src
        self.fmax = max(src.pyramid) if src.pyramid else None

    def control(self, east, north, lat0, lon0):
        x, y = geo.local_to_crs(east, north, lat0, lon0, self.src.crs)
        col, row = self.src.inv * (np.asarray(x), np.asarray(y))
        return np.asarray(col, np.float64), np.asarray(row, np.float64)

    def covers(self, col, row, margin=1):
        """True if the coarsest pyramid level is valid over the crop's bounding box (conservative)."""
        if self.fmax is None:
            return False
        p, f = self.src.pyramid[self.fmax], self.fmax
        c0, c1 = int(math.floor(col.min() / f)) - margin, int(math.ceil(col.max() / f)) + margin
        r0, r1 = int(math.floor(row.min() / f)) - margin, int(math.ceil(row.max() / f)) + margin
        if c0 < 0 or r0 < 0 or c1 >= p.shape[1] or r1 >= p.shape[0]:
            return False
        return bool((np.asarray(p[r0:r1 + 1, c0:c1 + 1]) > 0).all())


def _plan(src, col, row, w):
    """The source window and path MapSource.render would use. -> dict or None (misses this scene)."""
    cmin, cmax, rmin, rmax = col.min(), col.max(), row.min(), row.max()
    if cmax < 0 or rmax < 0 or cmin > src.ds.width or rmin > src.ds.height:
        return None
    s = max(float(np.hypot(col[0, -1] - col[0, 0], row[0, -1] - row[0, 0])) / max(w - 1, 1), 1e-9)
    c0, r0 = max(0, int(math.floor(cmin)) - 2), max(0, int(math.floor(rmin)) - 2)
    c1, r1 = min(src.ds.width, int(math.ceil(cmax)) + 3), min(src.ds.height, int(math.ceil(rmax)) + 3)
    if c1 <= c0 or r1 <= r0:
        return None
    factors = [f for f in src.pyramid if f <= s]
    if s > vs.MAX_NATIVE_DECIMATION + 1 and factors:
        f = max(factors)
        p = src.pyramid[f]
        pc0, pr0 = c0 // f, r0 // f
        pc1, pr1 = min(p.shape[1], -(-c1 // f)), min(p.shape[0], -(-r1 // f))
        return {"kind": "pyr", "f": f, "win": (pc0, pr0, pc1, pr1)}
    q = int(min(vs.MAX_NATIVE_DECIMATION, max(1, math.floor(s))))
    return {"kind": "native", "q": q, "win": (c0, r0, c1, r1)}


def _source_arrays(src, plan, shared=None):
    """-> (stack or None, src_img, valid, mx_fn, my_fn): the pixels to remap from (stack = cached 2-channel
    image+validity view, s3) and the col/row -> source pixel maps."""
    if plan["kind"] in ("pyr", "pyr_maps"):
        f = plan["f"]
        pc0, pr0, pc1, pr1 = plan["win"]
        mxf, myf = (lambda c: c / f - pc0 - 0.5), (lambda r: r / f - pr0 - 0.5)
        if plan["kind"] == "pyr_maps":
            return None, None, None, mxf, myf
        if shared is not None and shared.get((id(src), f)) is not None:
            (uc0, ur0), st = shared[(id(src), f)]
            if uc0 <= pc0 and ur0 <= pr0 and pc1 - uc0 <= st.shape[1] and pr1 - ur0 <= st.shape[0]:
                v = st[pr0 - ur0:pr1 - ur0, pc0 - uc0:pc1 - uc0]
                return v, None, None, mxf, myf
        block = np.asarray(src.pyramid[f][pr0:pr1, pc0:pc1])
        return None, _LUT[block], block > 0, mxf, myf
    c0, r0, c1, r1 = plan["win"]
    img, valid, sx, sy = src._native(c0, r0, c1, r1, plan["q"])
    return None, img, valid, (lambda c: (c - c0) / sx - 0.5), (lambda r: (r - r0) / sy - 0.5)


def render_source(src, col, row, w, h, affine=False, shared=None, gpu=None, rows_cols=None):
    """MapSource.render with the s1 optimisations (and s2 affine / s3 shared / s5 gpu options).

    rows_cols: optional (r0, r1, c0, c1) output sub-rectangle; only it is remapped (the rest is left 0/False).
    -> (img, valid, info) or (None, None, None)."""
    plan = _plan(src, col, row, w)
    if plan is None:
        return None, None, None
    if gpu is not None and gpu.has(src, plan):  # s5: the window is already on the GPU, only the maps are needed
        _, _, _, mxf, myf = _source_arrays(src, dict(plan, kind="pyr_maps"), None)
        src_img = valid = None
    else:
        stack, src_img, valid, mxf, myf = _source_arrays(src, plan, None if gpu is not None else shared)
    mx, my = mxf(col), myf(row)
    info = {"path": f"{plan['kind']}/{plan.get('f', plan.get('q'))}"}
    if gpu is not None:
        img, ok = gpu.remap(src, plan, src_img, valid, mx, my, h, w)
        return img, ok, info
    if stack is None:
        stack = cv2.merge([src_img, valid.astype(np.float32)])
    if affine:
        uu, vv = np.meshgrid(np.linspace(0, w - 1, CTRL), np.linspace(0, h - 1, CTRL))
        A = np.column_stack([uu.ravel(), vv.ravel(), np.ones(uu.size)])
        cx, *_ = np.linalg.lstsq(A, mx.ravel(), rcond=None)
        cy, *_ = np.linalg.lstsq(A, my.ravel(), rcond=None)
        info["affine_err_px"] = float(max(np.abs(A @ cx - mx.ravel()).max(), np.abs(A @ cy - my.ravel()).max()))
        M = np.array([cx, cy], np.float64)
        out = cv2.warpAffine(stack, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return out[..., 0], out[..., 1] >= 0.999, info
    map_x, map_y = interp_grid_fast(mx, h, w), interp_grid_fast(my, h, w)
    if rows_cols is not None:
        r0, r1, c0, c1 = rows_cols
        img = np.zeros((h, w), np.float32)
        ok = np.zeros((h, w), bool)
        out = cv2.remap(stack, map_x[r0:r1, c0:c1], map_y[r0:r1, c0:c1], cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        img[r0:r1, c0:c1] = out[..., 0]
        ok[r0:r1, c0:c1] = out[..., 1] >= 0.999
        return img, ok, info
    out = cv2.remap(stack, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out[..., 0], out[..., 1] >= 0.999, info


# ---- whole map set -------------------------------------------------------------------------------------------------

class Renderer:
    """s0..s5 (see the module docstring). `last` holds per-call info: scenes rendered, path, affine error."""

    def __init__(self, maps, name="s1", block=256, device="cuda"):
        self.maps, self.name, self.block = maps, name, int(block)
        self.srcs = [_Src(s) for s in maps.sources]
        self.shared = None
        self.gpu = _GPU(device) if name == "s5" else None
        self.last = {}
        self.origin = None

    # -- per frame
    def begin_frame(self, lat0, lon0, gsd, w, h, lats=None, lons=None):
        self.origin, self.spec = (float(lat0), float(lon0)), (float(gsd), int(w), int(h))
        self.blocks = {}
        self.shared = None
        if self.name in ("s3", "s5") and lats is not None and len(lats):
            self.shared = self._union_windows(lats, lons, gsd, w, h)
            if self.gpu is not None:
                self.gpu.begin_frame(self.shared)

    def _union_windows(self, lats, lons, gsd, w, h, max_ratio=1.0):
        """Per (scene, pyramid factor): the window covering every candidate's crop, converted once to a 2-channel
        float32 image+validity array. Skipped (per-crop conversion instead) when the union window is larger than
        max_ratio x the summed crop windows, i.e. when the candidates barely overlap."""
        e, n = crop_offsets(w, h, gsd)
        wins, area = {}, {}
        for lat, lon in zip(lats, lons):
            for s in self.srcs:
                col, row = s.control(e, n, float(lat), float(lon))
                plan = _plan(s.src, col, row, w)
                if plan is None or plan["kind"] != "pyr":
                    continue
                key = (id(s.src), plan["f"])
                pc0, pr0, pc1, pr1 = plan["win"]
                area[key] = area.get(key, 0) + (pc1 - pc0) * (pr1 - pr0)
                if key in wins:
                    a = wins[key][1]
                    wins[key] = (s.src, (min(a[0], pc0), min(a[1], pr0), max(a[2], pc1), max(a[3], pr1)))
                else:
                    wins[key] = (s.src, (pc0, pr0, pc1, pr1))
        out = {}
        for key, (src, (c0, r0, c1, r1)) in wins.items():
            if (c1 - c0) * (r1 - r0) > max_ratio * area[key]:
                continue
            block = np.asarray(src.pyramid[key[1]][r0:r1, c0:c1])
            out[key] = ((c0, r0), cv2.merge([_LUT[block], (block > 0).astype(np.float32)]))
        return out

    # -- per candidate
    def render(self, lat, lon, gsd, w, h):
        if self.name == "s0":
            img, valid = self.maps.render(lat, lon, gsd, w, h)
            self.last = {}
            return img, valid, lat, lon
        if self.name.startswith("s4"):
            return self._render_mosaic(lat, lon, gsd, w, h)
        img, valid, info = self._render_at(lat, lon, gsd, w, h, crop_offsets(w, h, gsd))
        self.last = info
        return img, valid, lat, lon

    def _render_at(self, lat0, lon0, gsd, w, h, en):
        """Compose scenes like MapSet.render, with the strategy's per-scene renderer; en = control east/north (m)
        relative to (lat0, lon0)."""
        east, north = en
        img = np.zeros((h, w), np.float32)
        valid = np.zeros((h, w), bool)
        half_m = 0.5 * math.hypot(w, h) * gsd
        m_lat, m_lon = geo.m_per_deg(lat0)
        dlat, dlon = half_m / m_lat, half_m / m_lon
        cand = []
        for s in self.srcs:
            bw, bs, be, bn = s.src.bounds_wgs84
            if lon0 + dlon < bw or lon0 - dlon > be or lat0 + dlat < bs or lat0 - dlat > bn:
                continue
            cand.append(s)
        info = {"n_scenes": 0}
        ctl = {}
        affine = self.name == "s2"
        if affine:  # one scene that covers the whole crop, if any
            for s in cand:
                col, row = ctl[id(s)] = s.control(east, north, lat0, lon0)
                if s.covers(col, row):
                    i, m, inf = render_source(s.src, col, row, w, h, affine=True)
                    if i is not None:
                        info.update(inf or {}, n_scenes=1, single_scene=True)
                        return i, m, info
        for s in cand:
            col, row = ctl.get(id(s)) or s.control(east, north, lat0, lon0)
            rc = None
            if valid.any():  # only the rows/columns still empty
                rr, cc = np.nonzero(~valid)
                rc = (int(rr.min()), int(rr.max()) + 1, int(cc.min()), int(cc.max()) + 1)
            i, m, inf = render_source(s.src, col, row, w, h, affine=affine, shared=self.shared, gpu=self.gpu,
                                      rows_cols=rc if self.gpu is None and not affine else None)
            if i is None:
                continue
            info["n_scenes"] += 1
            info.update({k: v for k, v in inf.items() if k not in info or k == "affine_err_px"})
            take = m & ~valid
            img[take] = i[take]
            valid |= take
            if valid.all():
                break
        return img, valid, info

    # -- s4 mosaic
    def _render_mosaic(self, lat, lon, gsd, w, h):
        g = gsd
        lat0, lon0 = self.origin
        e, n = latlon_to_local(lat, lon, lat0, lon0)
        U0, V0 = int(round(e / g - w / 2)), int(round(-n / g - h / 2))
        ec, nc = (U0 + w / 2) * g, -(V0 + h / 2) * g
        lat_c, lon_c = geo.local_to_latlon(ec, nc, lat0, lon0)
        B = self.block
        img = np.zeros((h, w), np.float32)
        valid = np.zeros((h, w), bool)
        bxs = range(U0 // B, (U0 + w - 1) // B + 1)
        bys = range(V0 // B, (V0 + h - 1) // B + 1)
        missing = [(bx, by) for by in bys for bx in bxs if (bx, by) not in self.blocks]
        if missing:  # one render over the bounding rectangle of the missing blocks, then split into blocks
            mx0, mx1 = min(b[0] for b in missing), max(b[0] for b in missing)
            my0, my1 = min(b[1] for b in missing), max(b[1] for b in missing)
            ri, rv = self._rect(mx0, my0, mx1 - mx0 + 1, my1 - my0 + 1, g)
            for (bx, by) in missing:
                sl = (slice((by - my0) * B, (by - my0 + 1) * B), slice((bx - mx0) * B, (bx - mx0 + 1) * B))
                self.blocks[(bx, by)] = (ri[sl], rv[sl])
        new = len(missing)
        for by in bys:
            for bx in bxs:
                bi, bv = self.blocks[(bx, by)]
                u0, u1 = max(U0, bx * B), min(U0 + w, (bx + 1) * B)
                v0, v1 = max(V0, by * B), min(V0 + h, (by + 1) * B)
                img[v0 - V0:v1 - V0, u0 - U0:u1 - U0] = bi[v0 - by * B:v1 - by * B, u0 - bx * B:u1 - bx * B]
                valid[v0 - V0:v1 - V0, u0 - U0:u1 - U0] = bv[v0 - by * B:v1 - by * B, u0 - bx * B:u1 - bx * B]
        self.last = {"new_blocks": new, "snap_m": float(math.hypot(ec - e, nc - n))}
        return img, valid, float(lat_c), float(lon_c)

    def _rect(self, bx, by, nbx, nby, g):
        """Blocks [bx, bx+nbx) x [by, by+nby) of the frame grid in one render. Pixel (U, V) of the grid sits at east
        (U + 0.5) g, north -(V + 0.5) g of the frame origin."""
        B = self.block
        W, H = nbx * B, nby * B
        lat0, lon0 = self.origin
        uu, vv = np.meshgrid(np.linspace(0, W - 1, CTRL), np.linspace(0, H - 1, CTRL))
        east, north = (bx * B + uu + 0.5) * g, -(by * B + vv + 0.5) * g
        ce, cn = (bx * B + W / 2) * g, -(by * B + H / 2) * g
        clat, clon = geo.local_to_latlon(ce, cn, lat0, lon0)
        # control points stay in the frame's local system; the scene bounds test uses the rectangle centre
        i, m, _ = self._render_at_origin(clat, clon, lat0, lon0, g, W, H, east, north)
        return i, m

    def _render_at_origin(self, clat, clon, lat0, lon0, g, W, H, east, north):
        img = np.zeros((H, W), np.float32)
        valid = np.zeros((H, W), bool)
        half_m = 0.5 * math.hypot(W, H) * g
        m_lat, m_lon = geo.m_per_deg(clat)
        dlat, dlon = half_m / m_lat, half_m / m_lon
        for s in self.srcs:
            bw, bs, be, bn = s.src.bounds_wgs84
            if clon + dlon < bw or clon - dlon > be or clat + dlat < bs or clat - dlat > bn:
                continue
            col, row = s.control(east, north, lat0, lon0)
            rc = None
            if valid.any():
                rr, cc = np.nonzero(~valid)
                rc = (int(rr.min()), int(rr.max()) + 1, int(cc.min()), int(cc.max()) + 1)
            i, m, _ = render_source(s.src, col, row, W, H, rows_cols=rc)
            if i is None:
                continue
            take = m & ~valid
            img[take] = i[take]
            valid |= take
            if valid.all():
                break
        return img, valid, None


class _GPU:
    """s5: remap on the GPU with torch grid_sample (bilinear, zeros outside, align_corners=True = cv2 pixel
    centres). Pyramid windows of the frame are uploaded once in begin_frame."""

    def __init__(self, device):
        import torch
        self.torch = torch
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.frame = {}
        self.W = {}

    def begin_frame(self, shared):
        t = self.torch
        self.frame = {}
        for key, ((c0, r0), st) in (shared or {}).items():
            x = t.from_numpy(np.ascontiguousarray(st.transpose(2, 0, 1)))[None].to(self.device)
            self.frame[key] = ((c0, r0), x)

    def has(self, src, plan):
        return plan["kind"] == "pyr" and (id(src), plan["f"]) in self.frame

    def _w(self, n):
        w = self.W.get(n)
        if w is None:
            w = self.W[n] = self.torch.from_numpy(interp_weights(n)).to(self.device)
        return w

    def remap(self, src, plan, src_img, valid, mx, my, h, w):
        t = self.torch
        key = (id(src), plan.get("f"))
        if plan["kind"] == "pyr" and key in self.frame:
            (c0, r0), x = self.frame[key]
            pc0, pr0, pc1, pr1 = plan["win"]
            x = x[:, :, pr0 - r0:pr1 - r0, pc0 - c0:pc1 - c0]
        else:
            x = t.from_numpy(np.stack([src_img, valid.astype(np.float32)]))[None].to(self.device)
        H, W = x.shape[-2:]
        gx = self._w(h) @ t.from_numpy(mx).to(self.device) @ self._w(w).T
        gy = self._w(h) @ t.from_numpy(my).to(self.device) @ self._w(w).T
        grid = t.stack([gx * (2.0 / max(W - 1, 1)) - 1, gy * (2.0 / max(H - 1, 1)) - 1], -1)[None].float()
        out = t.nn.functional.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0]
        out = out.cpu().numpy()
        return out[0], out[1] >= 0.999


NAMES = ("s0", "s1", "s2", "s3", "s4_128", "s4_256", "s4_512", "s5")


def make_renderer(name, maps, device="cuda"):
    if name.startswith("s4"):
        return Renderer(maps, name, block=int(name.split("_")[1]) if "_" in name else 256)
    if name not in NAMES:
        raise ValueError(f"unknown renderer {name}; one of {NAMES}")
    return Renderer(maps, name, device=device)
