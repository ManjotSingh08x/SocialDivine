"""STHN (two-stage) adapter: direct homography regression, thermal square -> satellite square. No RANSAC.

Ported from goku's fine_matching_bench/sthn.py (origin/goku); STHN is MIT-licensed (arplaboratory/STHN).
Geometry follows STHN's training set-up (database_size 1536, resize_width 256): the thermal input is the largest
centred square of the north-up query that is >= 97 % valid, resized to 256 px; the satellite input is a square of
3 x its ground width, rendered at 1536 px around the candidate centre (the thermal sits in the middle third when
the candidate is right). Both are grey replicated to 3 channels.

Paths: STHN_REPO (default refdata/third_party/STHN, must contain local_pipeline/STHN_demo.py or STHN_demo.py),
STHN_WEIGHTS (default refdata/models/sthn; holds STHN-two-stages/{config.json, model.safetensors}).
"""
from __future__ import annotations

import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RW, DB = 256, 1536
_SRC = np.array([[0, 0], [RW - 1, 0], [0, RW - 1], [RW - 1, RW - 1]], np.float32)


def default_weights():
    return os.environ.get("STHN_WEIGHTS") or os.path.join(REPO, "refdata", "models", "sthn")


def fill_invalid(img, mask):
    """Invalid pixels -> mean of the valid ones, so masks add no fake edges."""
    out = np.array(img, np.float32, copy=True)
    ok = mask & np.isfinite(out)
    out[~ok] = float(out[ok].mean()) if ok.any() else 0.0
    return out


def corners(four_pred):
    """[1, 2, 2, 2] displacement at RW scale -> (4, 2) absolute corners TL, TR, BL, BR at DB scale."""
    org = np.array([[0, 0], [RW - 1, 0], [0, RW - 1], [RW - 1, RW - 1]], np.float64)
    d = np.asarray(four_pred[0].detach().cpu().numpy(), np.float64)  # [xy, row, col]
    disp = np.stack([d[:, 0, 0], d[:, 0, 1], d[:, 1, 0], d[:, 1, 1]])
    return (org + disp + 0.5) * (DB / RW) - 0.5   # pixel-centre convention (no constant NW bias)


def homography_from_corners(dst):
    return cv2.getPerspectiveTransform(_SRC, np.asarray(dst, np.float32)).astype(np.float64)


def thermal_square(qimg, qmask, min_valid=0.97):
    """Largest centred square of the north-up query that is >= min_valid valid -> (crop, x0, y0, side)."""
    h, w = qmask.shape
    s = min(h, w)
    while s >= 32:
        x0, y0 = (w - s) // 2, (h - s) // 2
        if qmask[y0:y0 + s, x0:x0 + s].mean() >= min_valid:
            return fill_invalid(qimg, qmask)[y0:y0 + s, x0:x0 + s], x0, y0, s
        s = int(s * 0.95)
    raise ValueError("no valid thermal square")


def prepare_query(qimg, qmask, gsd, uav_px):
    """-> dict(crop, x0, y0, s, g_s, uav_px): g_s = m/px of the 1536 px satellite square (3 x thermal width)."""
    crop, x0, y0, s = thermal_square(qimg, qmask)
    return {"crop": crop, "x0": x0, "y0": y0, "s": s, "g_s": 3 * s * gsd / DB, "uav_px": tuple(uav_px)}


def nadir_in_sat(H, prep):
    """UAV nadir pixel (query px) -> thermal-square px (0..RW-1 spans the s-px square) -> H -> satellite px, or None."""
    ux, uy = prep["uav_px"]
    s = prep["s"]
    p = np.array([(ux - prep["x0"] + 0.5) * RW / s - 0.5, (uy - prep["y0"] + 0.5) * RW / s - 0.5, 1.0])
    u = H @ p
    if abs(u[2]) < 1e-9:
        return None
    return float(u[0] / u[2]), float(u[1] / u[2])


def scale_rot(H):
    """Scale 1 = the thermal square spans a third of the satellite square; rotation in degrees."""
    A = H[:2, :2]
    return math.sqrt(abs(np.linalg.det(A))) / (DB / (3 * RW)), math.degrees(math.atan2(A[1, 0], A[0, 0]))


def _stub_training_only_imports():
    """STHN's local_pipeline imports wandb, h5py and sklearn at module level for training only; inference never
    touches them. Stub whichever is not installed instead of adding three heavy dependencies."""
    import importlib
    import types
    for name in ("wandb", "h5py", "sklearn", "sklearn.neighbors"):
        try:
            importlib.import_module(name)
        except ImportError:
            import importlib.machinery
            m = types.ModuleType(name)
            m.__spec__ = importlib.machinery.ModuleSpec(name, None)
            m.__path__ = []
            if name == "sklearn.neighbors":
                m.NearestNeighbors = object
            sys.modules[name] = m
    # torchvision: only STHN_demo.main() (image loading), a plotting helper (make_grid) and the training dataset
    # module (transforms built at import time) use it, never the forward pass. kratos has torch 2.15 with no
    # matching torchvision on PyPI, so when it is missing register inert placeholders for the duration of the import.
    # Verified: STHN / UASTHN outputs on identical inputs match a real-torchvision install (laptop) to within
    # 0.01 px of H at 1536 px and 0.05 px of uncertainty (float noise between torch builds).
    tv_stubs = []
    try:
        importlib.import_module("torchvision")
    except ImportError:
        import importlib.machinery

        class _Inert:  # stands in for torchvision objects built at import time (training transforms)
            def __init__(self, *a, **k):
                pass

            def __call__(self, *a, **k):
                return _Inert()

            def __getattr__(self, attr):
                if attr.startswith("__"):
                    raise AttributeError(attr)
                return _Inert()

        class _Missing(types.ModuleType):
            def __getattr__(self, attr):
                if attr.startswith("__"):
                    raise AttributeError(attr)
                return _Inert

        for name in ("torchvision", "torchvision.transforms", "torchvision.transforms.functional",
                     "torchvision.utils", "torchvision.ops", "torchvision.models", "torchvision.datasets"):
            m = _Missing(name)
            m.__spec__ = importlib.machinery.ModuleSpec(name, None)
            m.__path__ = []
            sys.modules[name] = m
            tv_stubs.append(name)
        for name in tv_stubs:  # parent.child attributes, e.g. torchvision.transforms.functional
            parent, _, child = name.rpartition(".")
            if parent:
                object.__setattr__(sys.modules[parent], child, sys.modules[name])
    return tv_stubs  # the caller removes these right after importing STHN, so nothing else sees a fake torchvision


_LOCAL_MODULES = ("utils", "corr", "extractor", "update", "datasets_4cor_img", "STHN_demo", "UASTHN_demo")


def default_repo(name="sthn"):
    var, sub = ("UASTHN_REPO", "UASTHN") if name == "uasthn" else ("STHN_REPO", "STHN")
    return os.environ.get(var) or os.path.join(REPO, "refdata", "third_party", sub)


class STHN:
    """name 'sthn' (STHN-two-stages) or 'uasthn' (UASTHN: CropTTA uncertainty, ue_num_crops=5, ue_shift=32,
    'random' shifts; the upstream draws them from default_rng(0) on every call, so the result is deterministic)."""
    UE = dict(ue_num_crops=5, ue_shift=32, ue_shift_crops_types="random")

    def __init__(self, device, repo=None, weights=None, name="sthn"):
        import torch
        from safetensors.torch import load_model
        self.uncertainty = name == "uasthn"
        demo, cls, wdir = ("UASTHN_demo", "UASTHN", "UASTHN") if self.uncertainty else ("STHN_demo", "STHN", "STHN-two-stages")
        repo = repo or default_repo(name)
        weights = weights or default_weights()
        for sub in ("local_pipeline", ""):  # the demo module lives in local_pipeline/ or at the repo root
            p = os.path.join(repo, sub) if sub else repo
            if os.path.isfile(os.path.join(p, demo + ".py")):
                break
        else:
            raise FileNotFoundError(f"{demo}.py not found under {repo} (run setup_weights.sh)")
        # STHN and UASTHN both ship local_pipeline/{utils,corr,...}: never reuse the other repo's modules, and never
        # leave them (or their sys.path entries) behind: scripts/evaluate.py etc. share those generic names.
        tp = os.path.join(REPO, "refdata", "third_party")
        orig_path = list(sys.path)
        before = set(sys.modules)

        def _third_party(mod):
            f = getattr(mod, "__file__", None)
            return bool(f) and os.path.abspath(f).startswith(tp + os.sep)

        for m in _LOCAL_MODULES:
            if m in sys.modules and _third_party(sys.modules[m]):
                sys.modules.pop(m, None)
        before = set(sys.modules)
        try:
            for q in list(sys.path):
                if q.startswith(tp):
                    sys.path.remove(q)
            sys.path.insert(0, p)
            if repo != p:
                sys.path.insert(0, repo)
            sys.path.insert(0, p)
            tv_stubs = _stub_training_only_imports()
            try:
                Net = getattr(__import__(demo), cls)
            finally:  # e.g. transformers probes sys.modules for torchvision: never leave the placeholder registered
                for tvn in tv_stubs:
                    sys.modules.pop(tvn, None)
            wpath = os.path.join(weights, wdir)
            with open(os.path.join(wpath, "config.json")) as f:
                cfg = json.load(f)["model_config"]
            assert (cfg["database_size"], cfg["resize_width"]) == (DB, RW), cfg
            self.torch, self.device = torch, device
            self.net = Net(model_config=cfg)
            load_model(self.net, os.path.join(wpath, "model.safetensors"), strict=True)
            self.net = self.net.to(device).eval()
        finally:  # the model keeps its own references; drop the repo's modules and path entries
            sys.path[:] = orig_path
            for m in set(sys.modules) - before:
                if _third_party(sys.modules.get(m)):
                    sys.modules.pop(m, None)

    def thermal_tensor(self, prep):
        th = self.torch.from_numpy(cv2.resize(prep["crop"], (RW, RW), interpolation=cv2.INTER_AREA))[None, None]
        return th.expand(-1, 3, -1, -1).to(self.device)

    def predict(self, th, sat, smask):
        """th: [1, 3, RW, RW] thermal; sat/smask: DB x DB crop -> (3 x 3 H thermal px -> satellite px,
        per-corner std in 1536-scale satellite px (8 values) for uasthn, else None)."""
        torch = self.torch
        with torch.inference_mode():
            sa = torch.from_numpy(fill_invalid(sat, smask))[None, None].expand(-1, 3, -1, -1).to(self.device)
            unc = None
            if self.uncertainty:
                four, std = self.net.forward_with_uncertainty(sa, th, **self.UE)
                unc = std.detach().cpu().numpy().astype(np.float64).ravel() * (DB / RW)
            else:
                four = self.net(sa, th)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        return homography_from_corners(corners(four)), unc
