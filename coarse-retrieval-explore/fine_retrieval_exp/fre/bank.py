"""Pre-rendered training-pair bank: render once on every vCPU, train many times at full GPU speed.

Rendering a pair (satellite render, perspective warp, thermal synthesis, production prepare, crop render) costs ~0.1-1 s
of CPU. Colab GPU runtimes have ~12 vCPUs, which cannot feed an A100 / H100 on the fly. The bank renders pairs with
the *same* SimDataset code (exclusion zone, held-out cells, exact GT, production preprocessing), in parallel over all
cores, into shards; stage 1 and both stage-2 runs then read the same shards.

  build(sites_dir, out_dir, n, ...)     shard k = SimDataset("train", seed)[k*S : (k+1)*S] (epoch 0), one process per
                                         shard, atomic writes, skips finished shards (resumable); optional mirror dir
                                         (Drive) gets a copy of each shard as it finishes and is restored from
  BankDataset(dir, seed)                 torch IterableDataset: shuffled shard order per pass, workers split shards,
                                         pairs shuffled within a shard; set .epoch before each pass

Storage per pair: images as uint8 (the query is a [0,1] stretched image and the crop a [0,1] render: quantisation step
1/255, below the thermal noise the synthesis adds), masks bit-packed, H_0to1 float64, scalars. Shards are
np.savez_compressed.
"""
from __future__ import annotations

import glob
import json
import math
import os
import shutil
import time

import numpy as np

SHARD = 1000
SCALARS = ("alt", "g_m", "g_query", "tile_m", "upsample")


def shard_name(k):
    return f"shard_{k:05d}.npz"


def encode(d):
    out = {}
    for s in ("0", "1"):
        img = np.clip(np.nan_to_num(d[f"img{s}"]), 0, 1)
        out[f"img{s}"] = np.round(img * 255).astype(np.uint8)
        m = np.asarray(d[f"mask{s}"], bool)
        out[f"mask{s}"] = np.packbits(m, axis=None)
        out[f"shape{s}"] = np.array(m.shape, np.int32)
    out["H"] = np.asarray(d["H_0to1"], np.float64)
    out["sc"] = np.array([float(d[k]) for k in SCALARS], np.float64)
    out["meta"] = np.array(json.dumps({"modality": d["modality"], "margin": d.get("margin_name"),
                                       "nadir": [d.get("nadir_lat"), d.get("nadir_lon")]}))
    return out


def decode(z, j):
    p = f"{j}_"
    d = {}
    for s in ("0", "1"):
        shp = tuple(int(x) for x in z[p + f"shape{s}"])
        d[f"img{s}"] = z[p + f"img{s}"].astype(np.float32) / 255.0
        d[f"mask{s}"] = np.unpackbits(z[p + f"mask{s}"], count=shp[0] * shp[1]).reshape(shp).astype(bool)
    d["H_0to1"] = z[p + "H"]
    for k, v in zip(SCALARS, z[p + "sc"]):
        d[k] = float(v)
    d.update(json.loads(str(z[p + "meta"])))
    return d


def quantise(d):
    """The sample as the bank returns it (images through uint8), for exact round-trip tests."""
    return {**d, "img0": np.round(np.clip(np.nan_to_num(d["img0"]), 0, 1) * 255).astype(np.float32) / 255.0,
            "img1": np.round(np.clip(np.nan_to_num(d["img1"]), 0, 1) * 255).astype(np.float32) / 255.0}


# ---- build ---------------------------------------------------------------------------------------------------------

_DS = {}


def _dataset(args):
    key = json.dumps(args, sort_keys=True, default=str)
    if key not in _DS:
        from . import sites, thermal
        kw = dict(args["sim_kw"])
        kw["translator"] = thermal.load_translator(kw.pop("translator_path", None))
        _DS.clear()
        _DS[key] = sites.SimDataset(args["sites_dir"], "train", epoch_len=args["n"], seed=args["seed"], **kw)
    return _DS[key]


def _single_thread():
    """One render process per core: stop OpenCV / BLAS / torch from each spawning a thread per core (32 processes x
    32 threads drove kratos to load ~690)."""
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    # GDAL's block cache defaults to 5 % of RAM *per process*: 32 render processes filled kratos's 123 GB and swapped
    os.environ["GDAL_CACHEMAX"] = os.environ.get("FRE_GDAL_CACHEMAX", "256")
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:  # noqa: BLE001
        pass


def _build_shard(job):
    _single_thread()
    k, args = job
    out = os.path.join(args["out_dir"], shard_name(k))
    if os.path.exists(out):
        return k, 0.0, "exists"
    ds = _dataset(args)
    ds.epoch = 0
    t = time.time()
    lo, hi = k * args["shard"], min(args["n"], (k + 1) * args["shard"])
    arrays, index = {}, []
    for j, i in enumerate(range(lo, hi)):
        d = ds[i]
        d["margin_name"] = next((n for n, c in _margins().items() if c == d.get("margin")), None)
        for key, v in encode(d).items():
            arrays[f"{j}_{key}"] = v
        index.append({"i": i, "h0": int(d["img0"].shape[0]), "w0": int(d["img0"].shape[1]),
                      "h1": int(d["img1"].shape[0]), "w1": int(d["img1"].shape[1]), "alt": float(d["alt"])})
    tmp = out + f".{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, n=np.array(len(index)), index=np.array(json.dumps(index)), **arrays)
    os.replace(tmp, out)
    if args.get("mirror"):
        os.makedirs(args["mirror"], exist_ok=True)
        mtmp = os.path.join(args["mirror"], shard_name(k) + ".tmp")
        shutil.copyfile(out, mtmp)
        os.replace(mtmp, os.path.join(args["mirror"], shard_name(k)))
    return k, time.time() - t, "built"


def _margins():
    from . import paths
    paths.setup()
    import margin_sweep as MS
    return MS.CONFIGS


def restore(mirror, out_dir, log=print):
    """Copy shards the mirror (Drive) has and the local dir lacks (or holds at a different size)."""
    if not mirror or not os.path.isdir(mirror):
        return 0
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    for src in sorted(glob.glob(os.path.join(mirror, "shard_*.npz"))):
        dst = os.path.join(out_dir, os.path.basename(src))
        if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src):
            shutil.copyfile(src, dst + ".tmp")
            os.replace(dst + ".tmp", dst)
            n += 1
    if n:
        log(f"bank: restored {n} shards from {mirror}")
    return n


def build(sites_dir, out_dir, n, sim_kw, seed=0, shard=SHARD, workers=None, mirror=None, part=(0, 1), log=print):
    """Render n training pairs into ceil(n / shard) shards with `workers` processes (default: all vCPUs).
    part (i, m): this machine renders only shards k with k % m == i, so m runtimes can share one bank (same seed and
    settings -> the same pairs as a single machine would render; every part mirrors into the same Drive folder)."""
    import multiprocessing as mp
    os.makedirs(out_dir, exist_ok=True)
    if mirror and os.path.realpath(mirror) == os.path.realpath(out_dir):
        mirror = None                        # the output dir is the mirror (e.g. a server's local "drive" root)
    restore(mirror, out_dir, log)
    cfg = {"sites_dir": os.path.abspath(sites_dir), "n": int(n), "seed": int(seed), "shard": int(shard),
           "sim_kw": sim_kw}
    cpath = os.path.join(out_dir, "bank.json")
    if os.path.exists(cpath):
        old = json.load(open(cpath))
        if {k: old.get(k) for k in cfg} != json.loads(json.dumps(cfg)):
            raise SystemExit(f"{cpath} was built with different settings {old}; use a new bank dir")
    json.dump(cfg, open(cpath, "w"), indent=1)
    if mirror:
        os.makedirs(mirror, exist_ok=True)
        shutil.copyfile(cpath, os.path.join(mirror, "bank.json"))
    K = int(math.ceil(n / shard))
    pi, pm = int(part[0]), int(part[1])
    have = lambda k: os.path.exists(os.path.join(out_dir, shard_name(k))) or bool(          # noqa: E731
        mirror and os.path.exists(os.path.join(mirror, shard_name(k))))
    todo = [k for k in range(K) if k % pm == pi and not have(k)]
    workers = int(workers or os.cpu_count() or 1)
    log(f"bank: {n} pairs in {K} shards of {shard}; part {pi}/{pm}: {len(todo)} to render on {workers} processes")
    if not todo:
        return
    args = {**cfg, "out_dir": out_dir, "mirror": mirror}
    t0, done = time.time(), 0
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"                   # inherited by the spawned render processes before numpy loads
    os.environ.setdefault("GDAL_CACHEMAX", os.environ.get("FRE_GDAL_CACHEMAX", "256"))   # MB per process
    ctx = mp.get_context("spawn")             # fresh interpreters: no CUDA / torch state inherited
    with ctx.Pool(workers, maxtasksperchild=8) as pool:
        for k, dt, st in pool.imap_unordered(_build_shard, [(k, args) for k in todo]):
            done += 1
            el = time.time() - t0
            rate = done * shard / el
            log(f"bank: shard {k} {st} in {dt:.0f} s; {done}/{len(todo)}, {rate:.1f} pairs/s, "
                f"eta {(len(todo) - done) * shard / max(rate, 1e-9) / 60:.0f} min")


def summary(out_dir):
    """Pair count, size percentiles and altitude coverage of a finished bank (reads only the shard indices)."""
    idx = []
    for p in sorted(glob.glob(os.path.join(out_dir, "shard_*.npz"))):
        with np.load(p) as z:
            idx += json.loads(str(z["index"]))
    if not idx:
        return {"pairs": 0}
    a0 = np.array([r["h0"] * r["w0"] for r in idx])
    a1 = np.array([r["h1"] * r["w1"] for r in idx])
    alt = np.array([r["alt"] for r in idx])
    return {"pairs": len(idx), "query_px_p5_50_95": np.percentile(a0, [5, 50, 95]).round().tolist(),
            "crop_px_p5_50_95": np.percentile(a1, [5, 50, 95]).round().tolist(),
            "mean_pair_px": float(a0.mean() + a1.mean()), "max_pair_px": float((a0 + a1).max()),
            "alt_p5_50_95": np.percentile(alt, [5, 50, 95]).round().tolist(), "share_ge_1200m": float((alt >= 1200).mean())}


# ---- read ----------------------------------------------------------------------------------------------------------

try:
    from torch.utils.data import IterableDataset as _IterableBase
except ImportError:                     # bank building does not need torch
    _IterableBase = object


class BankDataset(_IterableBase):
    """Iterable over every pair of a bank. Set `epoch` before each pass (the DataLoader is re-created per pass, so
    workers see it): shard order and within-shard order are a deterministic function of (seed, epoch). DataLoader
    workers take disjoint shards."""

    def __init__(self, bank_dir, seed=0):
        self.paths = sorted(glob.glob(os.path.join(bank_dir, "shard_*.npz")))
        if not self.paths:
            raise SystemExit(f"no shards in {bank_dir}: run `train.py bank` first")
        self.seed, self.epoch = seed, 0
        self.n_pairs = 0
        for p in self.paths:
            with np.load(p) as z:
                self.n_pairs += int(z["n"])

    def __len__(self):
        return self.n_pairs

    def __iter__(self):
        import torch.utils.data as tud
        wi = tud.get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        order = np.random.default_rng([self.seed, self.epoch]).permutation(len(self.paths))
        for k in order[wid::nw]:
            with np.load(self.paths[k]) as z:
                n = int(z["n"])
                for j in np.random.default_rng([self.seed, self.epoch, int(k)]).permutation(n):
                    yield decode(z, int(j))
