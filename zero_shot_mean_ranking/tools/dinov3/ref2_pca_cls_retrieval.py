"""Reference-only PCA of saved patch-concat descriptors, concatenated with CLS.

262144-D patch vector -> 1024-D PCA -> L2 normalize; concatenate with unit CLS
and L2 normalize again, yielding 2048-D descriptors. No whitening or CLS centring.
Reuses the original selected queries, map tiles, covering levels, radius and metrics.
Requires completed patch AND raw CLS caches in the same experiment output folder.
"""

import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import torch

import ref2_patch_retrieval as base


COMPONENTS = 1024


def load_completed(path, count, dim):
    stamp = path.with_suffix(".json")
    if not path.exists() or not stamp.exists():
        raise FileNotFoundError(f"Completed embedding cache missing: {path} / {stamp}. "
                                "Finish both patch_concat and raw CLS encoding first.")
    info = json.loads(stamp.read_text())
    arr = np.load(path, mmap_mode="r")
    if (arr.shape != (count, dim) or arr.dtype != np.float32
            or info.get("shape") != [count, dim] or not info.get("signature")):
        raise ValueError(f"Embedding cache shape/dtype/completion mismatch: {path}")
    return arr


def batches(arr, batch_size, device, label=None):
    last_print = time.perf_counter()
    for start in range(0, len(arr), batch_size):
        x = torch.from_numpy(np.array(arr[start:start + batch_size], copy=True)).to(device)
        if not torch.isfinite(x).all():
            raise ValueError(f"Non-finite patch descriptors at rows {start}..{start + len(x)}")
        yield start, x
        now = time.perf_counter()
        if label and (now - last_print >= 5 or start + len(x) == len(arr)):
            print(f"  {label}: {start + len(x)}/{len(arr)} reference tiles", flush=True)
            last_print = now


@torch.inference_mode()
def fit_pca(reference, n_components, device, batch_size=64, oversamples=16,
            power_iterations=1, seed=42):
    """Streaming randomized PCA: range of centred A, then eigendecompose B B^T.

    B = Q^T A; eigenvectors of B B^T recover right singular vectors without
    a D x D covariance matrix. Entire source descriptors stay disk-backed.
    Memory includes N x sketch_rank and several D x sketch_rank work arrays.
    """
    n, dim = reference.shape
    if not 0 < n_components <= min(n - 1, dim):
        raise ValueError(f"PCA({n_components}) requires at least {n_components + 1} reference tiles "
                         f"and {n_components} input dimensions; got {reference.shape}")
    rank = min(n_components + oversamples, n - 1, dim)
    print(f"Fitting randomized PCA on reference tiles ONLY: {n} x {dim} -> {n_components}; "
          f"sketch rank {rank}, power iterations {power_iterations}", flush=True)
    print(f"PCA workspace: each D x rank array is {dim * rank * 4 / 1e9:.2f} GB; "
          f"each N x rank array is {n * rank * 4 / 1e9:.2f} GB. Several arrays are needed.", flush=True)
    started = time.perf_counter()
    total = torch.zeros(dim, dtype=torch.float64, device=device)
    energy = torch.zeros((), dtype=torch.float64, device=device)
    for _, x in batches(reference, batch_size, device, "PCA mean"):
        total += x.sum(0, dtype=torch.float64)
        energy += x.square().sum(dtype=torch.float64)
    mean = (total / n).float()
    centered_energy = (energy - n * (total / n).square().sum()).clamp_min(0)
    del total, energy
    if not centered_energy.item() > 0:
        raise ValueError("Reference patch descriptors have zero centred variance")
    generator = torch.Generator(device=device).manual_seed(seed)
    omega = torch.randn(dim, rank, generator=generator, device=device, dtype=torch.float32)
    y = torch.empty(n, rank, dtype=torch.float32, device=device)
    for start, x in batches(reference, batch_size, device, "PCA range"):
        y[start:start + len(x)] = (x - mean) @ omega
    del omega
    q = torch.linalg.qr(y, mode="reduced").Q
    del y
    print(f"  PCA range pass complete ({time.perf_counter() - started:.1f}s)", flush=True)
    for iteration in range(power_iterations):
        z = torch.zeros(dim, rank, dtype=torch.float32, device=device)
        for start, x in batches(reference, batch_size, device, f"PCA power {iteration + 1} transpose"):
            z.addmm_((x - mean).T, q[start:start + len(x)])
        del q
        # Orthonormalize between multiplications to stabilize the power iteration.
        z = torch.linalg.qr(z, mode="reduced").Q
        y = torch.empty(n, rank, dtype=torch.float32, device=device)
        for start, x in batches(reference, batch_size, device, f"PCA power {iteration + 1} forward"):
            y[start:start + len(x)] = (x - mean) @ z
        del z
        q = torch.linalg.qr(y, mode="reduced").Q
        del y
        print(f"  PCA power iteration {iteration + 1}/{power_iterations} complete "
              f"({time.perf_counter() - started:.1f}s)", flush=True)
    b = torch.zeros(rank, dim, dtype=torch.float32, device=device)
    for start, x in batches(reference, batch_size, device, "PCA reference projection"):
        b.addmm_(q[start:start + len(x)].T, x - mean)
    del q
    # Use float64 for the small Gram matrix/eigensystem for improved stability.
    gram = torch.zeros(rank, rank, dtype=torch.float64, device=device)
    for start in range(0, dim, 8192):
        block = b[:, start:start + 8192].double()
        gram.addmm_(block, block.T)
    values, vectors = torch.linalg.eigh(gram)
    values = values[-n_components:].flip(0)
    vectors = vectors[:, -n_components:].flip(1).float()
    if not (values > 0).all():
        raise ValueError("Reference bank has insufficient nonzero PCA directions")
    components = (vectors.T @ b) / values.sqrt().float()[:, None]
    del b
    explained = float(values.sum().item() / centered_energy.item())
    print(f"PCA complete in {time.perf_counter() - started:.1f}s; "
          f"estimated retained reference variance: {explained:.4%}", flush=True)
    return mean, components, explained


def fuse_blocks(projected, cls):
    """Equal-weight unit PCA and CLS blocks, followed by final normalization."""
    if projected.shape != cls.shape:
        raise ValueError(f"PCA and CLS block shapes must match: {projected.shape} vs {cls.shape}")
    if (not torch.isfinite(projected).all() or not torch.isfinite(cls).all()
            or (projected.norm(dim=1) <= 1e-12).any() or (cls.norm(dim=1) <= 1e-12).any()):
        raise ValueError("Non-finite or zero PCA/CLS block; equal-weight fusion is undefined")
    p = torch.nn.functional.normalize(projected, dim=1)
    c = torch.nn.functional.normalize(cls, dim=1)
    return torch.nn.functional.normalize(torch.cat((p, c), dim=1), dim=1)


@torch.inference_mode()
def project_fuse(patches, cls, mean, components, path, signature, batch_size, device):
    if len(patches) != len(cls) or components.shape[0] != cls.shape[1]:
        raise ValueError("Patch/CLS cache alignment or PCA component count mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = path.with_suffix(".json")
    if stamp.exists():
        stamp.unlink()
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                   shape=(len(patches), 2 * components.shape[0]))
    last_print = time.perf_counter()
    for start, x in batches(patches, batch_size, device):
        projected = (x - mean) @ components.T
        c = torch.from_numpy(np.array(cls[start:start + len(x)], copy=True)).to(device)
        arr[start:start + len(x)] = fuse_blocks(projected, c).cpu().numpy()
        now = time.perf_counter()
        if now - last_print >= 5 or start + len(x) == len(patches):
            print(f"  PCA + CLS {path.stem}: {start + len(x)}/{len(patches)}", flush=True)
            last_print = now
    arr.flush()
    base.write_json(stamp, {"signature": signature, "shape": list(arr.shape), "dtype": "float32"})
    return arr


def derived_cache(path, count, dim, signature):
    stamp = path.with_suffix(".json")
    if not path.exists() or not stamp.exists():
        return None
    info = json.loads(stamp.read_text())
    if info.get("signature") != signature:
        return None
    return load_completed(path, count, dim)


def build_fused(args, n_queries, n_tiles):
    root = args.output / "embeddings" / base.MODEL_KEY
    sources = [root / "queries.npy", root / "tiles.npy",
               root / "cls/queries.npy", root / "cls/tiles.npy"]
    arrays = [load_completed(p, count, dim) for p, count, dim in zip(
        sources, [n_queries, n_tiles, n_queries, n_tiles], [base.DIM, base.DIM, COMPONENTS, COMPONENTS])]
    pq, pt, cq, ct = arrays
    settings = {"recipe": "reference_randomized_pca_unit_blocks_cls_v1", "pca_components": COMPONENTS,
                "fit_scope": "all_reference_tiles_all_gsds", "whiten": False,
                "oversamples": args.pca_oversamples, "power_iterations": args.pca_power_iterations,
                "seed": args.seed, "device_type": torch.device(args.device).type,
                "torch_version": str(torch.__version__),
                "inputs": [base.identity(p) for src in sources for p in (src, src.with_suffix('.json'))],
                "selection": base.identity(args.output / "selected_frames.csv"),
                "tile_table": base.identity(args.output / "tiles.csv")}
    signature = base.digest(settings)
    folder = root / "pca_patch_cls"
    folder.mkdir(parents=True, exist_ok=True)
    queries = derived_cache(folder / "queries.npy", n_queries, 2 * COMPONENTS, signature)
    tiles = derived_cache(folder / "tiles.npy", n_tiles, 2 * COMPONENTS, signature)
    if queries is not None and tiles is not None:
        print("Reusing completed PCA + CLS descriptors", flush=True)
        return queries, tiles
    if args.score_only:
        raise ValueError("Matching PCA + CLS caches are incomplete; omit --score-only to fit/project first")
    needed = (base.DIM * COMPONENTS + base.DIM + (n_queries + n_tiles) * 2 * COMPONENTS) * 4
    if shutil.disk_usage(folder).free < needed:
        raise OSError(f"Allow at least {needed / 1e9:.2f} GB free for PCA model and fused descriptors")
    model_stamp = folder / "pca.json"
    mean_path, components_path = folder / "pca_mean.npy", folder / "pca_components.npy"
    valid_model = (model_stamp.exists() and mean_path.exists() and components_path.exists()
                   and json.loads(model_stamp.read_text()).get("signature") == signature)
    device = torch.device(args.device)
    if valid_model:
        mean = torch.from_numpy(np.load(mean_path)).to(device)
        components = torch.from_numpy(np.load(components_path)).to(device)
        if mean.shape != (base.DIM,) or components.shape != (COMPONENTS, base.DIM):
            raise ValueError("Saved PCA model has unexpected dimensions")
        print("Reusing saved PCA transform", flush=True)
    else:
        if model_stamp.exists():
            model_stamp.unlink()
        mean, components, explained = fit_pca(pt, COMPONENTS, device, args.pca_batch_size,
                                             args.pca_oversamples, args.pca_power_iterations, args.seed)
        np.save(mean_path, mean.cpu().numpy())
        np.save(components_path, components.cpu().numpy())
        base.write_json(model_stamp, {**settings, "signature": signature,
                                     "estimated_explained_variance_ratio": explained})
    if queries is None:
        queries = project_fuse(pq, cq, mean, components, folder / "queries.npy", signature,
                               args.pca_batch_size, device)
    if tiles is None:
        tiles = project_fuse(pt, ct, mean, components, folder / "tiles.npy", signature,
                             args.pca_batch_size, device)
    return queries, tiles


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("artifacts/ref2-dinov3-l16-patch-concat-top450"),
                    help="Existing experiment folder holding both patch and raw CLS caches")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pca-batch-size", type=int, default=64)
    ap.add_argument("--pca-oversamples", type=int, default=16)
    ap.add_argument("--pca-power-iterations", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tile-chunk", type=int, default=1024)
    ap.add_argument("--query-chunk", type=int, default=450)
    ap.add_argument("--score-only", action="store_true", help="Require completed fused caches; no PCA fitting/projection")
    ap.add_argument("--prepare-only", action="store_true", help="Fit PCA and build fused caches, then stop before scoring")
    args = ap.parse_args()
    if min(args.pca_batch_size, args.tile_chunk, args.query_chunk) < 1:
        ap.error("Batch/chunk sizes must be positive")
    if min(args.pca_oversamples, args.pca_power_iterations) < 0:
        ap.error("PCA oversamples/power iterations cannot be negative")
    if args.score_only and args.prepare_only:
        ap.error("Use either --score-only or --prepare-only")
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            ap.error("CUDA unavailable; run in your CUDA environment or pass --device cpu")
        torch.backends.cuda.matmul.allow_tf32 = False
    args.embedding, args.variant = "pca_patch_cls", "raw"
    rows = pd.read_csv(args.output / "selected_frames.csv")
    if not 1 <= len(rows) <= 450 or rows.filename.duplicated().any():
        ap.error("Cached query selection must contain 1..450 unique frames")
    tiles = pd.read_csv(args.output / "tiles.csv")
    queries, tile_emb = build_fused(args, len(rows), len(tiles))
    if args.prepare_only:
        return
    # Leave model/large PCA work arrays behind before the much smaller retrieval step.
    if device.type == "cuda":
        torch.cuda.empty_cache()
    import ir_eo_tile_retrieval as old
    settings = json.loads((args.output / "experiment.json").read_text())
    levels = sorted(json.loads((args.output / "levels.json").read_text())["gsd_m"])
    metas = [json.loads((args.output / "queries" / Path(f).stem / "metadata.json").read_text())
             for f in rows.filename]
    frames = base.geometry(rows, metas, tiles, levels, settings["radius_km"], old)
    base.run_cover_scoring(queries, tile_emb, tiles, frames, levels, args, old)


if __name__ == "__main__":
    main()
