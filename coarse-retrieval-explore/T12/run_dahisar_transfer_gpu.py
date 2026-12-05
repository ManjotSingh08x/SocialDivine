#!/usr/bin/env python3
"""Multi-GPU Dahisar transferability evaluation runner for T9/T11/T12 (+ kernel arms).

Sandboxed strictly inside coarse-retrieval-explore/T12/ (zero edits to submission/).
Enforces:
  - Single-thread BLAS/OMP/MKL/NUMEXPR/VECLIB/GDAL + cv2/torch caps before numerical imports
    and inside every `spawn` GPU worker.
  - Strict anti-leakage gate: `--split-name test400` refuses to run without a SHA-256-verified
    frozen `--manifest` JSON.
  - 100% uncapped evaluation policy in every worker (`DEADLINE_S=1e9`, `HARD_DEADLINE_S=1e9`,
    `RERANK_BUDGET_S=1e9`, `T_OPS_BUDGET=False`, `T_FAST_TIER=None`).
  - Non-mutating weight/query-mean overrides (`--disk-weights`, `--lg-weights`, `--query-mean`)
    for fine-only, coarse-only, and checkpoint-sweep ablations.
  - Atomic, resumable per-arm JSONL (`<out_dir>/<tag>_<arm>_frames.jsonl`) and complete
    summary JSON (`<out_dir>/<tag>_summary.json`) with stagewise funnel, fine breakdown,
    altitude slices, 12-stage GPU timings, and paired kernel regression parity.
"""
from __future__ import annotations

import os

for _ev in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "GDAL_NUM_THREADS",
):
    os.environ[_ev] = "1"

import argparse
import csv
import datetime
import hashlib
import json
import math
import multiprocessing as mp
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

cv2.setNumThreads(1)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

T12_DIR = Path(__file__).resolve().parent
REPO_ROOT = T12_DIR.parents[1]
DEFAULT_CODE_DIR = REPO_ROOT / "submission" / "code"

BANDS_4 = ("0-300 m", "300-1000 m", "1000-2000 m", ">=2000 m")
ALT_SLICE_KEYS = ("all", "<300 m", ">=300 m", ">=250 m")
FUNNEL_KS = (1, 4, 16, 24, 28, 128)
DSMAC_PEAK_KS = (1, 4, 16)
ALL_KERNEL_NAMES = ("retrieval", "dsmac_peaks", "dsmac_grad", "render")
KERNEL_PAIRS = (("T9", "T9+"), ("T11", "T11+"), ("T12", "T12+"))

STAGE_KEYS_12 = (
    "prepare",
    "caevl_encode",
    "caevl_search_nms",
    "flatfield",
    "dsmac_render",
    "dsmac_grad_fft",
    "dsmac_peaks",
    "rerank",
    "t_fine_base",
    "b6_stage2e",
    "b7_patch_polish",
    "total",
)

SUPPORTED_ARMS = (
    "T9", "T9+", "T11", "T11+", "T12", "T12+",
    "C0", "C1", "C2_k3", "C2_k5", "C2_k6", "C2_k9", "C2_k15",
    "C3", "C4", "C5", "C6", "C7",
)

GT_META_KEYS = frozenset({"lat_gtruth", "lon_gtruth", "lat_gt", "lon_gt", "alt_gtruth"})
HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


# ---------------------------------------------------------------------------
# JSON / Atomic Checkpoint I/O & Hashing Helpers
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_clean(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.ndarray):
        return [_json_clean(x) for x in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(x) for x in obj]
    return str(obj)


def _canonical_sha256(payload: Any) -> str:
    raw = json.dumps(_json_clean(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_json_clean(obj), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_jsonl_atomic(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(_json_clean(r), allow_nan=False) + "\n")
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _tag_prefix(tag: str) -> str:
    t = str(tag or "").strip()
    return f"{t}_" if t else ""


# ---------------------------------------------------------------------------
# Strict Anti-Leakage Manifest Verification & Metadata Loader
# ---------------------------------------------------------------------------

def _alt_band_4(alt_m: float) -> str:
    if alt_m < 300.0:
        return "0-300 m"
    if alt_m < 1000.0:
        return "300-1000 m"
    if alt_m < 2000.0:
        return "1000-2000 m"
    return ">=2000 m"


def load_metadata_items(
    metadata_csv: Path,
    images_dir: Path,
    split_name: str,
    *,
    verify_images: bool = True,
) -> List[Dict[str, Any]]:
    """Load split metadata CSV, verify required columns & uniqueness, and strip GT keys from model meta."""
    if not metadata_csv.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_csv}")

    items: List[Dict[str, Any]] = []
    seen_fns: set[str] = set()
    with metadata_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Metadata CSV has no header: {metadata_csv}")
        cols = set(reader.fieldnames)
        for req in ("filename", "lat_sc", "lon_sc", "alt"):
            if req not in cols:
                raise ValueError(f"Metadata CSV missing required column {req!r}: {metadata_csv}")
        if not (("lat_gtruth" in cols and "lon_gtruth" in cols) or ("lat_gt" in cols and "lon_gt" in cols)):
            raise ValueError(f"Metadata CSV missing ground-truth columns (lat_gtruth/lon_gtruth): {metadata_csv}")

        for idx, row in enumerate(reader):
            fn = str(row["filename"]).strip()
            if not fn:
                raise ValueError(f"Empty filename at row {idx} in {metadata_csv}")
            if fn in seen_fns:
                raise ValueError(f"Duplicate filename {fn!r} in {metadata_csv}")
            seen_fns.add(fn)

            lat_gt = float(row["lat_gtruth"] if row.get("lat_gtruth") not in (None, "") else row["lat_gt"])
            lon_gt = float(row["lon_gtruth"] if row.get("lon_gtruth") not in (None, "") else row["lon_gt"])
            lat_sc = float(row["lat_sc"])
            lon_sc = float(row["lon_sc"])
            alt_m = float(row["alt"])
            raw_fx = row.get("cam_fx", "")
            cam_fx = float(raw_fx) if raw_fx not in (None, "") else 202.4

            img_path = images_dir / fn
            if verify_images and not img_path.is_file():
                raise FileNotFoundError(f"Missing thermal image for {fn}: {img_path}")

            meta_clean = {k: v for k, v in row.items() if k not in GT_META_KEYS}
            items.append({
                "frame_idx": idx,
                "split": split_name,
                "filename": fn,
                "img_path": str(img_path),
                "lat_gt": lat_gt,
                "lon_gt": lon_gt,
                "lat_sc": lat_sc,
                "lon_sc": lon_sc,
                "alt_m": alt_m,
                "cam_fx": cam_fx,
                "band4": _alt_band_4(alt_m),
                "meta": meta_clean,
            })

    if not items:
        raise ValueError(f"Metadata CSV contains 0 rows: {metadata_csv}")
    return items


def verify_frozen_manifest(
    manifest_path: Optional[Path],
    metadata_csv: Path,
    split_name: str,
    n_items: int,
) -> Dict[str, Any]:
    """Verify frozen SHA-256 manifest; REQUIRED and fail-closed whenever `split_name == 'test400'`."""
    actual_meta_sha = _sha256_file(metadata_csv)
    if split_name == "test400" and manifest_path is None:
        raise RuntimeError(
            "REFUSED: `--split-name test400` requires a frozen SHA-256 `--manifest` JSON "
            "(strict anti-leakage gate)."
        )
    if manifest_path is None:
        return {
            "required": False,
            "verified": False,
            "path": None,
            "manifest_file_sha256": None,
            "recorded_sha256": None,
            "metadata_sha256": actual_meta_sha,
            "checks_passed": [],
        }

    if not manifest_path.is_file():
        raise FileNotFoundError(f"REFUSED: Frozen manifest not found: {manifest_path}")

    raw_text = manifest_path.read_text(encoding="utf-8")
    m = json.loads(raw_text)
    if not isinstance(m, dict):
        raise ValueError(f"REFUSED: Manifest must be a JSON object: {manifest_path}")

    manifest_file_sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    checks_passed: List[str] = []

    if "zero_overlap_verified" in m and m["zero_overlap_verified"] is not True:
        raise ValueError(f"REFUSED: Manifest zero_overlap_verified is not True: {manifest_path}")

    # 1. Split-level metadata SHA-256 & frame count (matches prepare_dahisar_split.py split_manifest.json)
    split_entry = m.get(split_name) if isinstance(m.get(split_name), dict) else None
    rec_meta_sha = (
        (split_entry or {}).get("metadata_sha256")
        or m.get(f"{split_name}_metadata_sha256")
        or m.get("metadata_sha256")
    )
    if rec_meta_sha is not None:
        if str(rec_meta_sha).lower() != actual_meta_sha.lower():
            raise ValueError(
                f"REFUSED: Manifest {split_name} metadata_sha256 mismatch at {manifest_path}: "
                f"recorded={rec_meta_sha} != actual={actual_meta_sha}"
            )
        checks_passed.append(f"{split_name}.metadata_sha256")

    if split_entry is not None and "n_frames" in split_entry:
        exp_n = int(split_entry["n_frames"])
        if exp_n != int(n_items):
            raise ValueError(
                f"REFUSED: Manifest {split_name}.n_frames={exp_n} != loaded metadata rows ({n_items})"
            )
        checks_passed.append(f"{split_name}.n_frames")

    if split_entry is not None and split_entry.get("frames_sha256"):
        ftxt = Path(split_entry["frames_txt"]) if split_entry.get("frames_txt") else (metadata_csv.parent / f"{split_name}.txt")
        if not ftxt.is_file():
            alt_ftxt = metadata_csv.parent / f"{split_name}.txt"
            if alt_ftxt.is_file():
                ftxt = alt_ftxt
        if ftxt.is_file():
            act_fsha = _sha256_file(ftxt)
            if act_fsha.lower() != str(split_entry["frames_sha256"]).lower():
                raise ValueError(
                    f"REFUSED: Manifest {split_name}.frames_sha256 mismatch: "
                    f"recorded={split_entry['frames_sha256']} != actual={act_fsha}"
                )
            checks_passed.append(f"{split_name}.frames_sha256")

    # 2. Canonical self-hash (`sha256` or `manifest_sha256`)
    recorded_self_sha = m.get("sha256") or m.get("manifest_sha256")
    if recorded_self_sha is not None:
        rec_s = str(recorded_self_sha).lower()
        candidates: List[str] = []
        if all(k in m for k in ("base_tier", "selected_config", "ladder_configs")):
            p3 = {
                "base_tier": m["base_tier"],
                "selected_config": m["selected_config"],
                "ladder_configs": m["ladder_configs"],
            }
            candidates.append(_canonical_sha256(p3))
            candidates.append(hashlib.sha256(json.dumps(p3, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest())
        if isinstance(m.get("payload"), dict):
            candidates.append(_canonical_sha256(m["payload"]))
        stripped = {k: v for k, v in m.items() if k not in ("sha256", "manifest_sha256")}
        candidates.append(_canonical_sha256(stripped))
        candidates.append(hashlib.sha256(json.dumps(stripped, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest())
        if rec_s not in {c.lower() for c in candidates}:
            raise ValueError(
                f"REFUSED: Frozen manifest self-SHA-256 mismatch at {manifest_path}: recorded={recorded_self_sha}"
            )
        checks_passed.append("manifest_self_sha256")

    # 3. Referenced split_manifest_sha256 (for wrapper freeze manifests pointing to split_manifest.json)
    if m.get("split_manifest_sha256"):
        sm_ref = m.get("split_manifest_path") or m.get("split_manifest")
        if sm_ref:
            sm_p = Path(str(sm_ref))
            if not sm_p.is_absolute():
                sm_p = (manifest_path.parent / sm_p).resolve()
            if not sm_p.is_file():
                raise FileNotFoundError(f"REFUSED: Referenced split_manifest not found: {sm_p}")
            act_sm = _sha256_file(sm_p)
            if act_sm.lower() != str(m["split_manifest_sha256"]).lower():
                raise ValueError(
                    f"REFUSED: split_manifest_sha256 mismatch: recorded={m['split_manifest_sha256']} != actual={act_sm}"
                )
            checks_passed.append("split_manifest_sha256")

    # 4. Optional file checksum map (`checksums` / `files`)
    for map_key in ("checksums", "files"):
        cmap = m.get(map_key)
        if isinstance(cmap, dict):
            for k_path, exp_sha in cmap.items():
                if not isinstance(exp_sha, str) or not HEX64_RE.match(exp_sha):
                    continue
                fp = Path(k_path)
                if not fp.is_absolute():
                    fp_rel = manifest_path.parent / fp
                    if fp_rel.is_file():
                        fp = fp_rel
                if fp.is_file():
                    act_sha = _sha256_file(fp)
                    if act_sha.lower() != exp_sha.lower():
                        raise ValueError(
                            f"REFUSED: Manifest {map_key}[{k_path!r}] SHA-256 mismatch: "
                            f"recorded={exp_sha} != actual={act_sha}"
                        )
                    checks_passed.append(f"{map_key}:{fp.name}")

    if split_name == "test400" and not checks_passed:
        raise ValueError(
            f"REFUSED: Frozen manifest {manifest_path} contains no verifiable SHA-256 checksums for test400!"
        )

    return {
        "required": split_name == "test400",
        "verified": bool(checks_passed),
        "path": str(manifest_path),
        "manifest_file_sha256": manifest_file_sha,
        "recorded_sha256": recorded_self_sha or rec_meta_sha or manifest_file_sha,
        "metadata_sha256": actual_meta_sha,
        "checks_passed": checks_passed,
    }


# ---------------------------------------------------------------------------
# Scoring, Geometry & Statistics Helpers
# ---------------------------------------------------------------------------

def _geodesic_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (
        math.sin((p2 - p1) / 2.0) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2.0) ** 2
    )
    return 2.0 * 6371008.8 * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def _sigma_m(alt_m: float, cam_fx: float) -> float:
    return math.hypot(8.0, 3.0 * max(float(alt_m), 100.0) / max(float(cam_fx), 1.0))


def _score_err(err_m: float, alt_m: float, cam_fx: float) -> Tuple[float, int, bool]:
    """Official competition scoring rule (+10 / +6 / +3 / 0 / -20)."""
    sig = _sigma_m(alt_m, cam_fx)
    es = float(err_m) / sig
    if es <= 1.0:
        return sig, 10, False
    if es <= 2.0:
        return sig, 6, False
    if es <= 4.0:
        return sig, 3, False
    if es <= 8.0:
        return sig, 0, False
    return sig, -20, True


def _hit_rank(
    cands: Sequence[Sequence[float]],
    fp_gt_lat: float,
    fp_gt_lon: float,
    cover_r_m: float,
) -> Optional[int]:
    """1-based rank of first candidate whose centre lies within cover_r_m = 0.5 * tile_m * sqrt(2)."""
    for rk, c in enumerate(cands, 1):
        if _geodesic_m(float(c[0]), float(c[1]), fp_gt_lat, fp_gt_lon) <= cover_r_m:
            return rk
    return None


def _stat5(vals: Sequence[float]) -> Dict[str, Optional[float]]:
    """Return mean, med, p90, p95, max timing stats (seconds)."""
    arr = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not arr:
        return {"mean": None, "med": None, "p90": None, "p95": None, "max": None}
    a = np.asarray(arr, dtype=np.float64)
    return {
        "mean": round(float(np.mean(a)), 5),
        "med": round(float(np.median(a)), 5),
        "p90": round(float(np.percentile(a, 90)), 5),
        "p95": round(float(np.percentile(a, 95)), 5),
        "max": round(float(np.max(a)), 5),
    }


def _ensure_sys_paths(code_dir: Path) -> None:
    for p in (str(T12_DIR), str(code_dir.resolve())):
        if p not in sys.path:
            sys.path.insert(0, p)


# ---------------------------------------------------------------------------
# Spawned GPU Worker: Uncapped Policy + Non-Mutating Overrides + Instrumentation
# ---------------------------------------------------------------------------

def _setup_worker_env(gpu_id: int, wcfg: Dict[str, Any]):
    """Bind spawned worker to `gpu_id`, enforce 1-thread caps, and lock uncapped policy."""
    for ev in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "GDAL_NUM_THREADS",
    ):
        os.environ[ev] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["SD_MAP"] = str(wcfg["map_dir"])
    os.environ["SD_MODELS"] = str(wcfg["models_dir"])
    os.environ["SD_PREPROCESS"] = str(wcfg["store_dir"])
    cv2.setNumThreads(1)

    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    _ensure_sys_paths(Path(wcfg["code_dir"]))
    from sd import blas as sd_blas
    from sd import settings as sd_settings

    sd_blas.set_threads(1)

    models_dir = str(wcfg["models_dir"])
    store_dir = str(wcfg["store_dir"])
    sd_settings.MAP_DIR = str(wcfg["map_dir"])
    sd_settings.MODELS_DIR = models_dir
    sd_settings.PREPROCESS_DIR = store_dir
    sd_settings.CAEVL_WEIGHTS = os.path.join(models_dir, "caevl", "caevl.pt")
    sd_settings.MIXVPR_WEIGHTS = os.path.join(models_dir, "mixvpr", "mixvpr_all_scenes_vicregl.pt")
    sd_settings.DISK_LG_WEIGHTS = os.path.join(models_dir, "disklg", "epipolar-save.pth")
    sd_settings.DISK_LG_CKPT = os.path.join(models_dir, "disklg", "lg_disk_epipolar_v1_p67.pt")
    sd_settings.PNP_DEM = os.path.join(models_dir, "dem", "Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif")

    # Auto-detect retrieval encoder recorded in store index.json (default 'caevl')
    enc_name = "caevl"
    idx_json = Path(store_dir) / "index.json"
    if idx_json.is_file():
        try:
            idx_doc = json.loads(idx_json.read_text(encoding="utf-8"))
            enc_name = str((idx_doc.get("settings") or {}).get("RETRIEVAL_ENCODER") or "caevl")
        except Exception:
            enc_name = "caevl"
    sd_settings.RETRIEVAL_ENCODER = enc_name
    sd_settings.FINE_SCHEDULE = "t11"
    sd_settings.DINO_COMPILE = False
    sd_settings.MAP_PAGECACHE_DROP = False
    sd_settings.DIAG = False
    sd_settings.RERANK_WORKERS = 2
    sd_settings.RERANK_RENDER_THREADS = 2
    sd_settings.TOP_K = int(wcfg["top_k"])
    sd_settings.RERANK_N = int(wcfg["pool"])

    # 100% uncapped evaluation policy (ALWAYS enforced)
    sd_settings.DEADLINE_S = 1e9
    sd_settings.HARD_DEADLINE_S = 1e9
    sd_settings.RERANK_BUDGET_S = 1e9
    sd_settings.T_OPS_BUDGET = False
    sd_settings.T_FAST_TIER = None
    return sd_settings, torch


def _build_localiser_with_overrides(sd_settings, torch, wcfg: Dict[str, Any]):
    """Construct Localiser cleanly with optional non-mutating query_mean / DISK / LightGlue overrides."""
    from sd import centring as sd_centring
    from sd.localise import Localiser

    store_dir = str(wcfg["store_dir"])
    map_dir = str(wcfg["map_dir"])
    qm_override = wcfg.get("query_mean")
    disk_override = wcfg.get("disk_weights")
    lg_override = wcfg.get("lg_weights")
    coarse_only = bool(wcfg.get("coarse_only", False))

    orig_qmp = sd_centring.query_mean_path
    if qm_override:
        sd_centring.query_mean_path = lambda encoder=None, preprocess_dir=None: str(qm_override)
    try:
        loc = Localiser(store_dir, map_dir, device="cuda")
    finally:
        sd_centring.query_mean_path = orig_qmp

    if not coarse_only and (disk_override or lg_override):
        from sd.disklg import DiskLG
        from sd.models import pick_device, warmup

        art_disk = os.path.join(store_dir, "models", "disk.pt")
        eff_disk = (
            str(disk_override)
            if disk_override
            else (art_disk if os.path.isfile(art_disk) else sd_settings.DISK_LG_WEIGHTS)
        )
        art_lg = os.path.join(store_dir, "models", "lg_disk.pt")
        eff_lg = (
            str(lg_override)
            if lg_override
            else (
                art_lg
                if os.path.isfile(art_lg)
                else os.path.join(sd_settings.MODELS_DIR, "disklg", sd_settings.T_TIER_CKPT[sd_settings.FINE_SCHEDULE])
            )
        )
        if loc.matcher2 is not None:
            del loc.matcher2
            loc.matcher2 = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        loc.matcher2 = DiskLG(
            eff_disk,
            eff_lg,
            device=str(pick_device("cuda")),
            max_kp=sd_settings.DISK_LG_MAX_KP,
            impl=sd_settings.DISK_LG_IMPL,
            fp16=sd_settings.DISK_LG_FP16,
            load_adaptive=False,
        )
        warmup(loc.encoder, loc.matcher2, log=lambda *a, **kw: None)

    return loc


def _worker_eval_arm(args: Tuple[int, int, List[Dict[str, Any]], Dict[str, Any]]) -> List[Dict[str, Any]]:
    wid, gpu_id, shard, wcfg = args
    sd_settings, torch = _setup_worker_env(gpu_id, wcfg)

    from sd import dsmac as sd_dsmac
    from sd import geo as sd_geo
    from sd import kernels as sd_kernels
    from sd import query as sd_query
    from sd import ttiers
    from sd.localise import nms_topk
    import t12_blocks as t12

    arm_name = str(wcfg["arm_name"])
    cfg_t12 = dict(wcfg["cfg_t12"])
    pool = int(wcfg["pool"])
    top_k = int(wcfg["top_k"])
    coarse_only = bool(wcfg["coarse_only"])
    require_kernels = bool(wcfg["require_kernels"])
    tag = str(wcfg["tag"])
    base_tier = str(cfg_t12.get("base_tier", "t11"))
    use_kernels = bool(cfg_t12.get("use_kernels", False))

    kstat = t12.set_kernel_mode(use_kernels)
    if require_kernels and use_kernels:
        missing = [
            kn for kn in ALL_KERNEL_NAMES
            if not bool(kstat.get(f"{kn}_active", False)) or not sd_kernels.enabled(kn)
        ]
        if not kstat.get("loaded") or missing:
            raise RuntimeError(
                f"--require-kernels ABORT for arm {arm_name} on GPU {gpu_id}: "
                f"missing/inactive kernels={missing}, kstat={kstat}"
            )

    loc = _build_localiser_with_overrides(sd_settings, torch, wcfg)
    if require_kernels and use_kernels and not hasattr(loc.maps, "render_gpu"):
        raise RuntimeError(
            f"--require-kernels ABORT for arm {arm_name} on GPU {gpu_id}: MapSet lacks render_gpu()"
        )

    rows: List[Dict[str, Any]] = []
    t_worker0 = time.perf_counter()

    for fi, item in enumerate(shard):
        lat_sc, lon_sc = float(item["lat_sc"]), float(item["lon_sc"])
        lat_gt, lon_gt = float(item["lat_gt"]), float(item["lon_gt"])
        alt_raw = float(item["alt_m"])
        cam_fx = float(item["cam_fx"])
        dem, dem_active, dem_reason = loc._t_dem_for(lat_sc, lon_sc)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t_frame0 = time.perf_counter()

        # Stage 1: prepare (+ optional B4 flyable-ground median-DEM AGL correction)
        t_prep0 = time.perf_counter()
        meta_raw = dict(item["meta"])
        meta_raw["lat_sc"] = str(lat_sc)
        meta_raw["lon_sc"] = str(lon_sc)
        meta_eff = meta_raw
        takeoff_eff: Optional[float] = None
        b4_raw: Dict[str, Any] = {"b4_active": False, "reason": "disabled", "datum_diff_m": None}
        if cfg_t12.get("b4_flyable_dem", False):
            meta_b4, to_b4, b4_raw = t12.apply_b4_flyable_dem_agl(
                meta_raw, dem, lat_sc, lon_sc,
                deadband_m=float(cfg_t12.get("b4_deadband_m", 40.0)),
            )
            if b4_raw.get("b4_active"):
                meta_eff = meta_b4
                takeoff_eff = to_b4
        b4_info: Dict[str, Any] = {
            "b4_active": bool(b4_raw.get("b4_active", False)),
            "reason": b4_raw.get("reason"),
            "datum_diff_m": b4_raw.get("datum_diff_m"),
        }
        if "agl_eff_m" in b4_raw:
            b4_info["agl_eff_m"] = b4_raw["agl_eff_m"]
        if "delta_alt_m" in b4_raw:
            b4_info["delta_alt_m"] = b4_raw["delta_alt_m"]

        q_eff = sd_query.prepare(meta_eff, item["img_path"])
        t_prepare = time.perf_counter() - t_prep0

        # Re-assert kernel mode for this arm before coarse execution
        kstat = t12.set_kernel_mode(use_kernels)

        # Stages 2-3: CAEVL encode + search/NMS (top-pool)
        g = min(loc.levels, key=lambda L: abs(math.log(q_eff["preview_gsd"] / L)))
        lats, lons, toks = loc.by_level[g]
        tile_m = float(sd_settings.TILE_PX * g)
        cover_r_m = 0.5 * tile_m * math.sqrt(2.0)
        ce, cn = q_eff["centre_offset_m"]
        fp_gt_lat, fp_gt_lon = sd_geo.local_to_latlon(ce, cn, lat_gt, lon_gt)
        fp_gt_lat_f, fp_gt_lon_f = float(fp_gt_lat), float(fp_gt_lon)

        e, n = sd_geo.approx_offsets_m(lats, lons, lat_sc, lon_sc)
        radius = sd_settings.SEARCH_RADIUS_M + sd_settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + tile_m * 0.5
        near = np.flatnonzero(e * e + n * n <= radius * radius)

        cands_caevl: List[Tuple[float, float, float]] = []
        scores = np.zeros(0, dtype=np.float32)
        used_ret_kernel = False
        t_caevl_encode = 0.0
        t_caevl_search_nms = 0.0

        if near.size > 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_e0 = time.perf_counter()
            qt = loc.query_descriptor(q_eff["preview"], q_eff["preview_valid"])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_caevl_encode = time.perf_counter() - t_e0

            t_s0 = time.perf_counter()
            if kstat.get("retrieval_active"):
                try:
                    from sd.kernels import retrieval as kret
                    if kret.usable(toks):
                        scores = kret.tile_scores(toks, near, qt)
                        picked = near[kret.nms_topk(scores, e[near], n[near], tile_m, pool)]
                        used_ret_kernel = True
                except Exception:
                    used_ret_kernel = False
            if not used_ret_kernel:
                scores = toks[near].astype(np.float32) @ qt
                picked = near[nms_topk(scores, e[near], n[near], tile_m, pool)]
            score_of = dict(zip(near.tolist(), scores.tolist()))
            cands_caevl = [(float(lats[i]), float(lons[i]), score_of[int(i)]) for i in picked]
            t_caevl_search_nms = time.perf_counter() - t_s0

        hit_rank_caevl = _hit_rank(cands_caevl, fp_gt_lat_f, fp_gt_lon_f, cover_r_m)

        # Stage 4: B3 shared 2D Huber flat-field (for DSMAC + CFOG/RIFT; CAEVL stays raw)
        t_ff0 = time.perf_counter()
        q_grad = t12.ensure_shared_flatfield(q_eff, meta_eff) if cfg_t12.get("b3_flatfield") else q_eff
        t_flatfield = time.perf_counter() - t_ff0

        # Stages 5-7: DSMAC (render, grad+FFT, peaks) + il_16 interleave into top-pool
        dsmac_peaks: List[Tuple[float, float, float]] = []
        dinfo: Dict[str, Any] = {}
        cands_pool: List[Tuple[float, float, float]] = list(cands_caevl[:pool])
        if loc.dsmac is not None and near.size > 0:
            dsmac_peaks, dinfo = t12.run_dsmac_t12(
                loc.dsmac,
                q_grad,
                g,
                lat_sc,
                lon_sc,
                sd_settings.DSMAC_INTERLEAVE,
                erode_border=bool(cfg_t12.get("b1_erode", False)),
                sweep_k=int(cfg_t12.get("b2_sweep_k", 1)),
                max_disc_px=cfg_t12.get("b2_max_disc_px"),
            )
            pk_scored = dsmac_peaks
            if pk_scored:
                pe, pn = sd_geo.approx_offsets_m(
                    np.array([p[0] for p in pk_scored], dtype=np.float64),
                    np.array([p[1] for p in pk_scored], dtype=np.float64),
                    lat_sc,
                    lon_sc,
                )
                en, nn = e[near], n[near]
                nearest = [int(np.argmin((en - a) ** 2 + (nn - b) ** 2)) for a, b in zip(pe, pn)]
                pk_scored = [(la, lo, float(scores[j])) for (la, lo, _), j in zip(pk_scored, nearest)]
            cands_pool, _ = sd_dsmac.interleave(
                cands_caevl, pk_scored, sd_settings.DSMAC_INTERLEAVE, tile_m, lat_sc, lon_sc
            )
            cands_pool = cands_pool[:pool]

        hit_rank_dsmac_peaks = _hit_rank(dsmac_peaks, fp_gt_lat_f, fp_gt_lon_f, cover_r_m)
        hit_rank_dsmac_pool = _hit_rank(cands_pool, fp_gt_lat_f, fp_gt_lon_f, cover_r_m)
        t_dsmac_render = float(dinfo.get("dsmac_render_s", 0.0))
        t_dsmac_grad_fft = float(dinfo.get("dsmac_fft_s", 0.0))
        t_dsmac_peaks = float(dinfo.get("dsmac_peaks_s", 0.0))

        # Stage 8: CFOG + RIFT rerank (uncapped)
        t_rr0 = time.perf_counter()
        rinfo: Dict[str, Any] = {}
        cands_rerank_full = list(cands_pool)
        if loc.reranker is not None and cands_pool:
            cands_rerank_full, rinfo = loc.reranker(q_grad, g, cands_pool)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_rerank = time.perf_counter() - t_rr0

        hit_rank_rerank = _hit_rank(cands_rerank_full, fp_gt_lat_f, fp_gt_lon_f, cover_r_m)
        cands_topk = cands_rerank_full[:top_k]

        # Stages 9-11: Fine stage (T9/T11 base + optional B6 Stage 2e + optional B7)
        if coarse_only or not cands_topk:
            out: Dict[str, Any] = {
                "answered": False,
                "stage": "coarse_only" if coarse_only else "rejected",
                "cand_idx": -1,
                "est_lat": float("nan"),
                "est_lon": float("nan"),
                "inliers": 0,
                "reproj_px": float("nan"),
                "t11_fine_s": 0.0,
                "b6_s": 0.0,
                "b7_s": 0.0,
            }
        else:
            t_cfg = ttiers.tier_cfg(dict(sd_settings.T_TIERS[base_tier]))
            t_cfg.ops_budget_enabled = False
            t_cfg.takeoff_dem_m = None if not dem_active else takeoff_eff
            env = {
                "matcher": loc.matcher2,
                "maps": loc.maps,
                "dem": dem,
                "evaluate": loc.evaluate_matches,
            }
            cands_ll = [(float(c[0]), float(c[1])) for c in cands_topk]
            coarse_info = {"dsmac_info": dinfo, "rerank_info": rinfo}
            out = t12.run_fine_t12(
                env, q_eff, meta_eff, g, lat_sc, lon_sc, cands_ll, t_cfg, cfg_t12, coarse_info=coarse_info
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 1)
        else:
            peak_vram_mb = 0.0
        t_total = time.perf_counter() - t_frame0

        # Scoring & unanswered decomposition
        answered = bool(out.get("answered")) and math.isfinite(float(out.get("est_lat", float("nan"))))
        sig_m = _sigma_m(alt_raw, cam_fx)
        if answered:
            est_lat = float(out["est_lat"])
            est_lon = float(out["est_lon"])
            err_m = _geodesic_m(est_lat, est_lon, lat_gt, lon_gt)
            sig_m, pts, is_wrong = _score_err(err_m, alt_raw, cam_fx)
            unans_reason = None
        else:
            est_lat = None
            est_lon = None
            err_m = None
            pts = 0
            is_wrong = False
            if coarse_only:
                unans_reason = "COARSE_ONLY"
            elif hit_rank_rerank is None or hit_rank_rerank > top_k:
                unans_reason = "COARSE_MISS"
            else:
                unans_reason = "FINE_REJECT"

        raw_rpx = out.get("reproj_px")
        reproj_px = round(float(raw_rpx), 4) if (raw_rpx is not None and math.isfinite(float(raw_rpx))) else None

        dsmac_on_cuda = bool(loc.dsmac is not None and loc.dsmac.device.type == "cuda")
        render_used = bool(dinfo.get("used_render_kernel", False))
        grad_used = bool(
            dinfo.get("used_grad_kernel", False)
            or (dsmac_on_cuda and sd_kernels.enabled("dsmac_grad") and ("dsmac_fft_s" in dinfo))
        )
        peaks_used = bool(dsmac_on_cuda and sd_kernels.enabled("dsmac_peaks") and ("dsmac_peaks_s" in dinfo))

        kernel_info = {
            "requested": bool(kstat.get("requested", False)),
            "loaded": bool(kstat.get("loaded", False)),
            "arch": kstat.get("arch"),
            "retrieval_active": bool(kstat.get("retrieval_active", False)),
            "dsmac_peaks_active": bool(kstat.get("dsmac_peaks_active", False)),
            "dsmac_grad_active": bool(kstat.get("dsmac_grad_active", False)),
            "render_active": bool(kstat.get("render_active", False)),
            "retrieval_used": bool(used_ret_kernel),
            "render_used": render_used,
            "grad_used": grad_used,
            "peaks_used": peaks_used,
            "error": kstat.get("error"),
        }

        rows.append({
            "platform": "gpu",
            "arm": arm_name,
            "base_tier": base_tier,
            "tag": tag,
            "split": item["split"],
            "coarse_only": coarse_only,
            "frame_idx": int(item["frame_idx"]),
            "filename": item["filename"],
            "alt_m": round(alt_raw, 2),
            "band4": item["band4"],
            "cam_fx": round(cam_fx, 3),
            "gt_lat": lat_gt,
            "gt_lon": lon_gt,
            "level_g": float(g),
            "tile_m": round(tile_m, 2),
            "cover_r_m": round(cover_r_m, 2),
            "pool": pool,
            "top_k": top_k,
            "n_cands_caevl": len(cands_caevl),
            "n_dsmac_peaks": len(dsmac_peaks),
            "n_cands_pool": len(cands_pool),
            "n_cands_topk": len(cands_topk),
            "hit_rank_caevl": hit_rank_caevl,
            "hit_rank_dsmac_peaks": hit_rank_dsmac_peaks,
            "hit_rank_dsmac_pool": hit_rank_dsmac_pool,
            "hit_rank_rerank": hit_rank_rerank,
            "caevl_rank_hit": hit_rank_caevl,
            "dsmac_rank_hit": hit_rank_dsmac_peaks,
            "dsmac_pool_rank_hit": hit_rank_dsmac_pool,
            "coarse_rank_hit": hit_rank_rerank,
            "answered": answered,
            "stage": str(out.get("stage", "rejected")),
            "cand_idx": int(out.get("cand_idx", -1)),
            "est_lat": est_lat,
            "est_lon": est_lon,
            "err_m": round(err_m, 4) if err_m is not None else None,
            "sigma_m": round(sig_m, 4),
            "points": int(pts),
            "wrong": bool(is_wrong),
            "inliers": int(out.get("inliers", 0)),
            "reproj_px": reproj_px,
            "unanswered_reason": unans_reason,
            "dem_active": bool(dem_active),
            "dem_reason": str(dem_reason),
            "b4_info": b4_info,
            "kernel_info": kernel_info,
            "peak_vram_mb": peak_vram_mb,
            "stage_s": {
                "prepare": round(t_prepare, 5),
                "caevl_encode": round(t_caevl_encode, 5),
                "caevl_search_nms": round(t_caevl_search_nms, 5),
                "flatfield": round(t_flatfield, 5),
                "dsmac_render": round(t_dsmac_render, 5),
                "dsmac_grad_fft": round(t_dsmac_grad_fft, 5),
                "dsmac_peaks": round(t_dsmac_peaks, 5),
                "rerank": round(t_rerank, 5),
                "t_fine_base": round(float(out.get("t11_fine_s", 0.0)), 5),
                "b6_stage2e": round(float(out.get("b6_s", 0.0)), 5),
                "b7_patch_polish": round(float(out.get("b7_s", 0.0)), 5),
                "total": round(t_total, 5),
            },
        })

        if (fi + 1) % 20 == 0 or (fi + 1) == len(shard):
            print(
                f"[{tag or 'dahisar'}:{arm_name} w{wid} gpu{gpu_id}] "
                f"{fi + 1}/{len(shard)} ({time.perf_counter() - t_worker0:.1f}s)",
                flush=True,
            )

    return rows


def _dispatch_arm(
    items: Sequence[Dict[str, Any]],
    wcfg: Dict[str, Any],
    gpus: Sequence[int],
    workers_per_gpu: int,
) -> List[Dict[str, Any]]:
    n_workers = max(1, len(gpus) * int(workers_per_gpu))
    shards = [list(items[i::n_workers]) for i in range(n_workers)]
    tasks = [
        (w, int(gpus[w % len(gpus)]), shards[w], wcfg)
        for w in range(n_workers)
        if shards[w]
    ]
    if not tasks:
        return []
    ctx = mp.get_context("spawn")
    with ctx.Pool(len(tasks)) as pool_mp:
        parts = pool_mp.map(_worker_eval_arm, tasks)
    merged: List[Dict[str, Any]] = []
    for part in parts:
        merged.extend(part)
    merged.sort(key=lambda r: int(r["frame_idx"]))
    return merged


# ---------------------------------------------------------------------------
# Dry-Run Mock Record Generator (Full Schema + Paired Parity Verification)
# ---------------------------------------------------------------------------

def _generate_dry_run_rows(
    items: Sequence[Dict[str, Any]],
    arm_name: str,
    cfg_t12: Dict[str, Any],
    *,
    tag: str,
    pool: int,
    top_k: int,
    coarse_only: bool,
) -> List[Dict[str, Any]]:
    """Generate deterministic schema-exact mock rows without loading GPU models."""
    base_arm = arm_name[:-1] if arm_name.endswith("+") else arm_name
    use_kernels = bool(cfg_t12.get("use_kernels", False))
    base_tier = str(cfg_t12.get("base_tier", "t11"))
    b4_on = bool(cfg_t12.get("b4_flyable_dem", False))
    b6_on = bool(cfg_t12.get("b6_stage2e", False))

    rows: List[Dict[str, Any]] = []
    for item in items:
        # Share geometry/outcome RNG seed across X and X+ so paired parity is exercised cleanly
        seed_int = int(hashlib.sha256(f"{base_arm}|{item['filename']}|{item['frame_idx']}".encode()).hexdigest()[:8], 16)
        rng = random.Random(seed_int)
        t_rng = random.Random(seed_int ^ (0x5A5A5A5A if use_kernels else 0))

        alt_m = float(item["alt_m"])
        cam_fx = float(item["cam_fx"])
        lat_gt, lon_gt = float(item["lat_gt"]), float(item["lon_gt"])

        r_caevl = rng.randint(1, 20) if rng.random() < 0.72 else (rng.randint(21, pool) if rng.random() < 0.5 else None)
        r_dsmac_pk = rng.randint(1, 16) if rng.random() < 0.60 else None
        r_dsmac_pool = min(x for x in (r_caevl, r_dsmac_pk) if x is not None) if (r_caevl or r_dsmac_pk) else None
        if r_dsmac_pool is not None:
            r_rerank = max(1, min(pool, int(round(r_dsmac_pool * rng.uniform(0.4, 1.15)))))
        else:
            r_rerank = None

        hit_in_topk = (r_rerank is not None and r_rerank <= top_k)
        sig_m = _sigma_m(alt_m, cam_fx)

        if coarse_only:
            answered = False
            stage = "coarse_only"
            cand_idx = -1
            est_lat = est_lon = err_m = reproj_px = None
            pts, is_wrong, inliers = 0, False, 0
            unans_reason = "COARSE_ONLY"
        elif hit_in_topk and rng.random() < (0.88 if b6_on else 0.80):
            answered = True
            stage_pool = ["stage1_a", "stage1_b", "stage2a_ff065", "stage2b_tail_raw"]
            if base_tier == "t11":
                stage_pool.append("stage2c_quad_ff065")
            if b6_on:
                stage_pool.append("stage2e_orient_rc")
            stage = rng.choice(stage_pool)
            cand_idx = int(r_rerank - 1)
            d_m = rng.uniform(1.0, 22.0)
            est_lat = lat_gt + d_m / 111320.0
            est_lon = lon_gt
            err_m = _geodesic_m(est_lat, est_lon, lat_gt, lon_gt)
            sig_m, pts, is_wrong = _score_err(err_m, alt_m, cam_fx)
            inliers = rng.randint(110, 320)
            reproj_px = round(rng.uniform(0.7, 1.45), 4)
            unans_reason = None
        else:
            answered = False
            stage = "rejected"
            cand_idx = -1
            est_lat = est_lon = err_m = reproj_px = None
            pts, is_wrong, inliers = 0, False, 0
            unans_reason = "COARSE_MISS" if not hit_in_topk else "FINE_REJECT"

        sp = 0.55 if use_kernels else 1.0
        st = {
            "prepare": round(t_rng.uniform(0.015, 0.030), 5),
            "caevl_encode": round(t_rng.uniform(0.008, 0.015), 5),
            "caevl_search_nms": round(t_rng.uniform(0.004, 0.012) * sp, 5),
            "flatfield": round(0.0015 if cfg_t12.get("b3_flatfield") else 0.0, 5),
            "dsmac_render": round(t_rng.uniform(0.08, 0.25) * sp, 5),
            "dsmac_grad_fft": round(t_rng.uniform(0.10, 0.45) * sp, 5),
            "dsmac_peaks": round(t_rng.uniform(0.02, 0.08) * sp, 5),
            "rerank": round(t_rng.uniform(0.25, 0.65), 5),
            "t_fine_base": 0.0 if coarse_only else round(t_rng.uniform(0.6, 3.5) * (0.85 if use_kernels else 1.0), 5),
            "b6_stage2e": 0.0 if (coarse_only or not b6_on or answered) else round(t_rng.uniform(0.3, 1.2), 5),
            "b7_patch_polish": 0.0,
        }
        st["total"] = round(sum(st.values()), 5)

        rows.append({
            "platform": "gpu",
            "arm": arm_name,
            "base_tier": base_tier,
            "tag": tag,
            "split": item["split"],
            "coarse_only": coarse_only,
            "frame_idx": int(item["frame_idx"]),
            "filename": item["filename"],
            "alt_m": round(alt_m, 2),
            "band4": item["band4"],
            "cam_fx": round(cam_fx, 3),
            "gt_lat": lat_gt,
            "gt_lon": lon_gt,
            "level_g": 1.6,
            "tile_m": 409.6,
            "cover_r_m": round(0.5 * 409.6 * math.sqrt(2.0), 2),
            "pool": pool,
            "top_k": top_k,
            "n_cands_caevl": pool,
            "n_dsmac_peaks": 16,
            "n_cands_pool": pool,
            "n_cands_topk": top_k,
            "hit_rank_caevl": r_caevl,
            "hit_rank_dsmac_peaks": r_dsmac_pk,
            "hit_rank_dsmac_pool": r_dsmac_pool,
            "hit_rank_rerank": r_rerank,
            "caevl_rank_hit": r_caevl,
            "dsmac_rank_hit": r_dsmac_pk,
            "dsmac_pool_rank_hit": r_dsmac_pool,
            "coarse_rank_hit": r_rerank,
            "answered": answered,
            "stage": stage,
            "cand_idx": cand_idx,
            "est_lat": est_lat,
            "est_lon": est_lon,
            "err_m": round(err_m, 4) if err_m is not None else None,
            "sigma_m": round(sig_m, 4),
            "points": int(pts),
            "wrong": bool(is_wrong),
            "inliers": int(inliers),
            "reproj_px": reproj_px,
            "unanswered_reason": unans_reason,
            "dem_active": True,
            "dem_reason": "ok",
            "b4_info": {
                "b4_active": b4_on and (alt_m >= 300.0),
                "reason": "datum_jump_corrected" if (b4_on and alt_m >= 300.0) else ("within_deadband" if b4_on else "disabled"),
                "datum_diff_m": round(52.0 if (b4_on and alt_m >= 300.0) else 8.0, 2) if b4_on else None,
            },
            "kernel_info": {
                "requested": use_kernels,
                "loaded": use_kernels,
                "arch": "dry_run" if use_kernels else None,
                "retrieval_active": use_kernels,
                "dsmac_peaks_active": use_kernels,
                "dsmac_grad_active": use_kernels,
                "render_active": use_kernels,
                "retrieval_used": use_kernels,
                "render_used": use_kernels,
                "grad_used": use_kernels,
                "peaks_used": use_kernels,
                "error": None,
            },
            "peak_vram_mb": 1450.0,
            "stage_s": st,
        })
    return rows


# ---------------------------------------------------------------------------
# Summary Aggregation & Paired Kernel Regression Parity
# ---------------------------------------------------------------------------

def _recall_dict(ranks: Sequence[Optional[int]], ks: Sequence[int]) -> Dict[str, Any]:
    n = len(ranks)
    if n == 0:
        return {f"R@{k}": None for k in ks}
    out: Dict[str, Any] = {}
    for k in ks:
        hits = sum(1 for rk in ranks if rk is not None and 1 <= int(rk) <= k)
        out[f"R@{k}"] = round(100.0 * hits / n, 2)
    return out


def _summarize_slice(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n": 0, "answered": 0, "avail_pct": None,
            "points": 0, "max_pts": 0, "avg_pts": None, "wrong": 0,
            "med_err_m": None, "p90_err_m": None,
            "le10": 0, "le25": 0, "le50": 0,
            "n_10pt": 0, "n_6pt": 0, "n_3pt": 0, "n_0pt": 0, "n_neg20pt": 0,
        }
    ans = [r for r in rows if r.get("answered")]
    errs = [float(r["err_m"]) for r in ans if r.get("err_m") is not None and math.isfinite(float(r["err_m"]))]
    pts_list = [int(r.get("points", 0)) for r in rows]
    pts_sum = sum(pts_list)
    wrong_n = sum(1 for r in rows if bool(r.get("wrong", False)) or int(r.get("points", 0)) == -20)
    return {
        "n": n,
        "answered": len(ans),
        "avail_pct": round(100.0 * len(ans) / n, 2),
        "points": int(pts_sum),
        "max_pts": int(10 * n),
        "avg_pts": round(float(pts_sum) / n, 4),
        "wrong": int(wrong_n),
        "med_err_m": round(float(np.median(errs)), 3) if errs else None,
        "p90_err_m": round(float(np.percentile(errs, 90)), 3) if errs else None,
        "le10": sum(1 for e in errs if e <= 10.0),
        "le25": sum(1 for e in errs if e <= 25.0),
        "le50": sum(1 for e in errs if e <= 50.0),
        "n_10pt": sum(1 for r in ans if int(r.get("points", 0)) == 10),
        "n_6pt": sum(1 for r in ans if int(r.get("points", 0)) == 6),
        "n_3pt": sum(1 for r in ans if int(r.get("points", 0)) == 3),
        "n_0pt": sum(1 for r in ans if int(r.get("points", 0)) == 0),
        "n_neg20pt": sum(1 for r in ans if int(r.get("points", 0)) == -20),
    }


def _summarize_funnel(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "n": len(rows),
        "caevl": _recall_dict([r.get("hit_rank_caevl") for r in rows], FUNNEL_KS),
        "dsmac_peaks": _recall_dict([r.get("hit_rank_dsmac_peaks") for r in rows], DSMAC_PEAK_KS),
        "dsmac_pool": _recall_dict([r.get("hit_rank_dsmac_pool") for r in rows], FUNNEL_KS),
        "rerank": _recall_dict([r.get("hit_rank_rerank") for r in rows], FUNNEL_KS),
    }


def _summarize_fine_breakdown(rows: Sequence[Dict[str, Any]], top_k: int) -> Dict[str, Any]:
    n = len(rows)
    ans = [r for r in rows if r.get("answered")]
    unans = [r for r in rows if not r.get("answered")]

    by_stage: Dict[str, List[Dict[str, Any]]] = {}
    for r in ans:
        st = str(r.get("stage", "unknown"))
        by_stage.setdefault(st, []).append(r)

    accepted_table: Dict[str, Any] = {}
    for st, sub in sorted(by_stage.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        errs = [float(r["err_m"]) for r in sub if r.get("err_m") is not None and math.isfinite(float(r["err_m"]))]
        pts = sum(int(r.get("points", 0)) for r in sub)
        wr = sum(1 for r in sub if bool(r.get("wrong", False)) or int(r.get("points", 0)) == -20)
        accepted_table[st] = {
            "count": len(sub),
            "pct_of_all": round(100.0 * len(sub) / max(1, n), 2),
            "pct_of_answered": round(100.0 * len(sub) / max(1, len(ans)), 2),
            "points": int(pts),
            "avg_pts": round(float(pts) / len(sub), 4),
            "wrong": int(wr),
            "med_err_m": round(float(np.median(errs)), 3) if errs else None,
            "le10": sum(1 for e in errs if e <= 10.0),
            "le25": sum(1 for e in errs if e <= 25.0),
            "le50": sum(1 for e in errs if e <= 50.0),
        }

    n_cm = 0
    n_fr = 0
    n_co = 0
    for r in unans:
        if bool(r.get("coarse_only", False)) or str(r.get("stage")) == "coarse_only":
            n_co += 1
        else:
            rk = r.get("hit_rank_rerank")
            tk = int(r.get("top_k", top_k))
            if rk is None or int(rk) > tk:
                n_cm += 1
            else:
                n_fr += 1

    return {
        "accepted_by_stage": accepted_table,
        "unanswered": {
            "total": len(unans),
            "COARSE_MISS": n_cm,
            "FINE_REJECT": n_fr,
            "COARSE_ONLY": n_co,
            "coarse_miss_pct_of_all": round(100.0 * n_cm / max(1, n), 2),
            "fine_reject_pct_of_all": round(100.0 * n_fr / max(1, n), 2),
        },
    }


def summarize_arm(
    rows: Sequence[Dict[str, Any]],
    arm_name: str,
    cfg_t12: Dict[str, Any],
    frames_jsonl: Path,
    top_k: int,
) -> Dict[str, Any]:
    n = len(rows)
    slice_rows = {
        "all": list(rows),
        "<300 m": [r for r in rows if float(r["alt_m"]) < 300.0],
        ">=300 m": [r for r in rows if float(r["alt_m"]) >= 300.0],
        ">=250 m": [r for r in rows if float(r["alt_m"]) >= 250.0],
    }
    slices = {k: _summarize_slice(v) for k, v in slice_rows.items()}
    by_band4 = {b: _summarize_slice([r for r in rows if r.get("band4") == b]) for b in BANDS_4}

    coarse_funnel = _summarize_funnel(rows)
    coarse_funnel["by_slice"] = {k: _summarize_funnel(v) for k, v in slice_rows.items() if k != "all"}

    timing_12 = {
        sk: _stat5([float((r.get("stage_s") or {}).get(sk, 0.0)) for r in rows])
        for sk in STAGE_KEYS_12
    }
    tot_vals = [float((r.get("stage_s") or {}).get("total", 0.0)) for r in rows]
    le30_cnt = sum(1 for v in tot_vals if v <= 30.0)

    b4_reasons = Counter(str((r.get("b4_info") or {}).get("reason", "unknown")) for r in rows)
    b4_active_n = sum(1 for r in rows if bool((r.get("b4_info") or {}).get("b4_active", False)))

    k_first = next((r.get("kernel_info") for r in rows if isinstance(r.get("kernel_info"), dict)), {})
    vrams = [float(r["peak_vram_mb"]) for r in rows if r.get("peak_vram_mb") is not None]

    return {
        "arm": arm_name,
        "config": cfg_t12,
        "n_frames": n,
        "frames_jsonl": str(frames_jsonl),
        "overall": slices["all"],
        "slices": slices,
        "by_band4": by_band4,
        "coarse_funnel": coarse_funnel,
        "fine_stage_breakdown": _summarize_fine_breakdown(rows, top_k),
        "timing_12_stages_s": timing_12,
        "le_30s": {
            "count": int(le30_cnt),
            "n": n,
            "pct": round(100.0 * le30_cnt / max(1, n), 2),
        },
        "b4_summary": {
            "active_frames": int(b4_active_n),
            "reasons": dict(b4_reasons),
        },
        "kernel_summary": {
            "requested": bool(k_first.get("requested", False)),
            "loaded": bool(k_first.get("loaded", False)),
            "arch": k_first.get("arch"),
            "retrieval_active": bool(k_first.get("retrieval_active", False)),
            "dsmac_peaks_active": bool(k_first.get("dsmac_peaks_active", False)),
            "dsmac_grad_active": bool(k_first.get("dsmac_grad_active", False)),
            "render_active": bool(k_first.get("render_active", False)),
            "retrieval_used_frames": sum(1 for r in rows if bool((r.get("kernel_info") or {}).get("retrieval_used"))),
            "render_used_frames": sum(1 for r in rows if bool((r.get("kernel_info") or {}).get("render_used"))),
            "grad_used_frames": sum(1 for r in rows if bool((r.get("kernel_info") or {}).get("grad_used"))),
            "peaks_used_frames": sum(1 for r in rows if bool((r.get("kernel_info") or {}).get("peaks_used"))),
            "error": k_first.get("error"),
        },
        "peak_vram_mb": {
            "mean": round(float(np.mean(vrams)), 1) if vrams else None,
            "p95": round(float(np.percentile(vrams, 95)), 1) if vrams else None,
            "max": round(float(np.max(vrams)), 1) if vrams else None,
        },
    }


def paired_kernel_regression_parity(
    base_rows: Sequence[Dict[str, Any]],
    plus_rows: Sequence[Dict[str, Any]],
    base_name: str,
    plus_name: str,
) -> Dict[str, Any]:
    """Per-frame paired regression & speedup audit between `<arm>+` and `<arm>`."""
    m_base = {r["filename"]: r for r in base_rows}
    m_plus = {r["filename"]: r for r in plus_rows}
    common = sorted(set(m_base.keys()) & set(m_plus.keys()))

    ans_match = both_ans = only_base = only_plus = stage_match = rerank_rank_match = 0
    pts_base = pts_plus = wr_base = wr_plus = 0
    coord_diffs: List[float] = []

    for fn in common:
        rb, rp = m_base[fn], m_plus[fn]
        pts_base += int(rb.get("points", 0))
        pts_plus += int(rp.get("points", 0))
        wr_base += 1 if bool(rb.get("wrong", False)) else 0
        wr_plus += 1 if bool(rp.get("wrong", False)) else 0
        if rb.get("hit_rank_rerank") == rp.get("hit_rank_rerank"):
            rerank_rank_match += 1
        ab, ap = bool(rb.get("answered")), bool(rp.get("answered"))
        if ab == ap:
            ans_match += 1
        if ab and ap:
            both_ans += 1
            if str(rb.get("stage")) == str(rp.get("stage")):
                stage_match += 1
            coord_diffs.append(
                _geodesic_m(float(rb["est_lat"]), float(rb["est_lon"]), float(rp["est_lat"]), float(rp["est_lon"]))
            )
        elif ab and not ap:
            only_base += 1
        elif ap and not ab:
            only_plus += 1

    def _sp(stage_key: str, stat_fn) -> Optional[float]:
        vb = [float((m_base[fn].get("stage_s") or {}).get(stage_key, 0.0)) for fn in common]
        vp = [float((m_plus[fn].get("stage_s") or {}).get(stage_key, 0.0)) for fn in common]
        if not vb or not vp:
            return None
        sb, sp = float(stat_fn(vb)), float(stat_fn(vp))
        return round(sb / max(sp, 1e-6), 3) if sb > 0.0 else 1.0

    max_cd = round(float(max(coord_diffs)), 5) if coord_diffs else 0.0
    med_cd = round(float(np.median(coord_diffs)), 5) if coord_diffs else 0.0
    p95_cd = round(float(np.percentile(coord_diffs, 95)), 5) if coord_diffs else 0.0
    delta_pts = int(pts_plus - pts_base)
    delta_wrong = int(wr_plus - wr_base)

    reg_pass = bool(
        len(common) > 0
        and delta_pts >= 0
        and delta_wrong <= 0
        and ans_match == len(common)
        and max_cd <= 1.0
    )
    strict_exact = bool(len(common) > 0 and ans_match == len(common) and max_cd <= 0.05)

    return {
        "pair": f"{plus_name}_vs_{base_name}",
        "n_paired": len(common),
        "delta_pts": delta_pts,
        "delta_wrong": delta_wrong,
        "answer_match_count": int(ans_match),
        "answer_match_str": f"{ans_match}/{len(common)}",
        "both_answered_count": int(both_ans),
        "only_base_answered": int(only_base),
        "only_plus_answered": int(only_plus),
        "stage_match_count": int(stage_match),
        "rerank_rank_match_count": int(rerank_rank_match),
        "max_coord_diff_m": max_cd,
        "median_coord_diff_m": med_cd,
        "p95_coord_diff_m": p95_cd,
        "speedup_total_mean_x": _sp("total", np.mean),
        "speedup_total_med_x": _sp("total", np.median),
        "speedup_total_p95_x": _sp("total", lambda a: np.percentile(a, 95)),
        "speedup_caevl_search_nms_x": _sp("caevl_search_nms", np.mean),
        "speedup_dsmac_render_x": _sp("dsmac_render", np.mean),
        "speedup_dsmac_grad_fft_x": _sp("dsmac_grad_fft", np.mean),
        "speedup_dsmac_peaks_x": _sp("dsmac_peaks", np.mean),
        "regression_pass": reg_pass,
        "strict_exact_parity": strict_exact,
    }


# ---------------------------------------------------------------------------
# Resumability Helper & CLI Entry Point
# ---------------------------------------------------------------------------

def _is_complete_resume(
    jsonl_path: Path,
    expected_fns: set[str],
    *,
    coarse_only: bool,
) -> Optional[List[Dict[str, Any]]]:
    if not jsonl_path.is_file():
        return None
    try:
        rows = _read_jsonl(jsonl_path)
    except Exception:
        return None
    if len(rows) != len(expected_fns):
        return None
    got_fns = {str(r.get("filename", "")) for r in rows}
    if got_fns != expected_fns:
        return None
    for r in rows:
        if "stage_s" not in r or "hit_rank_rerank" not in r:
            return None
        if not coarse_only and bool(r.get("coarse_only", False)):
            return None
    rows.sort(key=lambda r: int(r.get("frame_idx", 0)))
    return rows


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", type=Path, required=True, help="Path to tune100/metadata.csv or test400/metadata.csv")
    ap.add_argument("--images-dir", type=Path, default=None, help="Thermal images dir (default: <metadata.parent>/images)")
    ap.add_argument("--map-dir", type=Path, required=True, help="Path to raw or copied satellite map dir")
    ap.add_argument("--store-dir", type=Path, required=True, help="Path to preprocessed artefacts store dir")
    ap.add_argument("--models-dir", type=Path, required=True, help="Path to baseline models dir")
    ap.add_argument("--code-dir", type=Path, default=DEFAULT_CODE_DIR, help="Path to submission/code")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output dir for per-arm JSONL + summary JSON")
    ap.add_argument("--split-name", choices=("tune100", "test400"), required=True, help="Evaluation split name")
    ap.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Frozen SHA-256 manifest JSON (REQUIRED when --split-name test400)",
    )
    ap.add_argument(
        "--arms",
        type=str,
        default="T9+,T11+,T12+",
        help="Comma-separated arms, e.g. T9+,T11+,T12+ or T9,T9+,T11,T11+,T12,T12+",
    )
    ap.add_argument(
        "--tag",
        type=str,
        default="",
        help="Optional run prefix (e.g. ft_full, zeroshot, ft_coarse_only, ft_fine_only, ckpt_p33)",
    )
    ap.add_argument("--disk-weights", type=Path, default=None, help="Optional DISK .pt/.pth override (non-mutating)")
    ap.add_argument("--lg-weights", type=Path, default=None, help="Optional LightGlue .pt override (non-mutating)")
    ap.add_argument("--query-mean", type=Path, default=None, help="Optional query_mean.json override (non-mutating)")
    ap.add_argument("--gpus", type=str, default="0,1,2,3", help="Comma-separated GPU IDs (e.g. 0,1,2,3 or 1,2,3)")
    ap.add_argument("--workers-per-gpu", type=int, default=2, help="Spawned worker processes per GPU (default: 2)")
    ap.add_argument("--pool", type=int, default=128, help="Coarse candidate pool size before rerank (default: 128)")
    ap.add_argument("--top-k", type=int, default=28, help="Top candidates passed to fine stage (default: 28)")
    ap.add_argument("--coarse-only", action="store_true", help="Run coarse stages only (fast CAEVL checkpoint sweeps)")
    ap.add_argument(
        "--require-kernels",
        action="store_true",
        help="Abort if any '+' arm fails to load all 4 sd.kernels (retrieval, dsmac_peaks, dsmac_grad, render)",
    )
    ap.add_argument("--force", action="store_true", help="Re-run arms even if complete frames JSONL already exists")
    ap.add_argument("--dry-run", action="store_true", help="Verify CLI/schema/manifest and run mock aggregation (no models)")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    images_dir = args.images_dir if args.images_dir is not None else (args.metadata.parent / "images")
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms:
        raise ValueError("--arms must specify at least one arm")
    unknown_arms = [a for a in arms if a not in SUPPORTED_ARMS]
    if unknown_arms:
        raise ValueError(f"Unknown arm(s): {unknown_arms}. Supported: {list(SUPPORTED_ARMS)}")
    if len(set(arms)) != len(arms):
        raise ValueError(f"Duplicate arm(s) in --arms: {arms}")

    gpus = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    if not gpus:
        raise ValueError("--gpus must specify at least one GPU ID")
    if args.workers_per_gpu < 1 or args.pool < 1 or args.top_k < 1:
        raise ValueError("--workers-per-gpu, --pool, and --top-k must all be >= 1")
    if args.top_k > args.pool:
        raise ValueError(f"--top-k ({args.top_k}) cannot exceed --pool ({args.pool})")

    # Validate code_dir and import t12_blocks presets up front
    if not args.code_dir.is_dir():
        raise FileNotFoundError(f"--code-dir not found: {args.code_dir}")
    _ensure_sys_paths(args.code_dir)
    import t12_blocks as t12

    # Load metadata & enforce strict anti-leakage manifest gate BEFORE any model/GPU work
    items = load_metadata_items(args.metadata, images_dir, args.split_name, verify_images=not args.dry_run)
    manifest_info = verify_frozen_manifest(args.manifest, args.metadata, args.split_name, len(items))

    # Validate disk/asset paths up front when not in --dry-run
    if not args.dry_run:
        for flag, p in (
            ("--map-dir", args.map_dir),
            ("--store-dir", args.store_dir),
            ("--models-dir", args.models_dir),
        ):
            if not p.exists():
                raise FileNotFoundError(f"{flag} not found: {p}")
        for flag, p in (
            ("--disk-weights", args.disk_weights),
            ("--lg-weights", args.lg_weights),
            ("--query-mean", args.query_mean),
        ):
            if p is not None and not p.is_file():
                raise FileNotFoundError(f"{flag} file not found: {p}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prefix = _tag_prefix(args.tag)
    expected_fns = {it["filename"] for it in items}

    print(
        f"=== Dahisar Transfer Eval | split={args.split_name} (n={len(items)}) | tag={args.tag or '-'} | "
        f"arms={arms} | gpus={gpus}x{args.workers_per_gpu} | coarse_only={args.coarse_only} | "
        f"dry_run={args.dry_run} | manifest_verified={manifest_info['verified']} ===",
        flush=True,
    )

    rows_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    arms_summary: Dict[str, Any] = {}

    for arm_name in arms:
        cfg_t12 = t12.make_config(arm_name)
        jsonl_path = args.out_dir / f"{prefix}{arm_name}_frames.jsonl"

        resumed = None if (args.force or args.dry_run) else _is_complete_resume(
            jsonl_path, expected_fns, coarse_only=args.coarse_only
        )
        if resumed is not None:
            rows = resumed
            print(f"[resume] {arm_name}: loaded {len(rows)} complete frames from {jsonl_path.name}", flush=True)
        elif args.dry_run:
            rows = _generate_dry_run_rows(
                items, arm_name, cfg_t12,
                tag=args.tag, pool=args.pool, top_k=args.top_k, coarse_only=args.coarse_only,
            )
            _write_jsonl_atomic(jsonl_path, rows)
            print(f"[dry-run] {arm_name}: wrote {len(rows)} mock frames -> {jsonl_path.name}", flush=True)
        else:
            wcfg = {
                "arm_name": arm_name,
                "cfg_t12": cfg_t12,
                "tag": args.tag,
                "map_dir": str(args.map_dir.resolve()),
                "store_dir": str(args.store_dir.resolve()),
                "models_dir": str(args.models_dir.resolve()),
                "code_dir": str(args.code_dir.resolve()),
                "disk_weights": str(args.disk_weights.resolve()) if args.disk_weights else None,
                "lg_weights": str(args.lg_weights.resolve()) if args.lg_weights else None,
                "query_mean": str(args.query_mean.resolve()) if args.query_mean else None,
                "pool": int(args.pool),
                "top_k": int(args.top_k),
                "coarse_only": bool(args.coarse_only),
                "require_kernels": bool(args.require_kernels),
            }
            rows = _dispatch_arm(items, wcfg, gpus, args.workers_per_gpu)
            _write_jsonl_atomic(jsonl_path, rows)
            print(f"[saved] {arm_name}: wrote {len(rows)} frames -> {jsonl_path.name}", flush=True)

        rows_by_arm[arm_name] = rows
        s = summarize_arm(rows, arm_name, cfg_t12, jsonl_path, args.top_k)
        arms_summary[arm_name] = s

        ov = s["overall"]
        cf = s["coarse_funnel"]
        tm = s["timing_12_stages_s"]["total"]
        print(
            f"  [{arm_name:4s}] pts={ov['points']:4d}/{ov['max_pts']} (avg {ov['avg_pts']:.3f}) "
            f"avail={ov['avail_pct']:5.2f}% wrong={ov['wrong']} med={ov['med_err_m']}m | "
            f"R@28 caevl={cf['caevl']['R@28']}% pool={cf['dsmac_pool']['R@28']}% rr={cf['rerank']['R@28']}% | "
            f"tot mean={tm['mean']}s p95={tm['p95']}s (<=30s: {s['le_30s']['pct']}%)",
            flush=True,
        )

    paired_parity: Dict[str, Any] = {}
    for base_arm, plus_arm in KERNEL_PAIRS:
        if base_arm in rows_by_arm and plus_arm in rows_by_arm:
            aud = paired_kernel_regression_parity(rows_by_arm[base_arm], rows_by_arm[plus_arm], base_arm, plus_arm)
            paired_parity[aud["pair"]] = aud
            print(
                f"  [PARITY {aud['pair']}] pass={aud['regression_pass']} exact={aud['strict_exact_parity']} | "
                f"dPts={aud['delta_pts']:+d} dWrong={aud['delta_wrong']:+d} ans={aud['answer_match_str']} "
                f"max_diff={aud['max_coord_diff_m']:.4f}m | speedup_tot={aud['speedup_total_mean_x']}x",
                flush=True,
            )

    summary = {
        "platform": "gpu",
        "tag": args.tag,
        "split_name": args.split_name,
        "metadata_csv": str(args.metadata),
        "metadata_sha256": manifest_info["metadata_sha256"],
        "images_dir": str(images_dir),
        "map_dir": str(args.map_dir),
        "store_dir": str(args.store_dir),
        "models_dir": str(args.models_dir),
        "code_dir": str(args.code_dir),
        "overrides": {
            "disk_weights": str(args.disk_weights) if args.disk_weights else None,
            "lg_weights": str(args.lg_weights) if args.lg_weights else None,
            "query_mean": str(args.query_mean) if args.query_mean else None,
        },
        "n_frames": len(items),
        "arms_order": arms,
        "pool": int(args.pool),
        "top_k": int(args.top_k),
        "coarse_only": bool(args.coarse_only),
        "require_kernels": bool(args.require_kernels),
        "dry_run": bool(args.dry_run),
        "uncapped_policy": {
            "DEADLINE_S": 1e9,
            "HARD_DEADLINE_S": 1e9,
            "RERANK_BUDGET_S": 1e9,
            "T_OPS_BUDGET": False,
            "T_FAST_TIER": None,
        },
        "manifest": manifest_info,
        "stage_keys_12": list(STAGE_KEYS_12),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "arms": arms_summary,
        "paired_kernel_parity": paired_parity,
    }

    summary_path = args.out_dir / f"{prefix}summary.json"
    _write_json_atomic(summary_path, summary)
    print(f"=== Wrote summary -> {summary_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
