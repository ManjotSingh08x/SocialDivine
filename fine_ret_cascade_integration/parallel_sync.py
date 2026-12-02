#!/usr/bin/env python3
"""Parallel cache runner, portable checkpoint status, and Google Drive sync for fine_ret_cascade_integration.

Enables:
  1. Multi-process parallel caching across arms or frame shards (3.5-4x faster on Kratos / H100 / Colab / ub).
  2. Portable per-frame atomic checkpointing (`{fid}.{pid}.tmp` -> `{fid}.npz`) so work can be resumed
     seamlessly on ANY machine without losing progress.
  3. One-command Google Drive push/pull of all caches, frozen manifests, plots, and `RESULTS.md`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional, Sequence

INTEGRATION_DIR = Path(__file__).resolve().parent
if str(INTEGRATION_DIR) not in sys.path:
    sys.path.insert(0, str(INTEGRATION_DIR))

from common import (  # noqa: E402
    FRE_DIR,
    REPO_ROOT,
    _load_mods,
    atomic_write_json,
    compute_inlier_top4_rows_by_fid,
    ensure_custom_rows_matcher_cached,
    ensure_subset_matcher_cached,
    load_split_caches,
    register_mp_disk,
    verify_manifest,
)

EPIP_RUN_DIR = FRE_DIR / "runs" / "lg_disk_epipolar_v1"
DEFAULT_DRIVE_REMOTE = "gdrive:socialdivine/fine_ret_cascade_integration"
CACHE_ROOT = FRE_DIR / "results"


def _find_rclone() -> str:
    for cand in (
        os.environ.get("RCLONE_BIN"),
        "/opt/watchdog/users/flame/bin/rclone",
        str(Path.home() / "flame" / "bin" / "rclone"),
        shutil.which("rclone"),
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise SystemExit("rclone binary not found. Set RCLONE_BIN or install rclone.")


def _run_disk_arm_worker(
    arm: str,
    ckpt: Optional[str],
    split: str,
    margin: str,
    setting: int,
    adaptive: bool,
    fp16: bool,
    subpixel: bool,
    upsample: float,
    frame_ids: Optional[list[str]],
    allow_test: bool,
) -> dict[str, Any]:
    t0 = time.time()
    mods = _load_mods()
    if ckpt is not None:
        register_mp_disk(
            mods, arm, ckpt,
            disk_weights="epipolar", upsample=upsample,
            adaptive=adaptive, fp16=fp16, subpixel=subpixel,
        )
    mods["A"].run(
        split, [arm], [margin],
        frame_ids=frame_ids,
        settings={arm: [setting]},
        log=lambda msg: print(f"[{arm}/{margin}] {msg}", flush=True),
        allow_test=allow_test,
    )
    return {"arm": arm, "margin": margin, "split": split, "elapsed_s": round(time.time() - t0, 1)}


def _run_subset_arm_worker(
    arm: str,
    inner: str,
    kw: dict[str, Any],
    split: str,
    margin: str,
    top_k_union: int,
    frame_ids: Optional[list[str]],
) -> dict[str, Any]:
    t0 = time.time()
    mods = _load_mods()
    ensure_subset_matcher_cached(
        mods, arm, inner, kw, split, margin, top_k_union=top_k_union, frame_ids=frame_ids
    )
    return {"arm": arm, "margin": margin, "split": split, "elapsed_s": round(time.time() - t0, 1)}


def _collect_status() -> dict[str, Any]:
    mods = _load_mods()
    MS, A = mods["MS"], mods["A"]
    out: dict[str, Any] = {
        "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": os.uname().nodename,
        "splits": {},
    }
    for split in ("tune", "test"):
        total = len(MS.frames(split))
        sdir = CACHE_ROOT / split
        arms_info: dict[str, Any] = {}
        if sdir.exists():
            for adir in sorted(sdir.iterdir()):
                if not adir.is_dir():
                    continue
                if not (adir.name.startswith("MP_") or adir.name in ("A0", "F_disk")):
                    continue
                for mdir in sorted(adir.iterdir()):
                    if not mdir.is_dir():
                        continue
                    s0 = mdir / "s0"
                    if s0.is_dir():
                        cnt = sum(1 for _ in s0.glob("*.npz"))
                        arms_info[f"{adir.name}/{mdir.name}"] = {
                            "cached_frames": cnt,
                            "total_frames": total,
                            "complete": cnt >= total,
                        }
        out["splits"][split] = {"total_frames": total, "arms": arms_info}
    return out


def cmd_status(_args: argparse.Namespace) -> None:
    st = _collect_status()
    status_path = INTEGRATION_DIR / "results" / "checkpoint_status.json"
    atomic_write_json(status_path, st)
    print(f"=== Portable Checkpoint Status ({st['host']}, {st['updated_utc']}) ===", flush=True)
    for split, info in st["splits"].items():
        print(f"\n[{split}] ({info['total_frames']} frames):", flush=True)
        for k, v in info["arms"].items():
            mark = "DONE" if v["complete"] else "PARTIAL"
            print(f"  {k:36s}: {v['cached_frames']:3d}/{v['total_frames']:3d}  [{mark}]", flush=True)
    print(f"\nSaved {status_path}", flush=True)


def cmd_cache_tune(args: argparse.Namespace) -> None:
    p67 = str(EPIP_RUN_DIR / "ckpt_p67.pt")
    p100 = str(EPIP_RUN_DIR / "ckpt_p100.pt")
    best = str(EPIP_RUN_DIR / "best.pt")

    # Ordered in reverse of run_ablations.py so running alongside frc_tune has zero overlap!
    tasks: list[tuple[str, tuple[Any, ...]]] = [
        ("subset", ("MP_aliked_m010", "fre|aliked|official|official", {"adaptive": True, "max_kp": 2048, "fp16": True}, "tune", "m0.10", 4, None)),
        ("subset", ("MP_xoftr_m010", "xoftr", {}, "tune", "m0.10", 4, None)),
        ("disk", ("MP_epip_best_s3_fp16", best, "tune", "m0.10", 0, False, True, False, 1.0, None, False)),
        ("disk", ("MP_epip_p100_s3_fp16", p100, "tune", "m0.10", 0, False, True, False, 1.0, None, False)),
        ("disk", ("MP_epip_p67_s3_fp16", p67, "tune", "m0.10", 0, False, True, False, 1.0, None, False)),
        ("disk", ("MP_epip_best_fp16", best, "tune", "m0.10", 0, True, True, False, 1.0, None, False)),
        ("disk", ("MP_epip_p100_fp16", p100, "tune", "m0.10", 0, True, True, False, 1.0, None, False)),
        ("disk", ("MP_epip_p67_fp16", p67, "tune", "m0.10", 0, True, True, False, 1.0, None, False)),
        ("disk", ("A0", None, "tune", "m0.50", 0, True, False, False, 1.0, None, False)),
        ("disk", ("A0", None, "tune", "m0.10", 0, True, False, False, 1.0, None, False)),
        ("disk", ("F_disk", None, "tune", "m0.10", 0, True, False, False, 1.0, None, False)),
    ]
    if args.include_fp32:
        tasks.append(("disk", ("MP_epip_p67_fp32", p67, "tune", "m0.10", 0, True, False, False, 1.0, None, False)))

    print(f"=== Parallel tune cache pre-warmer: {len(tasks)} arms across {args.workers} workers ===", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = []
        for kind, params in tasks:
            if kind == "disk":
                futs.append(ex.submit(_run_disk_arm_worker, *params))
            else:
                futs.append(ex.submit(_run_subset_arm_worker, *params))
        for fut in as_completed(futs):
            res = fut.result()
            print(f"[COMPLETED] {res['arm']} ({res['margin']}) in {res['elapsed_s']}s", flush=True)
    print(f"=== All parallel tune caches finished in {round(time.time() - t0, 1)}s ===", flush=True)
    cmd_status(args)


def _run_custom_rows_worker(
    arm: str,
    inner: str,
    kw: dict[str, Any],
    split: str,
    margin: str,
    rows_by_fid: dict[str, list[int]],
    seed_cache_arm: Optional[str],
    frame_ids: Optional[list[str]],
) -> dict[str, Any]:
    t0 = time.time()
    mods = _load_mods()
    ensure_custom_rows_matcher_cached(
        mods, arm, inner, kw, split, margin, rows_by_fid, seed_cache_arm=seed_cache_arm, frame_ids=frame_ids
    )
    return {"arm": arm, "margin": margin, "split": split, "elapsed_s": round(time.time() - t0, 1)}


def cmd_cache_test_frozen(args: argparse.Namespace) -> None:
    manifest = verify_manifest(args.manifest, args.allow_test)
    mods = _load_mods()
    all_fids = [str(ctx["frame_id"]) for ctx, _ in mods["MS"].frames("test")]
    n_w = max(1, int(args.workers))
    shards = [[f for i, f in enumerate(all_fids) if i % n_w == s] for s in range(n_w)]

    t1 = manifest["T1"]
    t3 = manifest["T3"]
    t4 = manifest["T4"]
    t5 = manifest["T5"]
    t6 = manifest.get("T6_aliked", {"enabled": False})
    margin = str(t1.get("margin", "m0.10"))

    # Phase 1: T0 baselines + T1 + T3 shards (T1 must finish first if any Stage-3 uses inlier_top4)
    phase1: list[tuple[str, tuple[Any, ...]]] = []
    for b in manifest["T0_baselines"]:
        phase1.append(("disk", (b["arm"], None, "test", b["margin"], int(b["setting"]), True, False, False, 1.0, None, True)))
    for sfids in shards:
        phase1.append((
            "disk",
            (t1["arm"], t1["ckpt"], "test", margin, 0, bool(t1["adaptive"]), bool(t1["fp16"]), bool(t1["subpixel"]), 1.0, sfids, True),
        ))
    if t3.get("enabled", False):
        for sfids in shards:
            phase1.append((
                "disk",
                (t3["arm"], t1["ckpt"], "test", margin, 0, bool(t3.get("adaptive", False)), bool(t1["fp16"]), bool(t1["subpixel"]), float(t3.get("match_upsample", 1.5)), sfids, True),
            ))

    print(f"=== Sharded frozen test-320 Phase 1 (T0/T1/T3): {len(phase1)} shard jobs across {n_w} workers ===", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        futs = [ex.submit(_run_disk_arm_worker, *p) for _, p in phase1]
        for fut in as_completed(futs):
            res = fut.result()
            print(f"[PHASE1 DONE] {res['arm']} ({res['margin']}) in {res['elapsed_s']}s", flush=True)

    # Phase 2: Stage-3 (XoFTR / ALIKED) shards, supporting both coarse_top4 and inlier_top4
    z_t1 = load_split_caches(mods, "test", t1["arm"], margin)
    inlier_rows = compute_inlier_top4_rows_by_fid(mods, "test", z_t1, stage1_k=int(t1["stage1_k"]), k_out=4)
    phase2: list[tuple[str, tuple[Any, ...]]] = []
    xoftr_modes: set[tuple[str, str]] = set()
    for blk in (t5, t4):
        if blk.get("enabled", False):
            rm = str(blk.get("rank_mode", "coarse_top4"))
            arm = str(blk.get("arm", "MP_xoftr_inlier4_m010" if rm == "inlier_top4" else "MP_xoftr_m010"))
            xoftr_modes.add((rm, arm))
    for rm, arm in sorted(xoftr_modes):
        for sfids in shards:
            if rm == "inlier_top4":
                phase2.append(("custom", (arm, "xoftr", {}, "test", margin, inlier_rows, "MP_xoftr_m010", sfids)))
            else:
                phase2.append(("subset", (arm, "xoftr", {}, "test", margin, 4, sfids)))
    if t6.get("enabled", False):
        rm6 = str(t6.get("rank_mode", "coarse_top4"))
        arm6 = str(t6.get("arm", "MP_aliked_inlier4_m010" if rm6 == "inlier_top4" else "MP_aliked_m010"))
        akw = {"adaptive": True, "max_kp": 2048, "fp16": True}
        for sfids in shards:
            if rm6 == "inlier_top4":
                phase2.append(("custom", (arm6, "fre|aliked|official|official", akw, "test", margin, inlier_rows, "MP_aliked_m010", sfids)))
            else:
                phase2.append(("subset", (arm6, "fre|aliked|official|official", akw, "test", margin, 4, sfids)))

    if phase2:
        print(f"=== Sharded frozen test-320 Phase 2 (Stage 3): {len(phase2)} shard jobs across {n_w} workers ===", flush=True)
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            futs = [
                ex.submit(_run_custom_rows_worker, *p) if kind == "custom" else ex.submit(_run_subset_arm_worker, *p)
                for kind, p in phase2
            ]
            for fut in as_completed(futs):
                res = fut.result()
                print(f"[PHASE2 DONE] {res['arm']} ({res['margin']}) in {res['elapsed_s']}s", flush=True)
    print(f"=== All frozen test-320 shards finished in {round(time.time() - t0, 1)}s ===", flush=True)
    cmd_status(args)


def cmd_sync_drive(args: argparse.Namespace) -> None:
    rclone = _find_rclone()
    remote = args.remote.rstrip("/")
    direction = args.direction
    print(f"=== Google Drive sync ({direction}) <-> {remote} using {rclone} ===", flush=True)

    # Update checkpoint status before pushing
    if direction == "push":
        cmd_status(args)

    pairs: list[tuple[Path, str]] = [
        (INTEGRATION_DIR / "results", f"{remote}/results"),
        (INTEGRATION_DIR / "frozen", f"{remote}/frozen"),
        (INTEGRATION_DIR / "RESULTS.md", f"{remote}/RESULTS.md"),
    ]
    if args.include_caches:
        for split in ("tune", "test"):
            sdir = CACHE_ROOT / split
            if direction == "push" and sdir.exists():
                for adir in sorted(sdir.iterdir()):
                    if adir.is_dir() and adir.name.startswith("MP_"):
                        pairs.append((adir, f"{remote}/caches/{split}/{adir.name}"))
            elif direction == "pull":
                pairs.append((sdir, f"{remote}/caches/{split}"))

    for local_p, rem_p in pairs:
        if direction == "push":
            if not local_p.exists():
                continue
            cmd = [rclone, "copy", str(local_p), rem_p, "--transfers", "8", "--checkers", "16", "--fast-list"]
            if local_p.is_file():
                cmd = [rclone, "copyto", str(local_p), rem_p]
        else:
            if local_p.suffix == ".md":
                local_p.parent.mkdir(parents=True, exist_ok=True)
                cmd = [rclone, "copyto", rem_p, str(local_p)]
            else:
                local_p.mkdir(parents=True, exist_ok=True)
                cmd = [rclone, "copy", rem_p, str(local_p), "--transfers", "8", "--checkers", "16", "--fast-list"]
        print(f"  $ {' '.join(cmd)}", flush=True)
        r = subprocess.run(cmd, check=False)
        if r.returncode != 0:
            print(f"  [WARN] rclone exited {r.returncode} for {rem_p}", flush=True)
    print("=== Google Drive sync complete ===", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Parallel caching & Google Drive checkpoint sync.")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Print & save portable checkpoint completion status.")

    pt = sub.add_parser("cache-tune", help="Parallelize independent tune arm caching across N workers.")
    pt.add_argument("--workers", type=int, default=3)
    pt.add_argument("--include-fp32", action="store_true")

    pf = sub.add_parser("cache-test-frozen", help="Parallelize frozen test-320 caching via frame sharding.")
    pf.add_argument("--manifest", required=True)
    pf.add_argument("--workers", type=int, default=4)
    pf.add_argument("--allow-test", action="store_true")

    ps = sub.add_parser("sync-drive", help="Push/pull results, manifests, RESULTS.md, and MP_* caches to Google Drive.")
    ps.add_argument("--direction", choices=("push", "pull"), required=True)
    ps.add_argument("--remote", default=DEFAULT_DRIVE_REMOTE)
    ps.add_argument("--include-caches", action="store_true", help="Also sync MP_* per-frame .npz caches for resume-anywhere.")

    args = p.parse_args(argv)
    if args.cmd == "status":
        cmd_status(args)
    elif args.cmd == "cache-tune":
        cmd_cache_tune(args)
    elif args.cmd == "cache-test-frozen":
        cmd_cache_test_frozen(args)
    elif args.cmd == "sync-drive":
        cmd_sync_drive(args)


if __name__ == "__main__":
    main()
