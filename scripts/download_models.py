#!/usr/bin/env python3
"""Download, copy, and SHA-256 verify Thermal-GeoLoc model weights against models/manifest.json.

Examples:
    # Verify existing local models offline
    python3 scripts/download_models.py --models-dir models --verify-only

    # Sync required weights from a local directory mirror
    python3 scripts/download_models.py --source /path/to/model_mirror --models-dir models

    # Download required + optional weights from an HTTP(S) base URL
    python3 scripts/download_models.py --source https://example.com/models --models-dir models --include-optional
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_MANIFEST = _REPO_ROOT / "models" / "manifest.json"


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file_hash(path: Path, entry: Dict[str, Any]) -> Tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    expected_full = entry.get("sha256")
    expected_prefix = entry.get("sha256_prefix")
    if not expected_full and not expected_prefix:
        return True, f"{path.stat().st_size / (1024 * 1024):.1f} MiB"
    got = compute_sha256(path)
    if expected_full:
        ok = got.lower() == str(expected_full).lower()
        msg = f"sha256={got[:12]}..." if ok else f"mismatch (got {got[:12]}, expected {expected_full[:12]})"
        return ok, msg
    ok = got.lower().startswith(str(expected_prefix).lower())
    msg = f"sha256={got[:12]}..." if ok else f"mismatch (got {got[:12]}, expected prefix {expected_prefix})"
    return ok, msg


def verify_directory_entry(dir_path: Path, entry: Dict[str, Any]) -> Tuple[bool, str]:
    if not dir_path.is_dir():
        return False, "missing directory"
    pattern = str(entry.get("glob", "*"))
    matches = [p for p in dir_path.glob(pattern) if p.is_file()]
    if not matches:
        return False, f"no files matching {pattern!r} found"
    return True, f"{len(matches)} file(s)"


def _is_url(source: str) -> bool:
    low = source.strip().lower()
    return low.startswith("http://") or low.startswith("https://")


def _download_url(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "thermal-geoloc-download-models/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
        os.replace(part, dst)
    except Exception:
        if part.exists():
            part.unlink()
        raise


def _copy_local_file(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"Source file not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return
    part = dst.with_name(dst.name + ".part")
    try:
        shutil.copy2(src, part)
        os.replace(part, dst)
    except Exception:
        if part.exists():
            part.unlink()
        raise


def _copy_local_dir(src_dir: Path, dst_dir: Path, glob_pat: Optional[str] = None) -> int:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    if glob_pat:
        items = [p for p in src_dir.glob(glob_pat) if p.is_file()]
    else:
        items = [p for p in src_dir.rglob("*") if p.is_file()]
    for src_f in items:
        rel = src_f.relative_to(src_dir)
        _copy_local_file(src_f, dst_dir / rel)
        copied += 1
    return copied


def sync_entry(
    entry: Dict[str, Any],
    source: str,
    models_dir: Path,
    *,
    overwrite: bool = False,
) -> Tuple[bool, str]:
    rel_path = str(entry["path"])
    entry_type = str(entry.get("type", "file"))
    dst = models_dir / rel_path

    if entry_type == "directory":
        if not overwrite:
            ok, msg = verify_directory_entry(dst, entry)
            if ok:
                return True, f"already present ({msg})"
        if _is_url(source):
            return False, (
                "directory artifacts (e.g. regional Copernicus DEM tiles) must be copied from a local "
                "directory or fetched per operating region; see models/README.md"
            )
        src_dir = Path(source).expanduser() / rel_path
        if not src_dir.is_dir():
            return False, f"source directory not found: {src_dir}"
        n_copied = _copy_local_dir(src_dir, dst, glob_pat=entry.get("glob"))
        ok, msg = verify_directory_entry(dst, entry)
        return ok, f"copied {n_copied} file(s) ({msg})" if ok else msg

    # File entry (optionally belonging to a Hugging Face model directory like dinov3/)
    if not overwrite and dst.is_file():
        ok, msg = verify_file_hash(dst, entry)
        if ok:
            return True, f"cached ({msg})"

    if _is_url(source):
        base = source.rstrip("/")
        url = f"{base}/{rel_path.lstrip('/')}"
        try:
            _download_url(url, dst)
        except urllib.error.URLError as exc:
            return False, f"download failed ({exc})"
        except Exception as exc:
            return False, f"download error ({exc})"
    else:
        src_root = Path(source).expanduser()
        dir_rel = entry.get("directory")
        if dir_rel and (src_root / dir_rel).is_dir():
            try:
                _copy_local_dir(src_root / dir_rel, models_dir / dir_rel)
            except Exception as exc:
                return False, f"directory copy failed ({exc})"
        else:
            src_f = src_root / rel_path
            try:
                _copy_local_file(src_f, dst)
            except Exception as exc:
                return False, f"copy failed ({exc})"

    return verify_file_hash(dst, entry)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Sync and SHA-256 verify Thermal-GeoLoc model weights against models/manifest.json."
    )
    ap.add_argument(
        "--manifest",
        default=str(_DEFAULT_MANIFEST),
        help="Path to models/manifest.json (default: models/manifest.json)",
    )
    ap.add_argument(
        "--source",
        default=None,
        help="Local mirror directory or HTTP(S) base URL mirroring the models/ layout",
    )
    ap.add_argument(
        "--models-dir",
        default=str(_REPO_ROOT / "models"),
        help="Destination directory for model weights (default: models)",
    )
    ap.add_argument(
        "--include-optional",
        action="store_true",
        help="Include optional alternative backend models (MixVPR, DINOv3, XoFTR, MINIMA)",
    )
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing files in --models-dir without copying or downloading",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-copy or re-download files even if they already exist and pass SHA-256 verification",
    )
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    manifest_path = Path(args.manifest).expanduser().resolve()
    if not manifest_path.is_file():
        print(f"ERROR: manifest not found: {manifest_path}", file=sys.stderr)
        return 2

    if not args.verify_only and not args.source:
        print(
            "ERROR: specify --source <local-dir-or-base-url> to sync weights, or pass --verify-only.",
            file=sys.stderr,
        )
        return 2

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("models") or []
    models_dir = Path(args.models_dir).expanduser().resolve()
    models_dir.mkdir(parents=True, exist_ok=True)

    selected = [e for e in entries if e.get("required", False) or args.include_optional]
    failures: List[str] = []

    print(f"Manifest   : {manifest_path}")
    print(f"Models dir : {models_dir}")
    print(f"Mode       : {'verify-only' if args.verify_only else f'sync from {args.source}'}")
    print("-" * 88)

    for entry in selected:
        eid = str(entry["id"])
        rel = str(entry["path"])
        req_tag = "REQ" if entry.get("required", False) else "OPT"
        entry_type = str(entry.get("type", "file"))

        if args.verify_only:
            target = models_dir / rel
            if entry_type == "directory":
                ok, msg = verify_directory_entry(target, entry)
            else:
                ok, msg = verify_file_hash(target, entry)
        else:
            ok, msg = sync_entry(entry, str(args.source), models_dir, overwrite=bool(args.overwrite))

        status = "OK  " if ok else "FAIL"
        print(f"{status} [{req_tag}] {eid:18s} {rel:38s} {msg}")
        if not ok:
            failures.append(eid)

    print("-" * 88)
    if failures:
        print(f"Incomplete or mismatched artifacts: {', '.join(failures)}")
        return 1
    print(f"All {len(selected)} selected artifact(s) verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
