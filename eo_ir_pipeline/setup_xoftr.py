#!/usr/bin/env python3
"""Download XoFTR (cross-modal visible-thermal matcher) and its pretrained weights, once, for offline use.

What this sets up (under --root, default: xoftr_assets/ next to this script; git-ignored):

    XoFTR/                         OnderT/XoFTR repo, pinned commit (provides src.xoftr)
    weights/weights_xoftr_640.ckpt official checkpoint (authors' Google Drive folder, or --checkpoint)
    xoftr_config.json              paths, commit and checkpoint SHA-256 used by xoftr_match.py

xoftr_match.py only reads local paths, so matching runs without network access.

Usage:
    python setup_xoftr.py                                  # clone + download + write config
    python setup_xoftr.py --install-deps                   # also pip-install yacs, einops, gdown
    python setup_xoftr.py --checkpoint /path/to/weights_xoftr_640.ckpt   # use a manually downloaded file
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

XOFTR_REPO = "https://github.com/OnderT/XoFTR.git"
XOFTR_COMMIT = "e0fbea431b30be9742effbf5577c90aa8eb938f9"
WEIGHTS_FOLDER = "https://drive.google.com/drive/folders/1RAI243OHuyZ4Weo1NiTy280bCE_82s4q"  # authors' release
CHECKPOINT_NAME = "weights_xoftr_640.ckpt"
# The notebook's versions; XoFTR's own requirements pin old Lightning/torch, which inference does not need.
DEPS = ["yacs>=0.1.8", "einops>=0.6,<0.9", "gdown>=5,<6"]


def run(cmd, **kwargs):
    print("+", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True, **kwargs)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clone_repo(repo_dir):
    if (repo_dir / ".git").is_dir():
        print(f"[repo] {repo_dir} already exists")
    else:
        run(["git", "clone", XOFTR_REPO, str(repo_dir)])
    run(["git", "-C", str(repo_dir), "checkout", "--quiet", XOFTR_COMMIT])


def get_checkpoint(weights_dir, manual):
    target = weights_dir / CHECKPOINT_NAME
    if manual is not None:
        if not manual.is_file():
            sys.exit(f"--checkpoint {manual} does not exist")
        if manual.resolve() != target.resolve():
            shutil.copy2(manual, target)
        return target
    hits = sorted(weights_dir.rglob(CHECKPOINT_NAME))
    if hits:
        print(f"[weights] already present at {hits[0]}")
        return hits[0]
    import gdown

    # The folder holds the 640 and 840 checkpoints; downloads both once, as the notebook does.
    print(f"[weights] downloading {WEIGHTS_FOLDER} ...")
    gdown.download_folder(url=WEIGHTS_FOLDER, output=str(weights_dir) + "/", quiet=False, remaining_ok=True)
    hits = sorted(weights_dir.rglob(CHECKPOINT_NAME))
    if not hits:
        sys.exit("Google Drive download failed. Download weights_xoftr_640.ckpt from the XoFTR README "
                 "and rerun with --checkpoint PATH.")
    return hits[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "xoftr_assets",
                        help="Folder to set everything up in (default: xoftr_assets/ next to this script)")
    parser.add_argument("--checkpoint", type=Path, help="Use this local weights_xoftr_640.ckpt instead of downloading")
    parser.add_argument("--install-deps", action="store_true", help="pip-install " + " ".join(DEPS))
    args = parser.parse_args()

    root = args.root.resolve()
    weights_dir = root / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = root / "XoFTR"

    if args.install_deps:
        run([sys.executable, "-m", "pip", "install", *DEPS])
    clone_repo(repo_dir)
    checkpoint = get_checkpoint(weights_dir, args.checkpoint)

    manifest = {
        "repo_dir": str(repo_dir),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256(checkpoint),
        "xoftr_commit": XOFTR_COMMIT,
    }
    manifest_path = root / "xoftr_config.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[config] wrote {manifest_path}")
    print("\nDone. After stage 1 (and optionally stage 2), match with:\n"
          "  python xoftr_match.py --frame /path/to/stage1_output/<frame>")


if __name__ == "__main__":
    main()
