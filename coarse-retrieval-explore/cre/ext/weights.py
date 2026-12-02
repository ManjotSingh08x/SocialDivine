"""Read and verify local external-encoder checkpoint bundles."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_weights(path: str, processed_dir: str) -> tuple[str, str]:
    """Verify bundled weights and reassemble split checkpoints into the processed cache."""
    source = Path(path)
    manifest = source.parent / "MANIFEST.json"
    expected = None
    if manifest.is_file():
        expected = json.loads(manifest.read_text(encoding="utf-8")).get("sha256", {}).get(source.name)
    if source.is_file():
        actual = sha256(source)
        if expected and actual != expected:
            raise ValueError(f"{source}: SHA-256 differs from {manifest}")
        return str(source), actual

    parts = sorted(source.parent.glob(source.name + ".part_*"))
    if not parts or not expected:
        raise FileNotFoundError(f"checkpoint {source} or split parts plus {manifest.name} missing")
    cache = Path(processed_dir) / "checkpoints" / expected
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / source.name
    if target.is_file() and sha256(target) == expected:
        return str(target), expected
    digest = hashlib.sha256()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as out:
            temporary = Path(out.name)
            for part in parts:
                with part.open("rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        out.write(chunk)
                        digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"{source}: reassembled SHA-256 differs from {manifest}")
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return str(target), expected
