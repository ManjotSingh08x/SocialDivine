#!/usr/bin/env python3
"""Check every model in models/: sha256 against the known values, then load each one offline (CPU, no network).

    HF_HUB_OFFLINE=1 python3 check_models.py [MODELS_DIR] [--no-load]

Build models (used by code/run): dinov3/, xoftr/weights_xoftr_640.ckpt.
Ablation-only models: xoftr/weights_xoftr_840.ckpt, finetuned/*.safetensors, encoders/<key>/ (MANIFEST.json holds
their revisions and sha256). Prints one line per model; exits 1 if anything is missing, differs or fails to load.
"""
import argparse
import hashlib
import json
import os
import sys

KNOWN = {  # file -> sha256
    "dinov3/model.safetensors": "dcb2e45127cccbf1601e",
    "xoftr/weights_xoftr_640.ckpt": "6e7f24e553f76746ef49",
    "xoftr/weights_xoftr_840.ckpt": "9b56ca3baa58201031ac",
    "finetuned/dinov3_l16_lora_20261107-172737.safetensors": "36da7ede9cee57aba0c7",
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="?", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
    ap.add_argument("--no-load", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    M = os.path.abspath(a.models)
    bad = []

    def report(name, ok, msg):
        print(f"{'OK  ' if ok else 'FAIL'} {name:55s} {msg}", flush=True)
        if not ok:
            bad.append(name)

    for rel, want in KNOWN.items():
        p = os.path.join(M, rel)
        if not os.path.isfile(p):
            report(rel, False, "missing")
            continue
        got = sha(p)
        report(rel, got.startswith(want), f"sha256 {got[:20]}" + ("" if got.startswith(want) else f" (expected {want})"))
    man_path = os.path.join(M, "encoders", "MANIFEST.json")
    man = json.load(open(man_path)) if os.path.isfile(man_path) else {}
    if not man:
        report("encoders/MANIFEST.json", False, "missing")
    for key, info in sorted(man.items()):
        d = os.path.join(M, "encoders", key)
        for f, meta in info["files"].items():
            p = os.path.join(d, f)
            ok = os.path.isfile(p) and os.path.getsize(p) == meta["bytes"] and (f != "model.safetensors" or sha(p) == meta["sha256"])
            if not ok or f == "model.safetensors":
                report(f"encoders/{key}/{f}", ok, f"{meta['bytes'] / 1e6:.0f} MB" if ok else "missing or differs from MANIFEST")
    if a.no_load:
        return 1 if bad else 0

    import torch
    from safetensors import safe_open
    from transformers import AutoModel
    for key in sorted(man) + ["dinov3"]:
        d = os.path.join(M, "encoders", key) if key != "dinov3" else os.path.join(M, "dinov3")
        try:
            m = AutoModel.from_pretrained(d, local_files_only=True)
            n = sum(p.numel() for p in m.parameters())
            report(f"load {os.path.relpath(d, M)}", True, f"{type(m).__name__}, {n / 1e6:.1f} M parameters, offline")
            del m
        except Exception as e:  # noqa: BLE001
            report(f"load {os.path.relpath(d, M)}", False, f"{type(e).__name__}: {str(e)[:120]}")
    for rel in ("xoftr/weights_xoftr_640.ckpt", "xoftr/weights_xoftr_840.ckpt"):
        try:
            st = torch.load(os.path.join(M, rel), map_location="cpu", weights_only=False)
            st = st.get("state_dict", st)
            report(f"load {rel}", len(st) > 100, f"{len(st)} tensors")
        except Exception as e:  # noqa: BLE001
            report(f"load {rel}", False, f"{type(e).__name__}: {str(e)[:120]}")
    ft = os.path.join(M, "finetuned", "dinov3_l16_lora_20261107-172737.safetensors")
    try:
        with safe_open(ft, framework="pt") as f:
            keys, meta = list(f.keys()), f.metadata()
        cfg = json.loads(meta["config"])
        report("load finetuned adapter", len(keys) == 101 and cfg["model"]["lora"]["rank"] == 8,
               f"{len(keys)} tensors, LoRA rank {cfg['model']['lora']['rank']}, epoch {meta.get('epoch')}")
    except Exception as e:  # noqa: BLE001
        report("load finetuned adapter", False, f"{type(e).__name__}: {str(e)[:120]}")
    print(f"\n{'ALL MODELS OK' if not bad else 'PROBLEMS: ' + ', '.join(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
