#!/usr/bin/env python3
"""Fold the fine-tuned LoRA (fine_tuning/, run 20261107-172737 best.pt) into DINOv3 and write a models/dinov3 folder.

    python3 merge_lora.py BASE_DINOV3_DIR BEST_PT OUT_DIR

W <- W + (alpha / r) * B @ A for every backbone q/v projection (as fine_tuning/ and
zero_shot_mean_ranking/tools/dinov3/ft_two_tower.py do). The head is not used: retrieval uses the CLS token,
which carries the fine-tuning gain (fine_tuning/finetune.md section 6). OUT_DIR gets model.safetensors,
config.json, preprocessor_config.json, LICENSE.md and finetune.json; the last switches DinoEncoder to the
fine-tuned input preprocessing (sd/models.py).
"""
import hashlib
import json
import os
import shutil
import sys

import torch
from transformers import AutoModel

CKPT_SHA = "55eb46dc700904101d55aef1c9598b78bbcfa251a17926f4e9c593191dab47f8"


def main(base, ckpt, out):
    sha = hashlib.sha256(open(ckpt, "rb").read()).hexdigest()
    if sha != CKPT_SHA:
        sys.exit(f"{ckpt}: sha256 {sha} is not the 20261107-172737 best.pt")
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd, cfg = ck["model"], ck["config"]
    lora = cfg["model"]["lora"]
    r, alpha = lora["rank"], lora["alpha"]
    scale = alpha / (r ** 0.5) if lora.get("use_rslora") else alpha / r

    model = AutoModel.from_pretrained(base, dtype=torch.float32, local_files_only=True)
    msd = model.state_dict()
    lo = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
    pairs = sorted({k[:-len(".lora_A")] for k in lo if k.endswith(".lora_A")})
    other = [k for k in lo if not k.endswith((".lora_A", ".lora_B"))]
    if other:
        sys.exit(f"unexpected non-LoRA backbone tensors in the checkpoint: {other[:5]}")
    new = {}
    for p in pairs:
        key = f"{p}.weight"
        if key not in msd:  # another transformers version nests the names: match the unique suffix
            cands = [mk for mk in msd if mk.endswith("." + key)]
            if len(cands) != 1:
                sys.exit(f"cannot place {key}: {cands[:3]}")
            key = cands[0]
        A, B = lo[f"{p}.lora_A"].float(), lo[f"{p}.lora_B"].float()
        if A.shape[0] != r or B.shape[1] != r:
            sys.exit(f"{p}: LoRA rank {A.shape[0]}/{B.shape[1]} != config rank {r}")
        new[key] = msd[key].float() + scale * (B @ A)
    if len(new) != 48:
        sys.exit(f"expected 48 merged matrices (24 blocks x q, v), got {len(new)}")
    delta = max((new[k] - msd[k].float()).abs().max().item() for k in new)  # before the load: msd shares storage
    if delta == 0:
        sys.exit("the LoRA adapters are all zero: nothing to merge")
    missing, unexpected = model.load_state_dict(new, strict=False)
    if unexpected:
        sys.exit(f"unexpected keys: {unexpected[:3]}")

    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    for f in ("preprocessor_config.json", "LICENSE.md"):
        if os.path.isfile(os.path.join(base, f)):
            shutil.copy2(os.path.join(base, f), out)
    d = cfg["data"]
    meta = {
        "what": "DINOv3 ViT-L/16 LVD-1689M with the team's LoRA (fine_tuning/, run 20261107-172737 best.pt) merged "
                "into the q/v projections; read by sd/models.py DinoEncoder",
        "checkpoint_sha256": sha, "epoch": ck.get("epoch"), "val_metrics": ck.get("metrics"),
        "lora": {"rank": r, "alpha": alpha, "scale": scale, "merged_matrices": len(new)},
        "image_size": int(d["image_size"]),
        "thermal": {k: d["thermal"][k] for k in ("p_low", "p_high", "mean", "std")},
    }
    with open(os.path.join(out, "finetune.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"merged {len(new)} matrices (scale {scale}, max |delta W| {delta:.4g}), epoch {ck.get('epoch')}, "
          f"val {ck.get('metrics')}; image_size {meta['image_size']}, thermal {meta['thermal']} -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
