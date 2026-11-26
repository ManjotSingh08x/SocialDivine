#!/usr/bin/env python3
"""Convert the fine-tuned DINOv3 checkpoint (fine_tuning/, torch.save format) to safetensors.

    python3 convert_finetuned.py SRC.pt OUT.safetensors

The checkpoint holds only the trainable weights, 101 float32 tensors (2.4 M parameters): the LoRA adapters
(backbone.layer.N.attention.{q,v}_proj.lora_{A,B}), the projection head (head.net.{0,2}.*) and logit_scale. They
apply on top of DINOv3 ViT-L/16 LVD-1689M (submission/models/dinov3). The training config, the epoch, the
validation metrics and the source sha256 go into the safetensors metadata (strings; config and metrics as JSON),
and into OUT.json for reading. Every tensor is checked to round-trip exactly.
Loaders: scripts/gpu_ablations/4-1_text_finetune_retrieval.py, zero_shot_mean_ranking/tools/dinov3/ft_two_tower.py.
"""
import hashlib
import json
import sys

import torch
from safetensors.torch import load_file, save_file


def main():
    src, out = sys.argv[1], sys.argv[2]
    sha = hashlib.sha256(open(src, "rb").read()).hexdigest()
    ck = torch.load(src, map_location="cpu", weights_only=False)
    sd = {k: v.contiguous() for k, v in ck["model"].items()}
    meta = {"format": "socialdivine-finetuned-dinov3-lora-v1", "source_sha256": sha,
            "base_model": "facebook/dinov3-vitl16-pretrain-lvd1689m (submission/models/dinov3)",
            "epoch": str(ck.get("epoch")), "config": json.dumps(ck["config"]), "metrics": json.dumps(ck.get("metrics", {}))}
    save_file(sd, out, metadata=meta)
    back = load_file(out)
    assert set(back) == set(sd) and all(torch.equal(back[k], sd[k]) for k in sd), "round trip failed"
    info = {**{k: v for k, v in meta.items() if k not in ("config", "metrics")}, "config": ck["config"],
            "metrics": ck.get("metrics", {}), "tensors": len(sd), "parameters": int(sum(v.numel() for v in sd.values())),
            "safetensors_sha256": hashlib.sha256(open(out, "rb").read()).hexdigest()}
    json.dump(info, open(out.rsplit(".", 1)[0] + ".json", "w"), indent=1)
    print(f"{out}: {len(sd)} tensors, {info['parameters']} parameters, round trip exact; sha256 {info['safetensors_sha256']}")


if __name__ == "__main__":
    main()
