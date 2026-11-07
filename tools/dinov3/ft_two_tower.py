"""Load the fine-tuned two-tower RGB/thermal DINOv3 checkpoint (best.pt / last.pt) for zero-shot retrieval.

Checkpoint layout (written by the RGB-thermal contrastive training run):
  model["backbones.rgb.*"], model["backbones.thermal.*"]  Hugging Face Dinov3ViTModel weights, but ONLY the
      last `num_trainable_blocks` blocks (layer.20-23 for ViT-L) and the final norm. Frozen blocks, patch
      embedding and RoPE are not saved, so each tower = pretrained `model_id` + these weights on top.
  model["rgb_head.net.{0,2}.*"], model["thermal_head.net.{0,2}.*"]  Linear(1024, 1024) -> act -> Linear(1024, 512)
  model["logit_scale"]  CLIP temperature, irrelevant for ranking.
  config  the training config.yaml (model / data / train), used here for model_id, image size and normalisation.

Towers: IR / thermal query -> thermal backbone + thermal_head; EO / satellite tile -> rgb backbone + rgb_head.

ASSUMPTIONS (the training code is not in this repo; check them against it):
  * pooling into the head: CLS token after the final norm (pooler_output). Both are returned:
    "cls" = head(CLS), "mean" = head(mean of patch tokens). If training pooled CLS, "cls" is the real number.
  * head activation net.1 = GELU (no parameters, so it cannot be read from the checkpoint). --ft-act relu if not.
  * thermal input: grey image -> per-image percentile stretch (data.thermal.p_low/p_high) -> [0, 1]
    -> (x - thermal.mean) / thermal.std -> replicated to 3 channels (the frozen patch embedding is 3-channel).
  * RGB input: [0, 1] -> ImageNet mean / std from data.rgb_mean / rgb_std.
"""

from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

ACTS = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU}


class Head(nn.Module):
    def __init__(self, d_in, d_hidden, d_out, act):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_hidden), ACTS[act](), nn.Linear(d_hidden, d_out))

    def forward(self, x):
        return self.net(x)


def remap_keys(ckpt_sd, model_sd, src):
    """Match checkpoint keys to this transformers version's key names.

    The checkpoint was saved with one transformers version (keys like 'layer.20.attention.q_proj.weight');
    another version may nest the same tensors under a prefix (e.g. 'model.layer.20...'). Each checkpoint key is
    matched to the unique model key equal to it or ending in '.' + key, with the same shape. Anything that does
    not match exactly once is an error, with the model's own key names printed for comparison.
    """
    out, bad = {}, []
    for k, v in ckpt_sd.items():
        if k in model_sd and model_sd[k].shape == v.shape:
            out[k] = v
            continue
        cands = [mk for mk in model_sd if mk.endswith("." + k) and model_sd[mk].shape == v.shape]
        if len(cands) > 1:  # prefer the shortest prefix (e.g. top-level 'norm' over a nested one)
            cands.sort(key=len)
            cands = cands[:1] if len(cands[0]) < len(cands[1]) else cands
        if len(cands) == 1:
            out[cands[0]] = v
        else:
            bad.append((k, tuple(v.shape), cands))
    if bad:
        sample = [f"{mk} {tuple(model_sd[mk].shape)}" for mk in model_sd
                  if any(s in mk for s in (".20.", ".23.", "norm"))][:40]
        raise ValueError(
            f"{len(bad)} checkpoint keys could not be matched to {src} (transformers key names differ).\n"
            f"  unmatched (key, shape, candidates): {bad[:5]}\n"
            f"  model keys for comparison:\n    " + "\n    ".join(sample))
    renamed = sum(k not in ckpt_sd for k in out)
    if renamed:
        ex = next(k for k in out if k not in ckpt_sd)
        print(f"  remapped {renamed} checkpoint keys to this transformers version's names (e.g. {ex})", flush=True)
    return out


def load_checkpoint(path):
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    if "model" not in ck or "config" not in ck:
        raise ValueError(f"{path} is not a two-tower checkpoint (expected keys 'model' and 'config').")
    return ck


class FinetunedTower:
    """One tower (modality 'rgb' or 'thermal'): pretrained DINOv3 + fine-tuned last blocks/norm + projection head."""

    def __init__(self, ckpt, modality, device, dtype, base_src=None, local_files_only=False, act="gelu"):
        from transformers import AutoModel
        assert modality in ("rgb", "thermal")
        self.modality, self.device, self.dtype = modality, device, dtype
        self.cfg = ckpt["config"]
        mcfg, dcfg = self.cfg["model"], self.cfg["data"]
        sd = ckpt["model"]

        src = base_src or mcfg["model_id"]
        self.backbone = AutoModel.from_pretrained(src, dtype=torch.float32, local_files_only=local_files_only)
        prefix = f"backbones.{modality}."
        bb = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        if not bb:
            raise ValueError(f"No '{prefix}*' weights in the checkpoint.")
        bb = remap_keys(bb, self.backbone.state_dict(), src)
        missing, unexpected = self.backbone.load_state_dict(bb, strict=False)
        assert not unexpected, unexpected[:3]
        n_loaded = len(bb)
        n_total = len(self.backbone.state_dict())
        print(f"  [{modality}] base {src}: loaded {n_loaded}/{n_total} backbone tensors from checkpoint "
              f"(rest pretrained, frozen during fine-tuning)", flush=True)

        hp = f"{modality}_head."
        hsd = {k[len(hp):]: v for k, v in sd.items() if k.startswith(hp)}
        w0, w2 = hsd["net.0.weight"], hsd["net.2.weight"]
        self.head = Head(w0.shape[1], w0.shape[0], w2.shape[0], act)
        self.head.load_state_dict(hsd, strict=True)

        self.backbone = self.backbone.to(device, dtype).eval()
        self.head = self.head.to(device, dtype).eval()
        self.n_skip = 1 + (getattr(self.backbone.config, "num_register_tokens", 0) or 0)

        if modality == "rgb":
            self.mean = np.asarray(dcfg["rgb_mean"], np.float32)
            self.std = np.asarray(dcfg["rgb_std"], np.float32)
        else:
            th = dcfg["thermal"]
            self.th = th
            self.mean = np.full(3, th["mean"], np.float32)
            self.std = np.full(3, th["std"], np.float32)
        self.default_size = int(dcfg.get("image_size", 224))

    def _prep(self, img, size_hw):
        """img: HxW or HxWxC uint8/uint16/float numpy array -> normalised 3xHxW float32."""
        h, w = size_hw
        a = np.asarray(img)
        if self.modality == "rgb":
            if a.ndim == 2:
                a = np.repeat(a[..., None], 3, 2)
            a = np.asarray(Image.fromarray(a[..., :3].astype(np.uint8)).resize((w, h), Image.BILINEAR),
                           np.float32) / 255.0
        else:
            g = a[..., 0] if a.ndim == 3 else a
            g = g.astype(np.float32)
            th = self.th
            if th.get("norm_mode", "percentile") == "percentile":
                lo, hi = np.percentile(g, [th["p_low"], th["p_high"]])
            else:
                lo, hi = th["fixed_min"], th["fixed_max"]
            g = np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1)
            g = np.asarray(Image.fromarray(g).resize((w, h), Image.BILINEAR), np.float32)
            a = np.repeat(g[..., None], 3, 2)
        a = (a - self.mean) / self.std
        return a.transpose(2, 0, 1)

    @torch.inference_mode()
    def encode(self, images, size_hw=None):
        """Return (head(CLS), head(mean patch tokens)) as float32 numpy arrays, each (B, embed_dim)."""
        size_hw = size_hw or (self.default_size, self.default_size)
        x = torch.from_numpy(np.stack([self._prep(im, size_hw) for im in images])).to(self.device, self.dtype)
        tokens = self.backbone(pixel_values=x).last_hidden_state  # final norm already applied
        cls = self.head(tokens[:, 0]).float()
        mean = self.head(tokens[:, self.n_skip:].mean(1)).float()
        return cls.cpu().numpy(), mean.cpu().numpy()

    def close(self):
        del self.backbone, self.head
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def load_image_for(modality, path):
    """RGB tiles as RGB uint8; thermal queries as single-channel (16-bit kept if the file is 16-bit)."""
    im = Image.open(path)
    if modality == "rgb":
        return np.asarray(im.convert("RGB"))
    a = np.asarray(im)
    return a[..., 0] if a.ndim == 3 else a


def label(ckpt_path):
    return f"dinov3_l16_ft-{Path(ckpt_path).stem}"
