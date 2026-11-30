#!/usr/bin/env python3
"""Does the fine-tuned DINOv3 (fine_tuning/, shared LoRA + head) help OUR retrieval? (experiment, not part of serve)

Our protocol, unlike fine_tuning/repro_tile_retrieval.sh (raw dev set, colour tiles, in-sample centring):
  frames   the 440 held-out frames of the offset dev set (prior moved up to 5 km); right tile and candidate tiles
           from WORK/emb_heldout.npz (4-4_table_8_descriptor_centring.py embed: the deployed index rows inside the deployed search disc)
  tiles    the deployed index rows (preprocess/tiles.npy), rendered grey as code/preprocess does (deployed), and in
           colour from bands 1-3 (3-2_text_tile_bands.py renderer; the modality the model was trained on)
  centring tile mean per level over all its tiles (map-derived), thermal mean over the 60 tuning frames (WORK/ds_tune)
  anchor   the deployed descriptors (preprocess/tokens.npy + emb_heldout.npz query tokens): must give
           WORK/results/retrieval.md (R@8 27.3 % raw, 33.6 % centred)
Fine-tuned inputs as in fine_tuning/ and zero_shot_mean_ranking/tools/dinov3/ft_two_tower.py (copied here, no
import across folders): query = sd.query.prepare with the checkpoint's stretch (1-99 %, once, as in training), the 256 x 256
north-up preview /255, (x - 0.478) / 0.2604, 3 channels; tile = [0, 1], ImageNet mean/std; both resized to 224 (the trained size); bf16 on the GPU.
Descriptors: "head" = L2(head(CLS)) (512-d, what training optimised) and "cls" = L2(CLS) (1024-d, LoRA backbone).

    python3 A-2_appendix_finetune_retrieval.py [--ckpt submission/models/finetuned/dinov3_l16_lora_20261109-235648.safetensors] [--out WORK/results/finetune_eval]
Env: SD_MAP, SD_MODELS, SD_PREPROCESS as for the solution (run_all.sh sets them); FI_WORK.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))  # repo root
WORK = os.environ.get("FI_WORK", os.path.join(ROOT, "refdata", "final_ironing"))  # data + results (git-ignored)
sys.path.insert(0, os.path.join(ROOT, "submission", "code"))
sys.path.insert(0, HERE)
from sd import settings  # noqa: E402
from sd.mapsrc import MapSet, load_index  # noqa: E402
from sd.query import prepare  # noqa: E402
from sibling import load  # noqa: E402
C = load("4-4_table_8_descriptor_centring.py", "centring")  # ranks(), the same rank rule as retrieval.md

KS = (1, 8, 16, 32)
CKPT_SHA = {"fd51308dd6fdfc001a9eee73dc933be9ad90b09c36c3630fda7cd8bd5f7959a6",   # run 20261109-235648 best.pt
            "10296786572500e2da5e5e96fd3d7da614d1f91df5ce75a71b62f312ff513ba3"}   # the same, as shipped safetensors
CKPT_DEFAULT = os.path.join(ROOT, "submission", "models", "finetuned", "dinov3_l16_lora_20261109-235648.safetensors")


# ---- fine-tuned model (from zero_shot_mean_ranking/tools/dinov3/ft_two_tower.py, shared_lora layout) ----------
class Head(torch.nn.Module):
    def __init__(self, d_in, d_hidden, d_out):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d_in, d_hidden), torch.nn.GELU(), torch.nn.Linear(d_hidden, d_out))

    def forward(self, x):
        return self.net(x)


def read_checkpoint(path):
    """{"model": state dict, "config", "epoch", "metrics"} from the fine-tuned checkpoint: the shipped safetensors
    (submission/models/finetuned/*.safetensors, metadata holds config/epoch/metrics), the original torch.save file, or
    that file unzipped into a folder (data.pkl inside; re-packed in memory, as torch.load needs the archive)."""
    if os.path.isdir(path):
        import io
        import zipfile
        if not os.path.isfile(os.path.join(path, "data.pkl")):
            raise FileNotFoundError(f"{path}: a folder without data.pkl is not an unzipped torch checkpoint")
        buf, top = io.BytesIO(), os.path.basename(os.path.normpath(path))
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
            for d, _, files in sorted(os.walk(path)):
                for fn in sorted(files):
                    p = os.path.join(d, fn)
                    info = zipfile.ZipInfo(f"{top}/{os.path.relpath(p, path)}", (1980, 1, 1, 0, 0, 0))  # unzip leaves 1979 dates
                    with open(p, "rb") as fh:
                        z.writestr(info, fh.read())
        buf.seek(0)
        return torch.load(buf, map_location="cpu", weights_only=False)
    with open(path, "rb") as f:
        head = f.read(16)
    if head[:2] == b"PK":  # torch.save zip
        return torch.load(path, map_location="cpu", weights_only=False)
    from safetensors import safe_open
    from safetensors.torch import load_file
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
    return {"model": load_file(path), "config": json.loads(meta["config"]), "epoch": meta.get("epoch"),
            "metrics": json.loads(meta.get("metrics", "{}"))}


def load_finetuned(ckpt_path, base_dir, device, dtype):
    from transformers import AutoModel
    ck = read_checkpoint(ckpt_path)
    sd, cfg = ck["model"], ck["config"]
    lora = cfg["model"]["lora"]
    r, alpha = lora["rank"], lora["alpha"]
    scale = alpha / (r ** 0.5) if lora.get("use_rslora") else alpha / r
    bb = AutoModel.from_pretrained(base_dir, dtype=torch.float32, local_files_only=True)
    msd = bb.state_dict()
    lo = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
    pairs = sorted({k[:-len(".lora_A")] for k in lo if k.endswith(".lora_A")})
    new = {}
    for p in pairs:
        key = f"{p}.weight"
        if key not in msd:  # another transformers version nests the names: match the unique suffix
            cands = [mk for mk in msd if mk.endswith("." + key)]
            assert len(cands) == 1, (key, cands[:3])
            key = cands[0]
        new[key] = msd[key].float() + scale * (lo[f"{p}.lora_B"].float() @ lo[f"{p}.lora_A"].float())
    missing, unexpected = bb.load_state_dict(new, strict=False)
    assert not unexpected and len(new) == len(pairs) == 48, (len(new), unexpected[:3])
    hsd = {k[len("head."):]: v for k, v in sd.items() if k.startswith("head.")}
    head = Head(hsd["net.0.weight"].shape[1], hsd["net.0.weight"].shape[0], hsd["net.2.weight"].shape[0])
    head.load_state_dict(hsd, strict=True)
    print(f"fine-tuned: LoRA merged into {len(new)} matrices (scale {scale}), epoch {ck.get('epoch')}, "
          f"Caltech val {ck.get('metrics', {}).get('mean_R@1')}", flush=True)
    return bb.to(device, dtype).eval(), head.to(device, dtype).eval(), cfg["data"]


def prep_tile(u8, size):  # rgb modality: [0, 1] -> ImageNet mean/std
    a = u8 if u8.ndim == 3 else np.repeat(u8[..., None], 3, 2)
    a = np.asarray(Image.fromarray(a).resize((size, size), Image.BILINEAR), np.float32) / 255.0
    a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return a.transpose(2, 0, 1)


def prep_thermal(g, size, th):  # thermal modality: preview already stretched once by prepare -> standardise -> 3 ch
    import cv2
    g = g if g.shape == (size, size) else cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)
    g = (g.astype(np.float32) / 255.0 - th["mean"]) / th["std"]
    return np.repeat(g[None], 3, 0)


@torch.inference_mode()
def encode(bb, head, n, make, device, dtype, batch=32):
    """make(i) -> the i-th prepared input (3 x S x S float32); built one batch at a time (7078 tiles x 600 kB
    each would not fit in RAM at once)."""
    cls, hd = [], []
    for i in range(0, n, batch):
        x = torch.from_numpy(np.stack([make(j) for j in range(i, min(i + batch, n))])).to(device, dtype)
        t = bb(pixel_values=x).last_hidden_state[:, 0]
        cls.append(torch.nn.functional.normalize(t.float(), dim=1).cpu().numpy())
        hd.append(torch.nn.functional.normalize(head(t).float(), dim=1).cpu().numpy())
    return np.concatenate(cls), np.concatenate(hd)


# ---- evaluation ---------------------------------------------------------------------------------------------
def sign_p(w, l):
    n, k = w + l, min(w, l)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def previews(dataset, percentiles):
    """North-up previews with the given query stretch (the checkpoint's, as in training); settings restored."""
    rows = list(csv.DictReader(open(os.path.join(dataset, "metadata.csv"), newline="")))
    out, keep = {}, settings.QUERY_PERCENTILES
    settings.QUERY_PERCENTILES = tuple(percentiles)
    try:
        for r in rows:
            meta = {k: v for k, v in r.items() if "gtruth" not in k}
            out[r["filename"]] = prepare(meta, os.path.join(dataset, "images", r["filename"]))["preview"]
    finally:
        settings.QUERY_PERCENTILES = keep
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=CKPT_DEFAULT)
    ap.add_argument("--out", default=os.path.join(WORK, "results", "finetune_eval"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import hashlib
    sha = hashlib.sha256(open(a.ckpt, "rb").read()).hexdigest()
    if sha not in CKPT_SHA:
        print(f"WARNING: checkpoint sha256 {sha[:12]}... is not the 20261109-235648 best.pt", flush=True)
    pre, map_dir = os.environ["SD_PREPROCESS"], os.environ["SD_MAP"]
    tiles = np.load(os.path.join(pre, "tiles.npy"))
    tokens = np.load(os.path.join(pre, "tokens.npy")).astype(np.float32)
    emb = np.load(os.path.join(WORK, "emb_heldout.npz"), allow_pickle=True)
    tune = np.load(os.path.join(WORK, "emb_tune.npz"), allow_pickle=True)
    m = np.load(os.path.join(WORK, "means.npz"))
    lv = [float(x) for x in m["sat_levels"]]
    lvl_of = {g: np.flatnonzero(np.isclose(tiles[:, 0], g)) for g in lv}

    # anchor: the deployed descriptors (4-4_table_8_descriptor_centring.py retrieval rows 1-2)
    ranks = {"deployed raw": C.ranks(emb, tokens, tiles),
             "deployed centred": C.ranks(emb, tokens, tiles, m["thermal"], lambda g: m["sat"][lv.index(g)])}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    cache = os.path.join(a.out, "ft_embeddings.npz")
    z = dict(np.load(cache)) if os.path.isfile(cache) else {}
    if str(z.pop("ckpt_sha", "")) == sha:  # reused only for the same checkpoint
        print("embeddings from cache", cache, flush=True)
    else:
        t0 = time.time()
        bb, head, dcfg = load_finetuned(a.ckpt, settings.DINOV3_DIR, device, dtype)
        size = int(dcfg.get("image_size", 224))
        th = dcfg["thermal"]
        z = {}
        for tag, ds, names in (("q", os.path.join(WORK, "ds_heldout"), emb["filename"]),
                               ("t", os.path.join(WORK, "ds_tune"), tune["filename"])):
            pv = previews(ds, (th["p_low"], th["p_high"]))
            z[f"{tag}_cls"], z[f"{tag}_head"] = encode(bb, head, len(names), lambda j: prep_thermal(pv[names[j]], size, th),
                                                       device, dtype)
            print(f"queries {tag}: {len(names)} ({time.time() - t0:.0f} s)", flush=True)
        # grey tiles exactly as code/preprocess renders them
        maps = MapSet.from_index(load_index(pre), map_dir, pre)
        T = settings.TILE_PX
        def grey(j):
            g, la, lo, _ = tiles[j]
            return prep_tile(np.rint(maps.render(la, lo, g, T, T)[0] * 255).astype(np.uint8), size)
        z["grey_cls"], z["grey_head"] = encode(bb, head, len(tiles), grey, device, dtype)
        print(f"grey tiles: {len(tiles)} ({time.time() - t0:.0f} s)", flush=True)
        # colour tiles from bands 1-3 (3-2_text_tile_bands.py renderer, global 2-98 % stretch per band)
        Bd = load("3-2_text_tile_bands.py", "bands")
        from sd.build import find_maps
        path = os.path.join(map_dir, find_maps(map_dir)[0])
        chans = [Bd.Channel(path, b, os.path.join(a.out, "pyramid_rgb"), lambda msg: None) for b in ([1], [2], [3])]
        def rgb(j):
            g, la, lo, _ = tiles[j]
            return prep_tile(np.stack([c.render(la, lo, g) for c in chans], -1), size)
        z["rgb_cls"], z["rgb_head"] = encode(bb, head, len(tiles), rgb, device, dtype)
        print(f"colour tiles: {len(tiles)} ({time.time() - t0:.0f} s)", flush=True)
        del bb, head
        np.savez(cache, **z, ckpt_sha=sha)

    for tl in ("grey", "rgb"):
        for d in ("head", "cls"):
            tt, qq = z[f"{tl}_{d}"], {"qt": z[f"q_{d}"], "near": emb["near"], "tgt": emb["tgt"], "level": emb["level"]}
            sat = {g: tt[lvl_of[g]].mean(0) for g in lv}
            mu_t = z[f"t_{d}"].mean(0)
            ranks[f"fine-tuned {d}, {tl} tiles, raw"] = C.ranks(qq, tt, tiles)
            ranks[f"fine-tuned {d}, {tl} tiles, centred"] = C.ranks(qq, tt, tiles, mu_t, lambda g: sat[g])

    alt = emb["alt"]
    bands_alt = {"<150 m": alt < 150, "150-300 m": (alt >= 150) & (alt < 300), ">=300 m": alt >= 300}
    ref = ranks["deployed centred"]
    n = len(ref)
    L = [f"# Fine-tuned DINOv3 on our retrieval protocol ({n} held-out frames, offset priors, deployed index rows)", "",
         f"Checkpoint {os.path.relpath(a.ckpt, ROOT)} (sha256 {sha[:12]}...). GPU workstation, {str(dtype).replace('torch.', '')}. "
         "Paired against the deployed centred CLS (the frozen pipeline's retrieval).", "",
         "| descriptor | " + " | ".join(f"R@{k}" for k in KS) + " | median rank | R@16 vs deployed centred: gained / lost, sign p | "
         + " | ".join(f"R@16 {b}" for b in bands_alt) + " |",
         "|---|" + "---|" * (len(KS) + 2 + len(bands_alt))]
    res = {}
    for name, r in ranks.items():
        g16, l16 = int(((r <= 16) & (ref > 16)).sum()), int(((r > 16) & (ref <= 16)).sum())
        res[name] = {"recall": {k: float((r <= k).mean()) for k in KS}, "median_rank": float(np.median(r)),
                     "r16_gained": g16, "r16_lost": l16, "r16_sign_p": sign_p(g16, l16),
                     "r16_by_alt": {b: float((r[s] <= 16).mean()) for b, s in bands_alt.items()}}
        cmp_s = "-" if name == "deployed centred" else f"{g16} / {l16}, p = {sign_p(g16, l16):.3g}"
        L.append(f"| {name} | " + " | ".join(f"{100 * (r <= k).mean():.1f}" for k in KS) + f" | {np.median(r):g} | {cmp_s} | "
                 + " | ".join(f"{100 * (r[s] <= 16).mean():.1f}" for s in bands_alt.values()) + " |")
    L += ["", f"Altitude bands: " + ", ".join(f"{b} n = {int(s.sum())}" for b, s in bands_alt.items()) + ".",
          "Gate for an end-to-end run (plan 4.3): a fine-tuned row better than 'deployed centred' at R@16 with sign p < 0.05."]
    open(os.path.join(a.out, "finetune_eval.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(a.out, "finetune_eval.json"), "w"), indent=1)
    with open(os.path.join(a.out, "finetune_eval_ranks.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "alt"] + list(ranks))
        for i in range(n):
            w.writerow([emb["filename"][i], alt[i]] + [int(v[i]) for v in ranks.values()])
    print("\n".join(L))


if __name__ == "__main__":
    main()
