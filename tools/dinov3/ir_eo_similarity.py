"""Cosine similarity between DINOv3 embeddings of thermal (IR) frames and their EO satellite patches.

For the first N frames of metadata.csv, the EO patch is cut from the satellite raster at the ground-truth
position, resampled to the frame's ground sample distance (height / fx) and rotated to the frame heading
(yaw - 180 deg, as found in data-reference/drone_scale_match.py). Both images go through the same
encoder; the single-channel IR frame is replicated to three channels.

A matched-pair cosine alone says little (DINO embeddings of unrelated images are also similar), so the
full N x N IR-vs-EO matrix is reported: matched (diagonal) vs unmatched (off-diagonal) similarity and the
rank of the true EO patch among the N candidates. Ground-truth metadata is used here for evaluation only.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
import torch
from transformers import AutoImageProcessor, AutoModel

from prepare_reference import choose_bands, scene_stretch


def stretch_to_uint8(img, low, high):
    return np.clip((img.astype(np.float32) - low) / (high - low) * 255, 0, 255).astype(np.uint8)


def load_ir(path, row, crop, undistort, percentiles):
    """16-bit frame -> undistorted central crop -> per-frame percentile stretch -> 3 identical channels."""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32)
    if im.ndim == 3:
        im = im[..., 0]
    if undistort:
        K = np.array([[row.cam_fx, 0, row.cam_cx], [0, row.cam_fy, row.cam_cy], [0, 0, 1]])
        dist = np.array([row.cam_k1, row.cam_k2, row.cam_p1, row.cam_p2, row.cam_k3])
        im = cv2.undistort(im, K, dist)
    w, h = crop
    cx, cy = int(round(row.cam_cx)), int(round(row.cam_cy))
    im = im[cy - h // 2: cy - h // 2 + h, cx - w // 2: cx - w // 2 + w]
    if im.shape != (h, w):
        raise ValueError(f"Crop {crop} does not fit inside {path.name}")
    low, high = np.percentile(im, percentiles)
    gray = stretch_to_uint8(im, low, high if high > low else low + 1)
    return np.repeat(gray[..., None], 3, axis=2)


class Satellite:
    def __init__(self, path, rgb_bands, percentiles):
        self.src = rasterio.open(path)
        self.bands = choose_bands(self.src, rgb_bands)
        self.low, self.high, self.stretch = scene_stretch(self.src, self.bands, 2048, percentiles)
        self.to_utm = Transformer.from_crs("EPSG:4326", self.src.crs, always_xy=True)

    def patch(self, E, N, gsd, rot_deg, size_wh, offset_px=(0.0, 0.0)):
        """RGB uint8 patch of size_wh frame pixels centred on (E, N), at `gsd` m/px, rotated by rot_deg.

        Returns (patch, valid_fraction). Rotation follows cv2 (positive = counter-clockwise), applied to
        a north-up read, so the result has the frame's orientation. offset_px shifts the crop centre in the
        rotated (frame) coordinates.
        """
        w, h = size_wh
        half = int(np.ceil(0.5 * np.hypot(w, h) + max(abs(offset_px[0]), abs(offset_px[1])))) + 2
        radius = half * gsd
        win = from_bounds(E - radius, N - radius, E + radius, N + radius, self.src.transform)
        raw = self.src.read(self.bands, window=win, out_shape=(3, 2 * half, 2 * half), boundless=True,
                            fill_value=0, resampling=Resampling.average).astype(np.float32)
        valid = np.any(raw != 0, axis=0).astype(np.float32)
        rgb = np.stack([stretch_to_uint8(raw[i], self.low[i], self.high[i]) for i in range(3)], axis=2)
        M = cv2.getRotationMatrix2D((half, half), rot_deg, 1.0)
        rgb = cv2.warpAffine(rgb, M, (2 * half, 2 * half), flags=cv2.INTER_LINEAR, borderValue=0)
        valid = cv2.warpAffine(valid, M, (2 * half, 2 * half), flags=cv2.INTER_NEAREST, borderValue=0)
        x0 = int(round(half + offset_px[0] - w / 2))
        y0 = int(round(half + offset_px[1] - h / 2))
        return rgb[y0: y0 + h, x0: x0 + w], float(valid[y0: y0 + h, x0: x0 + w].mean())


@torch.inference_mode()
def encode(model, processor, images, size_hw, device, dtype, n_skip):
    """Return (global token, mean of spatial tokens) as float32 numpy arrays.

    ViTs (DINOv2-reg, DINOv3): last_hidden_state is [CLS, registers, patches]; n_skip = 1 + registers.
    CNNs returning a (B, C, H, W) map: the global token is pooler_output (else the spatial mean).
    """
    pixels = processor(images=[Image.fromarray(im) for im in images],
                       size={"height": size_hw[0], "width": size_hw[1]}, do_resize=True,
                       do_center_crop=False, return_tensors="pt")["pixel_values"]
    out = model(pixel_values=pixels.to(device, dtype))
    tokens = out.last_hidden_state.float()
    if tokens.ndim == 4:
        spatial = tokens.flatten(2).mean(2)
        pooled = getattr(out, "pooler_output", None)
        glob = pooled.float().flatten(1) if pooled is not None else spatial
        return glob.cpu().numpy(), spatial.cpu().numpy()
    return tokens[:, 0].cpu().numpy(), tokens[:, n_skip:].mean(1).cpu().numpy()


def similarity_report(ir, eo, dist_m, tolerances, ir_mean=None, eo_mean=None):
    """Cosine matrix (rows IR, cols EO) and retrieval statistics of the true EO patch (the diagonal).

    ir_mean / eo_mean, if given, are subtracted before normalising (per-modality centring). Without it,
    the IR-EO modality offset dominates and a few EO patches become the nearest neighbour of most queries.
    dist_m[i, j] is the ground distance between frame centres; since frames overlap, success@K within a
    tolerance (any of the top K EO patches lies within tol m of the truth) is reported besides exact rank.
    """
    if ir_mean is not None:
        ir, eo = ir - ir_mean, eo - eo_mean
    ir = ir / np.linalg.norm(ir, axis=1, keepdims=True)
    eo = eo / np.linalg.norm(eo, axis=1, keepdims=True)
    sim = ir @ eo.T
    n = len(sim)
    diag = np.diag(sim)
    off = sim[~np.eye(n, dtype=bool)]
    ranks = 1 + (sim > diag[:, None]).sum(1)  # 1 = true EO patch is the most similar
    nearest = np.bincount(sim.argmax(1), minlength=n)
    order = np.argsort(-sim, axis=1)
    summary = {
        "n_candidates": n,
        "matched_mean": float(diag.mean()), "matched_std": float(diag.std()),
        "unmatched_mean": float(off.mean()) if off.size else None,
        "unmatched_std": float(off.std()) if off.size else None,
        "top1": float((ranks == 1).mean()), "top5": float((ranks <= 5).mean()),
        "top10pct": float((ranks <= max(1, round(0.1 * n))).mean()),
        "mean_rank": float(ranks.mean()), "chance_mean_rank": (n + 1) / 2,
        "max_queries_sharing_one_nearest_eo": int(nearest.max()),
        "distinct_nearest_eo": int((nearest > 0).sum()),
    }
    for tol in tolerances:
        near = dist_m < tol
        for k in (1, 5):
            hit = near[np.arange(n)[:, None], order[:, :k]].any(1)
            summary[f"success@{k}_within_{tol:g}m"] = float(hit.mean())
        summary[f"chance_one_candidate_within_{tol:g}m"] = float(near.mean())
    return sim, diag, ranks, summary


def heldout_centred_report(ir, eo, dist_m, tolerances):
    """Two-fold centring: means from even-indexed frames centre odd-indexed ones and vice versa.

    Each fold retrieves among its own n/2 candidates; scalar statistics are averaged over the folds.
    Avoids estimating the centring means from the frames being evaluated.
    """
    folds = [np.arange(len(ir)) % 2 == p for p in (0, 1)]
    reports = []
    for fit, test in (folds, folds[::-1]):
        reports.append(similarity_report(ir[test], eo[test], dist_m[np.ix_(test, test)], tolerances,
                                         ir[fit].mean(0), eo[fit].mean(0))[3])
    return {k: (float(np.mean([r[k] for r in reports])) if reports[0][k] is not None else None)
            for k in reports[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=20, help="Number of frames, taken in metadata.csv order.")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--images", type=Path, default=Path("data-reference/d1/images"))
    parser.add_argument("--metadata", type=Path, default=None, help="Default: <images>/metadata.csv")
    parser.add_argument("--tif", type=Path,
                        default=Path("data-reference/small_sat_area/PNEO3_acq20260114_dela3b31007.tif"))
    parser.add_argument("--rgb-bands", type=int, nargs=3, metavar=("R", "G", "B"))
    parser.add_argument("--height-source", choices=["alt", "match"], default="alt",
                        help="'match' uses h_match and rot_offset from --height-csv (falls back to alt).")
    parser.add_argument("--height-csv", type=Path, default=Path("data-reference/drone_height_match.csv"))
    parser.add_argument("--use-match-offset", action="store_true",
                        help="Shift the EO crop by dx_m, dy_m from --height-csv (needs --height-source match).")
    parser.add_argument("--crop", type=int, nargs=2, default=[200, 160], metavar=("W", "H"),
                        help="Central crop of the undistorted frame (edges are vignetted / black after undistort).")
    parser.add_argument("--no-undistort", action="store_true")
    parser.add_argument("--target-gsd", type=float, default=None, metavar="M_PER_PX",
                        help="Resample both IR crop and EO patch to this GSD, keeping each frame's ground footprint "
                             "(crop x native GSD). The encoder input size (--size) is unchanged, so this only "
                             "changes the resolution of the content. Default: native GSD (height / fx).")
    parser.add_argument("--size", type=int, nargs=2, default=[256, 320], metavar=("H", "W"),
                        help="Encoder input size; multiples of the model's patch size (16 DINOv3, 14 DINOv2), "
                             "ideally the same aspect ratio as --crop.")
    parser.add_argument("--percentiles", type=float, nargs=2, default=[2, 98])
    parser.add_argument("--model", default=None,
                        help="Local dir or HF id, e.g. facebook/dinov3-vitl16-pretrain-sat493m. "
                             "Default artifacts/dinov3/model-sat, or with --finetuned the checkpoint's model_id.")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--finetuned", type=Path, default=None,
                        help="Fine-tuned two-tower checkpoint (artifacts/best.pt). IR goes through the thermal tower, "
                             "EO through the rgb tower; --model is then the local base model folder or HF id "
                             "(default: model_id in the checkpoint config).")
    parser.add_argument("--ft-act", default="gelu", choices=["gelu", "relu", "silu"],
                        help="Activation between the two head layers (not stored in the checkpoint).")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tolerances", type=float, nargs="+", default=[25, 50, 100],
                        help="Ground distances (m) for success@K: a retrieved EO patch this close counts as correct.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/dinov3/ir-eo-similarity"))
    args = parser.parse_args()
    if args.model is None and not args.finetuned:
        args.model = "artifacts/dinov3/model-sat"
    if args.use_match_offset and args.height_source != "match":
        parser.error("--use-match-offset requires --height-source match.")

    meta = pd.read_csv(args.metadata or args.images / "metadata.csv")
    rows = meta.iloc[args.start: args.start + args.n]
    match = (pd.read_csv(args.height_csv).set_index("filename")
             if args.height_source == "match" else None)

    sat = Satellite(args.tif, args.rgb_bands, args.percentiles)
    crop = tuple(args.crop)
    ir_imgs, eo_imgs, info = [], [], []
    for _, row in rows.iterrows():
        h_m, rot_offset, offset = row.alt, 0.0, (0.0, 0.0)
        if match is not None and row.filename in match.index:
            m = match.loc[row.filename]
            h_m, rot_offset = m.h_match, m.rot_offset
            if args.use_match_offset:
                offset = (m.dx_m, m.dy_m)
        gsd = h_m / row.cam_fx
        rot = (row.yaw - 180 + rot_offset) % 360
        E, N = sat.to_utm.transform(row.lon_gtruth, row.lat_gtruth)
        ir = load_ir(args.images / row.filename, row, crop, not args.no_undistort, args.percentiles)
        px, eo_gsd = crop, gsd
        if args.target_gsd:
            # Same ground footprint, crop * gsd / target pixels. The EO GSD is set from the rounded width so
            # its footprint matches the IR crop exactly in width (height differs by < 1 target pixel).
            px = tuple(max(1, round(c * gsd / args.target_gsd)) for c in crop)
            eo_gsd = crop[0] * gsd / px[0]
            ir = cv2.resize(ir, px, interpolation=cv2.INTER_AREA if px[0] < crop[0] else cv2.INTER_CUBIC)
        eo, valid = sat.patch(E, N, eo_gsd, rot, px, (offset[0] / eo_gsd, offset[1] / eo_gsd))
        ir_imgs.append(ir)
        eo_imgs.append(eo)
        info.append({"filename": row.filename, "E": E, "N": N, "height_m": h_m, "gsd_m": gsd,
                     "sample_gsd_m": eo_gsd, "sample_w_px": px[0], "sample_h_px": px[1],
                     "rot_deg": rot, "footprint_w_m": crop[0] * gsd, "footprint_h_m": crop[1] * gsd,
                     "eo_valid_fraction": valid})
        if valid < 0.95:
            print(f"Warning: {row.filename} EO patch only {valid:.0%} inside the raster.", flush=True)

    device = torch.device(args.device)
    precision = args.precision
    if precision == "auto":
        precision = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device.type == "cuda" else "fp32"
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    feats = {"ir_cls": [], "ir_mean": [], "eo_cls": [], "eo_mean": []}
    if args.finetuned:
        from ft_two_tower import FinetunedTower, load_checkpoint
        ckpt = load_checkpoint(args.finetuned)
        base = args.model  # None -> the checkpoint's model_id (vitl16 lvd1689m); NOT the sat model
        if any(s % 16 for s in args.size):
            parser.error(f"--size {args.size} must be multiples of 16.")
        for name, imgs, modality in (("ir", ir_imgs, "thermal"), ("eo", eo_imgs, "rgb")):
            tower = FinetunedTower(ckpt, modality, device, dtype, base_src=base,
                                   local_files_only=args.local_files_only, act=args.ft_act)
            for start in range(0, len(imgs), args.batch_size):
                cls, mean = tower.encode(imgs[start: start + args.batch_size], tuple(args.size))
                feats[f"{name}_cls"].append(cls)
                feats[f"{name}_mean"].append(mean)
            model_type = tower.backbone.config.model_type + "+finetuned"
            tower.close()
        n_skip = 1
        model_name = f"{args.finetuned} (base {base or ckpt['config']['model']['model_id']})"
    else:
        processor = AutoImageProcessor.from_pretrained(args.model, local_files_only=args.local_files_only)
        model = AutoModel.from_pretrained(args.model, dtype=dtype,
                                          local_files_only=args.local_files_only).to(device).eval()
        n_skip = 1 + (getattr(model.config, "num_register_tokens", 0) or 0)
        patch = getattr(model.config, "patch_size", None)
        if isinstance(patch, int) and any(s % patch for s in args.size):
            parser.error(f"--size {args.size} must be multiples of this model's patch size {patch}.")
        for start in range(0, len(ir_imgs), args.batch_size):
            for name, imgs in (("ir", ir_imgs), ("eo", eo_imgs)):
                cls, mean = encode(model, processor, imgs[start: start + args.batch_size],
                                   args.size, device, dtype, n_skip)
                feats[f"{name}_cls"].append(cls)
                feats[f"{name}_mean"].append(mean)
        model_type, model_name = model.config.model_type, args.model
    feats = {k: np.concatenate(v) for k, v in feats.items()}

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "pairs").mkdir(exist_ok=True)
    summary = {"model": model_name, "model_type": model_type, "global_token_skip": n_skip,
               "precision": precision, "n": len(info), "crop_wh": crop,
               "encoder_input_hw": args.size, "height_source": args.height_source,
               "use_match_offset": args.use_match_offset, "undistort": not args.no_undistort,
               "eo_bands": sat.bands, "eo_stretch": sat.stretch, "ir_stretch": "per-frame percentile",
               "percentiles": args.percentiles, "embeddings": {}}
    E = np.array([rec["E"] for rec in info])
    N = np.array([rec["N"] for rec in info])
    dist_m = np.hypot(E[:, None] - E, N[:, None] - N)
    for kind in ("cls", "mean"):
        ir, eo = feats[f"ir_{kind}"], feats[f"eo_{kind}"]
        sim, diag, ranks, raw = similarity_report(ir, eo, dist_m, args.tolerances)
        sim_c, diag_c, ranks_c, centred = similarity_report(ir, eo, dist_m, args.tolerances,
                                                            ir.mean(0), eo.mean(0))
        np.save(args.output / f"similarity_{kind}.npy", sim)
        np.save(args.output / f"similarity_{kind}_centred.npy", sim_c)
        summary["embeddings"][kind] = {
            "raw": raw,
            "centred_in_sample": centred,  # means from the evaluated frames themselves: optimistic
            "centred_heldout_2fold": heldout_centred_report(ir, eo, dist_m, args.tolerances) if len(ir) >= 4 else None,
        }
        for i, rec in enumerate(info):
            rec[f"cos_{kind}"] = float(diag[i])
            rec[f"rank_{kind}"] = int(ranks[i])
            rec[f"cos_{kind}_centred"] = float(diag_c[i])
            rec[f"rank_{kind}_centred"] = int(ranks_c[i])
    np.savez(args.output / "embeddings.npz", **feats)

    with (args.output / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(info[0]))
        writer.writeheader()
        writer.writerows(info)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for rec, ir, eo in zip(info, ir_imgs, eo_imgs):  # side-by-side IR | EO for visual alignment checks
        sep = np.full((ir.shape[0], 4, 3), 255, np.uint8)
        Image.fromarray(np.hstack([ir, sep, eo])).save(args.output / "pairs" / rec["filename"])

    tol = args.tolerances[min(1, len(args.tolerances) - 1)]
    for kind, variants in summary["embeddings"].items():
        for variant, s in variants.items():
            if s is None:
                continue
            print(f"[{kind:4s} {variant:21s}] matched cos {s['matched_mean']:.3f} | "
                  f"unmatched {s['unmatched_mean']:.3f} | top1 {s['top1']:.3f} top5 {s['top5']:.3f} | "
                  f"mean rank {s['mean_rank']:.1f} / chance {s['chance_mean_rank']:.1f} | "
                  f"success@1/@5 <{tol:g} m {s[f'success@1_within_{tol:g}m']:.3f}/"
                  f"{s[f'success@5_within_{tol:g}m']:.3f} | one EO nearest for "
                  f"{s['max_queries_sharing_one_nearest_eo']:.0f} queries")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
