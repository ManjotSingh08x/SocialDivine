"""Extract DINOv3 CLS tokens or fine-tuned CAEVL MixVPR descriptors."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
REPO = Path(__file__).resolve().parents[2]
EXPERIMENT = REPO / "coarse-retrieval-explore"
MIXVPR_CHECKPOINT = "mixvpr_all_scenes_vicregl.pt"


def default_mixvpr_weights():
    for root in (REPO / "weights", EXPERIMENT):
        path = root / "mixvpr-weights" / MIXVPR_CHECKPOINT
        if path.is_file() or any(path.parent.glob(path.name + ".part_*")):
            return path
    return REPO / "weights" / "mixvpr-weights" / MIXVPR_CHECKPOINT


def read_mixvpr_preview(image, mask_path=None, fully_valid=False):
    """Read an already georeferenced preview/tile and return aligned 256-pixel encoder inputs."""
    import cv2

    image = Path(image)
    raw = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Could not read image: {image}")
    if raw.ndim == 2:
        gray = raw
        nonblack = raw != 0
    else:
        color = raw[..., :3]
        if color.dtype not in (np.uint8, np.uint16, np.float32):
            color = color.astype(np.float32)
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        nonblack = np.any(color != 0, axis=-1)
    if mask_path is not None:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != gray.shape:
            raise ValueError(f"{mask_path}: expected a readable mask aligned with {image}")
        valid = mask > 0
    elif raw.ndim == 3 and raw.shape[-1] == 4:
        valid = raw[..., 3] > 0
    elif fully_valid:
        valid = np.ones(gray.shape, dtype=bool)
    else:
        valid = nonblack
    valid &= np.isfinite(gray)
    if not valid.any():
        raise ValueError(f"{image}: no valid pixels")
    if gray.dtype != np.uint8:
        lo, hi = np.percentile(gray[valid], (2, 98))
        gray = np.rint(np.clip((np.where(valid, gray, lo).astype(np.float32) - lo)
                               / max(hi - lo, 1e-12), 0, 1) * 255).astype(np.uint8)
    if gray.shape != (256, 256):
        interp = cv2.INTER_AREA if min(gray.shape) >= 256 else cv2.INTER_LINEAR
        gray = cv2.resize(gray, (256, 256), interpolation=interp)
        valid = cv2.resize(valid.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST).astype(bool)
    return gray, valid


class MixVprExtractor:
    """Shared 1024-D CAEVL encoder with verified local checkpoints and Canny preprocessing."""

    def __init__(self, weights=None, device="auto", cache_dir=None):
        if str(EXPERIMENT) not in sys.path:
            sys.path.insert(0, str(EXPERIMENT))
        from cre.ext.encoders import load_caevl_mixvpr
        from cre.ext.weights import resolve_weights

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.weights_path = Path(weights or default_mixvpr_weights()).resolve()
        checkpoint, self.weights_sha256 = resolve_weights(str(self.weights_path), str(cache_dir or REPO / "artifacts"))
        self.encoder = load_caevl_mixvpr(checkpoint, device=device)

    def __call__(self, image, mask_path=None) -> torch.Tensor:
        preview, valid = read_mixvpr_preview(image, mask_path)
        return torch.from_numpy(self.encoder.encode_u8(preview[None], valid[None])[0])


class DinoV3CLSExtractor:
    """Load once, then extract a CPU float32 tensor of shape (1024,) per image.

    Uses the model's final LayerNorm output without additional L2 normalization.
    Images are resized to 256 x 256 before inference. Normalization comes from
    the saved processor configuration.
    """

    def __init__(self, model_dir: str | Path | None = None, device: str = "auto"):
        from transformers import AutoImageProcessor, AutoModel

        model_dir = Path(model_dir) if model_dir is not None else Path(__file__).resolve().parent
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.processor = AutoImageProcessor.from_pretrained(
            model_dir, local_files_only=True, use_fast=True
        )
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True)
        if self.model.config.model_type != "dinov3_vit":
            raise ValueError("model_dir must contain a DINOv3 ViT checkpoint.")
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, image: str | Path | Image.Image) -> torch.Tensor:
        """Accept an image path or PIL image and return only its final CLS token."""
        if isinstance(image, (str, Path)):
            with Image.open(image) as source:
                rgb = ImageOps.exif_transpose(source).convert("RGB")
        elif isinstance(image, Image.Image):
            rgb = ImageOps.exif_transpose(image).convert("RGB")
        else:
            raise TypeError("image must be a file path or PIL.Image.Image")

        inputs = self.processor(
            images=rgb,
            do_resize=True,
            size={"height": 256, "width": 256},
            do_center_crop=False,
            return_tensors="pt",
        ).to(self.device)
        outputs = self.model(**inputs, return_dict=True)
        # Token 0 is CLS; the following register and patch tokens are excluded.
        return outputs.last_hidden_state[0, 0, :].to(device="cpu", dtype=torch.float32).clone()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Input image path, or a folder of images")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output folder for CLS tokens (required when the input is a folder)")
    parser.add_argument("--format", choices=["npy", "json"], default="npy",
                        help="File format for saved tokens (default: npy)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Recompute tokens that already exist in --out (default: skip them)")
    parser.add_argument("--model-dir", type=Path, default=None, help="Defaults to this script's folder")
    parser.add_argument("--encoder", choices=("dinov3", "mixvpr"), default="dinov3")
    parser.add_argument("--weights", type=Path, help="CAEVL MixVPR checkpoint, including split bundles")
    parser.add_argument("--valid-mask", type=Path, help="Aligned mask for a single MixVPR image")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    args = parser.parse_args()

    if args.image.is_dir():
        if args.out is None:
            parser.error("--out is required when the input is a folder")
        images = sorted(p for p in args.image.iterdir()
                        if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not images:
            parser.error(f"No images found in folder: {args.image}")
    elif args.image.is_file():
        images = [args.image]
    else:
        parser.error(f"Image file not found: {args.image}")

    if args.encoder == "mixvpr":
        if args.model_dir is not None or (args.valid_mask is not None and args.image.is_dir()):
            parser.error("MixVPR uses --weights and accepts --valid-mask for a single image")
        model = MixVprExtractor(weights=args.weights, device=args.device, cache_dir=args.out)

        def extractor(image):
            return model(image, args.valid_mask)
    else:
        if args.weights is not None or args.valid_mask is not None:
            parser.error("--weights and --valid-mask require --encoder mixvpr")
        extractor = DinoV3CLSExtractor(model_dir=args.model_dir, device=args.device)

    # Original behaviour: single image, no --out -> print the JSON array to stdout.
    if args.out is None:
        print(json.dumps(extractor(args.image).tolist()))
        return

    # Folder / --out mode: one token file per image, same name as the image.
    args.out.mkdir(parents=True, exist_ok=True)
    done = skipped = 0
    for i, img in enumerate(images, 1):
        dst = args.out / f"{img.stem}.{args.format}"
        if dst.exists() and not args.overwrite:
            skipped += 1
            continue
        token = extractor(img)
        if args.format == "npy":
            np.save(dst, token.numpy())
        else:
            dst.write_text(json.dumps(token.tolist()))
        done += 1
        if i % 100 == 0 or i == len(images):
            print(f"{i}/{len(images)} processed", file=sys.stderr)
    print(f"Done: {done} saved, {skipped} skipped (already existed) -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
