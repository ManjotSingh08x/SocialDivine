"""Extract only the final CLS token using the local DINOv3 ViT weights."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModel

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


class DinoV3CLSExtractor:
    """Load once, then extract a CPU float32 tensor of shape (1024,) per image.

    Uses the model's final LayerNorm output without additional L2 normalization.
    Images are resized to 256 x 256 before inference. Normalization comes from
    the saved processor configuration.
    """

    def __init__(self, model_dir: str | Path | None = None, device: str = "auto"):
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