"""Encode every accepted reference patch with DINOv3 and save one raw CLS vector per patch."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
from PIL import Image
import torch
import transformers
from transformers import AutoImageProcessor, AutoModel


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


class Encoder:
    def __init__(self, model, processor, device, dtype):
        self.model, self.processor, self.device, self.dtype = model, processor, device, dtype

    def prepare(self, images, size):
        pixels = self.processor(images=images, size={"height": size, "width": size},
                                do_resize=True, do_center_crop=False, device="cpu",
                                return_tensors="pt")["pixel_values"]
        if pixels.shape[-2:] != (size, size):
            raise RuntimeError(f"Unexpected processed dimensions: {pixels.shape}")
        return pixels

    @torch.inference_mode()
    def forward(self, pixels):
        # Last-layer CLS, before any user-added L2 normalization or projection.
        # Spatial and register tokens are computed by the backbone but are not saved.
        return self.model(pixel_values=pixels).last_hidden_state[:, 0, :]


def save_cls_tokens(encoder, paths, size, batch_size, output_dir):
    """Stream all accepted patches to a single [patch, hidden_dimension] float32 NPY."""
    dimension = encoder.model.config.hidden_size
    filename = f"cls_tokens_s{size}.npy"
    partial_path = output_dir / f"cls_tokens_s{size}.partial.npy"
    tokens = np.lib.format.open_memmap(partial_path, mode="w+", dtype="float32",
                                     shape=(len(paths), dimension))
    for start in range(0, len(paths), batch_size):
        stop = min(start + batch_size, len(paths))
        pixels = encoder.prepare([read_rgb(path) for path in paths[start:stop]], size)
        pixels = pixels.to(encoder.device, encoder.dtype)
        cls = encoder.forward(pixels).float().cpu().numpy()
        if cls.shape != (stop - start, dimension) or not np.isfinite(cls).all():
            raise RuntimeError("Invalid CLS values/shape; try --precision fp32.")
        tokens[start:stop] = cls
        del pixels, cls
        if stop % (100 * batch_size) == 0 or stop == len(paths):
            print(f"  Saved CLS rows {stop}/{len(paths)}", flush=True)
    tokens.flush()
    del tokens  # Close memory mapping before renaming on Windows.
    final_path = output_dir / filename
    partial_path.replace(final_path)
    report = {
        "file": filename, "shape": [len(paths), dimension], "patches": len(paths),
        "cls_dimension": dimension, "dtype": "float32", "encoding_batch_size": batch_size,
        "cls_definition": "model.last_hidden_state[:, 0, :], no extra L2 normalization/projection",
        "row_order": "patch_manifest.json token_row; includes every accepted patch and any duplicates",
        "storage_note": "Float32 storage does not recover precision lost in bf16/fp16 model computation.",
    }
    write_json(output_dir / f"cls_summary_s{size}.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("dataset/reference-patches"))
    parser.add_argument("--model", default="facebook/dinov3-vitl16-pretrain-sat493m")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("artifacts/dinov3/cls-run"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[256])
    parser.add_argument("--encode-batch-size", "--eval-batch-size", dest="encode_batch_size", type=int, default=1,
                        help="Batch size for encoding and saving all CLS tokens.")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    args = parser.parse_args()
    if any(size <= 0 or size % 16 for size in args.sizes):
        parser.error("Sizes must be positive multiples of 16.")
    if args.encode_batch_size < 1:
        parser.error("--encode-batch-size must be positive.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a new empty --output directory for each run.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable: fix PyTorch/drivers or explicitly use --device cpu.")
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    precision = args.precision
    if precision == "auto":
        precision = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device.type == "cuda" else "fp32"
    if device.type == "cpu" and precision != "fp32":
        parser.error("Use fp32 for the CPU baseline.")
    if precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        parser.error("GPU does not support bf16; choose fp16 or fp32.")
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    # Require the preparation manifest so raw-data validity cannot be bypassed accidentally.
    manifest_path = args.images / "manifest.json"
    if not manifest_path.exists():
        parser.error("Run prepare_reference.py first; require manifest.json.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("kind") != "local_reference_patches":
        parser.error("Use the local reference patches produced by prepare_reference.py.")
    records = manifest["tiles"]
    if not records:
        parser.error("No accepted patches to encode.")
    patch_size = manifest["patch_size"]
    for record in records:
        if record["width"] != patch_size or record["height"] != patch_size:
            parser.error("Patch dimensions disagree with the preparation manifest.")
        if record["valid_pixels"] / (patch_size * patch_size) <= manifest["min_valid_fraction_exclusive"]:
            parser.error(f"Patch failed the validity threshold: {record['file']}")
        if sha256(args.images / record["file"]) != record["sha256"]:
            parser.error(f"Patch checksum mismatch: {record['file']}")
    paths = [args.images / record["file"] for record in records]
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "patch_manifest.json", [{**record, "token_row": i} for i, record in enumerate(records)])
    write_json(args.output / "input_manifest.json", manifest)
    kwargs = {"revision": args.revision, "local_files_only": args.local_files_only}
    # DINOv3 in Transformers 4.57.1 provides the torchvision-based fast processor.
    processor = AutoImageProcessor.from_pretrained(args.model, use_fast=True, **kwargs)
    model = AutoModel.from_pretrained(args.model, torch_dtype=dtype,
                                      attn_implementation="sdpa", **kwargs).to(device).eval()
    encoder = Encoder(model, processor, device, dtype)
    if model.config.model_type != "dinov3_vit" or model.config.patch_size != 16:
        parser.error("Expected a DINOv3 ViT/16 checkpoint.")
    model.config.to_json_file(args.output / "model_config.json")
    processor.save_pretrained(args.output / "processor")
    local_model = Path(args.model)
    metadata = {
        "python": platform.python_version(),
        "platform": platform.platform(), "torch": torch.__version__, "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda, "cpu": platform.processor(), "torch_threads": torch.get_num_threads(),
        "device": str(device), "precision": precision,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_total_mib": torch.cuda.get_device_properties(device).total_memory / 2**20 if device.type == "cuda" else None,
        "model": args.model, "requested_revision": args.revision,
        "resolved_commit": getattr(model.config, "_commit_hash", None),
        "local_weight_sha256": {str(path.relative_to(local_model)): sha256(path)
                                for path in sorted(local_model.rglob("*.safetensors"))} if local_model.is_dir() else {},
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "cls_dimension": model.config.hidden_size, "saved_dtype": "float32",
        "patch_count": len(records),
        "input_manifest_sha256": sha256(manifest_path), "patch_preparation_summary": manifest.get("summary"),
        "resize_policy": "CPU checkpoint processor: rescale, exact square resize, normalize; no crop/padding",
        "benchmark_script_sha256": sha256(Path(__file__)),
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    write_json(args.output / "metadata.json", metadata)
    exports, errors = [], []
    for size in args.sizes:
        print(f"Encoding all {len(paths)} patches and saving CLS tokens at {size}px", flush=True)
        try:
            report = save_cls_tokens(encoder, paths, size, args.encode_batch_size, args.output)
            exports.append(report)
            print(f"  CLS shape={report['shape']}, dtype={report['dtype']}", flush=True)
        except torch.cuda.OutOfMemoryError:
            errors.append({"size": size, "batch_size": args.encode_batch_size, "stage": "export", "error": "CUDA OOM"})
            print("  Export OOM: partial file is not complete. Use --encode-batch-size 1 or smaller input.", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        write_json(args.output / "summary.json", {"cls_exports": exports, "errors": errors})
    if errors:
        print(f"Some settings failed; see summary.json in {args.output}.")
        raise SystemExit(1)
    (args.output / "COMPLETE").write_text("All CLS exports finished.\n", encoding="utf-8")
    print(f"Finished: {args.output}. Inspect cls_summary_s*.json.")


if __name__ == "__main__":
    main()
