"""Measure DINOv3 encoding latency and save one raw CLS vector per accepted patch."""

import argparse
import csv
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import platform
import time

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


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def stats(values_ms):
    return {"mean_ms": float(np.mean(values_ms)), "p50_ms": float(np.median(values_ms)),
            "p95_ms": float(np.percentile(values_ms, 95)), "min_ms": float(min(values_ms)),
            "max_ms": float(max(values_ms))}


class Encoder:
    def __init__(self, model, processor, device, dtype):
        self.model, self.processor, self.device, self.dtype = model, processor, device, dtype

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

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


def benchmark_latency(encoder, paths, size, batch_size, warmup, repeats, output_dir):
    pixels = encoder.prepare([read_rgb(paths[i % len(paths)]) for i in range(batch_size)], size)
    pixels = pixels.to(encoder.device, encoder.dtype)
    encoder.sync()
    start = time.perf_counter()
    encoder.forward(pixels)
    encoder.sync()
    first_forward_ms = (time.perf_counter() - start) * 1000
    for _ in range(warmup):
        encoder.forward(pixels)
    encoder.sync()
    if encoder.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(encoder.device)
    raw = []
    for mode in ("encoder_only", "disk_to_cls"):
        for repeat in range(repeats):
            encoder.sync()
            start = time.perf_counter()
            if mode == "encoder_only":
                cls = encoder.forward(pixels)
            else:
                batch_paths = [paths[(repeat * batch_size + i) % len(paths)] for i in range(batch_size)]
                prepared = encoder.prepare([read_rgb(path) for path in batch_paths], size)
                prepared = prepared.to(encoder.device, encoder.dtype)
                cls = encoder.forward(prepared)
                cls.float().cpu().numpy()
            encoder.sync()
            raw.append({"size": size, "batch_size": batch_size, "mode": mode,
                        "repeat": repeat, "batch_ms": (time.perf_counter() - start) * 1000})
            del cls
            if mode == "disk_to_cls":
                del prepared
    write_csv(output_dir / f"timings_s{size}_b{batch_size}.csv", raw)
    peak = {}
    if encoder.device.type == "cuda":
        peak = {"peak_allocated_mib": torch.cuda.max_memory_allocated(encoder.device) / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved(encoder.device) / 2**20}
    summaries = []
    for mode in ("encoder_only", "disk_to_cls"):
        summary = stats([row["batch_ms"] for row in raw if row["mode"] == mode])
        summaries.append({"size": size, "batch_size": batch_size, "mode": mode, **summary,
                          "amortized_ms_per_patch": summary["mean_ms"] / batch_size,
                          "patches_per_second": 1000 * batch_size / summary["mean_ms"],
                          "first_forward_ms": first_forward_ms, **peak})
    return summaries


def save_cls_tokens(encoder, paths, size, batch_size, output_dir):
    """Stream all accepted patches to a single [patch, hidden_dimension] float32 NPY."""
    dimension = encoder.model.config.hidden_size
    filename = f"cls_tokens_s{size}.npy"
    partial_path = output_dir / f"cls_tokens_s{size}.partial.npy"
    encoder.sync()
    total_start = time.perf_counter()
    tokens = np.lib.format.open_memmap(partial_path, mode="w+", dtype="float32",
                                     shape=(len(paths), dimension))
    encode_times = []
    with (output_dir / f"encoding_batches_s{size}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["token_row_start", "patch_count", "file_if_single_patch",
                                                   "encode_to_host_ms", "write_ms", "batch_total_ms",
                                                   "amortized_encode_ms_per_patch"])
        writer.writeheader()
        for start in range(0, len(paths), batch_size):
            stop = min(start + batch_size, len(paths))
            encoder.sync()
            batch_start = time.perf_counter()
            pixels = encoder.prepare([read_rgb(path) for path in paths[start:stop]], size)
            pixels = pixels.to(encoder.device, encoder.dtype)
            cls = encoder.forward(pixels).float().cpu().numpy()
            encoder.sync()
            encoded_at = time.perf_counter()
            if cls.shape != (stop - start, dimension) or not np.isfinite(cls).all():
                raise RuntimeError("Invalid CLS values/shape; try --precision fp32.")
            tokens[start:stop] = cls
            written_at = time.perf_counter()
            elapsed_ms = (encoded_at - batch_start) * 1000
            encode_times.append(elapsed_ms)
            writer.writerow({"token_row_start": start, "patch_count": stop - start,
                             "file_if_single_patch": str(paths[start]) if stop - start == 1 else "",
                             "encode_to_host_ms": elapsed_ms,
                             "write_ms": (written_at - encoded_at) * 1000,
                             "batch_total_ms": (written_at - batch_start) * 1000,
                             "amortized_encode_ms_per_patch": elapsed_ms / (stop - start)})
            del pixels, cls
            if stop % (100 * batch_size) == 0 or stop == len(paths):
                print(f"  Saved CLS rows {stop}/{len(paths)}", flush=True)
    tokens.flush()
    del tokens  # Close memory mapping before renaming on Windows.
    final_path = output_dir / filename
    partial_path.replace(final_path)
    total_seconds = time.perf_counter() - total_start
    data_bytes = len(paths) * dimension * np.dtype("float32").itemsize
    report = {
        "file": filename, "shape": [len(paths), dimension], "patches": len(paths),
        "cls_dimension": dimension, "dtype": "float32", "bytes_per_value": 4,
        "bytes_per_cls": dimension * 4, "kib_per_cls": dimension * 4 / 1024,
        "token_data_bytes": data_bytes, "token_data_mib": data_bytes / 2**20,
        "npy_file_bytes": final_path.stat().st_size,
        "npy_header_bytes": final_path.stat().st_size - data_bytes,
        "total_encode_and_save_seconds": total_seconds,
        "mean_encode_and_save_ms_per_patch": total_seconds * 1000 / len(paths),
        "encode_and_save_patches_per_second": len(paths) / total_seconds,
        "encoding_batch_size": batch_size, "encode_to_host_batch_timing": stats(encode_times),
        "encode_to_host_patch_timing": stats(encode_times) if batch_size == 1 else None,
        "cls_definition": "model.last_hidden_state[:, 0, :], no extra L2 normalization/projection",
        "row_order": "patch_manifest.json token_row; includes every accepted patch and any duplicates",
        "timing_includes": "PNG decode, CPU processing, transfers, encoder, float32 cast, saving and final memmap flush",
        "timing_excludes": "source raster patch preparation, model loading, repeated latency benchmark",
        "storage_note": "Float32 storage does not recover precision lost in bf16/fp16 model computation.",
    }
    write_json(output_dir / f"cls_summary_s{size}.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("artifacts/dinov3/reference-patches"))
    parser.add_argument("--model", default="facebook/dinov3-vitl16-pretrain-sat493m")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("artifacts/dinov3/cls-run"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[256])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1])
    parser.add_argument("--encode-batch-size", "--eval-batch-size", dest="encode_batch_size", type=int, default=1,
                        help="Batch size for saving all CLS tokens. Use 1 for actual per-patch timings.")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    args = parser.parse_args()
    if any(size <= 0 or size % 16 for size in args.sizes):
        parser.error("Sizes must be positive multiples of 16.")
    if min(args.batch_sizes + [args.encode_batch_size, args.repeats, args.warmup]) < 1:
        parser.error("Batch sizes, repeats and warmup must be positive.")
    if 1 not in args.batch_sizes:
        parser.error("Include batch size 1 to measure single-patch latency.")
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
    if not manifest_path.exists() or not (args.images / "COMPLETE").exists():
        parser.error("Run prepare_reference.py first; require manifest.json and COMPLETE.")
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
    start = time.perf_counter()
    model = AutoModel.from_pretrained(args.model, torch_dtype=dtype,
                                      attn_implementation="sdpa", **kwargs).to(device).eval()
    encoder = Encoder(model, processor, device, dtype)
    encoder.sync()
    load_seconds = time.perf_counter() - start
    if model.config.model_type != "dinov3_vit" or model.config.patch_size != 16:
        parser.error("Expected a DINOv3 ViT/16 checkpoint.")
    model.config.to_json_file(args.output / "model_config.json")
    processor.save_pretrained(args.output / "processor")
    local_model = Path(args.model)
    metadata = {
        "utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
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
        "model_load_seconds": load_seconds, "patch_count": len(records),
        "input_manifest_sha256": sha256(manifest_path), "patch_preparation_summary": manifest.get("summary"),
        "resize_policy": "CPU checkpoint processor: rescale, exact square resize, normalize; no crop/padding",
        "benchmark_script_sha256": sha256(Path(__file__)),
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "caveats": ["Warm steady-state timing; OS disk cache not flushed.",
                    "Batch amortized ms/patch is throughput, not single-patch latency.",
                    "Desktop timings do not predict Jetson 15W latency."],
    }
    write_json(args.output / "metadata.json", metadata)
    latency, exports, errors = [], [], []
    for size in args.sizes:
        for batch_size in args.batch_sizes:
            print(f"Timing {size}px, batch {batch_size}, {precision} on {device}", flush=True)
            try:
                rows = benchmark_latency(encoder, paths, size, batch_size, args.warmup, args.repeats, args.output)
                latency.extend(rows)
                for row in rows:
                    print(f"  {row['mode']}: p50={row['p50_ms']:.2f} ms/batch, p95={row['p95_ms']:.2f} ms", flush=True)
            except torch.cuda.OutOfMemoryError:
                errors.append({"size": size, "batch_size": batch_size, "stage": "latency", "error": "CUDA OOM"})
                print("  CUDA OOM recorded.", flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            write_csv(args.output / "latency.csv", latency)
        print(f"Encoding all {len(paths)} patches and saving CLS tokens at {size}px", flush=True)
        try:
            report = save_cls_tokens(encoder, paths, size, args.encode_batch_size, args.output)
            exports.append(report)
            print(f"  CLS shape={report['shape']}, dtype={report['dtype']}, {report['bytes_per_cls']} bytes/patch; "
                  f"all tokens={report['token_data_mib']:.2f} MiB; "
                  f"encode+save={report['total_encode_and_save_seconds']:.2f}s", flush=True)
        except torch.cuda.OutOfMemoryError:
            errors.append({"size": size, "batch_size": args.encode_batch_size, "stage": "export", "error": "CUDA OOM"})
            print("  Export OOM: partial file is not complete. Use --encode-batch-size 1 or smaller input.", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        write_json(args.output / "summary.json", {"latency": latency, "cls_exports": exports, "errors": errors})
    if errors:
        print(f"Some settings failed; see summary.json in {args.output}.")
        raise SystemExit(1)
    (args.output / "COMPLETE").write_text("All CLS exports and latency measurements finished.\n", encoding="utf-8")
    print(f"Finished: {args.output}. Inspect latency.csv and cls_summary_s*.json.")


if __name__ == "__main__":
    main()
