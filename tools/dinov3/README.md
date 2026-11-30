DINOv3 Large: patch encoding latency and CLS storage
==================================================

Prepare satellite patches from `data-reference/`, measure encoding latency, and save one raw last-layer CLS vector for **every accepted patch**. The benchmark performs no retrieval, augmentation, mean-patch pooling or plotting. Scripts have been edited and reviewed, **not executed or tested here**. Neither `plan.md` nor `WORK_LOG.md` is changed.

`prepare_reference.py` uses full **256x256 native-pixel windows, stride 256**, without overlap within each source raster. Incomplete right/bottom windows are discarded. It accepts a window only when **valid_pixels / 65536 > 0.95**, requiring at least 62,260 valid pixels. A valid pixel has at least one nonzero raw RGB channel, finite values in all RGB channels, and valid GDAL masks for all RGB bands. Validity is evaluated before RGB conversion. The DEM and other rasters with fewer than three bands are skipped; thermal PNG frames are not used. RGB order comes from the raster's colour tags, or an explicit `--rgb-bands R G B` override.

Non-uint8 imagery is converted to uint8 using shared per-scene 2nd/98th percentile limits estimated from a deterministic sample. This prevents independent patch contrast stretches. Invalid pixels are black. Some valid pixels can become black after clipping, so the original validity mask defines the threshold. CRS, source pixel windows, affine transforms, conversion settings and checksums are preserved in the preparation manifest. Distinct source rasters can cover overlapping geographic areas; the non-overlap guarantee applies within each raster's grid.

Run from the repository root in your existing Python environment:

```text
python -m pip install -r tools/dinov3/requirements.txt
python tools/dinov3/prepare_reference.py --input data-reference --output artifacts/dinov3/reference-patches
python tools/dinov3/benchmark.py --model artifacts/dinov3/model-sat --local-files-only --images artifacts/dinov3/reference-patches --output artifacts/dinov3/cls-run --sizes 256 --batch-sizes 1 --encode-batch-size 1 --warmup 10 --repeats 50
```

If `reference-patches` was already successfully prepared with these settings, **reuse it and skip preparation**. Choose a fresh empty benchmark output directory so old retrieval results cannot be confused with this run. The `COMPLETE` marker in the prepared patch directory is required. The updated benchmark accepts even one patch and preserves duplicates. Nothing is inferred from source filenames or drone metadata.

If weights are not already present, obtain access on the [DINOv3 satellite-pretrained Large model page](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m), then prepare them while online:

```text
hf auth login
hf download facebook/dinov3-vitl16-pretrain-sat493m --local-dir artifacts/dinov3/model-sat
```

For a fresh environment, use Python 3.11/3.12 and activate a virtual environment. Linux bash:

```bash
python3.11 -m venv .venv-dinov3
source .venv-dinov3/bin/activate
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv-dinov3
.\.venv-dinov3\Scripts\Activate.ps1
```

Install a compatible PyTorch/torchvision pair before the experiment requirements. This example uses [official CUDA 12.8 desktop wheels](https://pytorch.org/get-started/previous-versions/#v271); choose a supported CUDA runtime for your NVIDIA driver. These are not Jetson installation commands.

```text
nvidia-smi
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r tools/dinov3/requirements.txt
```

The default run writes these outputs to `artifacts/dinov3/cls-run/`:

| File | Contents |
| --- | --- |
| `latency.csv` | Repeated encoder-only and PNG-to-CLS latency: mean, median, p95, throughput and peak CUDA allocator memory. |
| `timings_s256_b1.csv` | Every repeated timing sample. |
| `cls_tokens_s256.npy` | Float32 array with shape **[number of accepted patches, CLS dimension]**. |
| `cls_summary_s256.json` | Actual CLS shape/dtype, bytes per vector, total token data bytes/MiB, actual NPY file size, total encode-and-save seconds, average ms/patch, and full-export timing statistics. |
| `encoding_batches_s256.csv` | With export batch size 1, each patch's filename, token row, encode-to-host ms and write ms. |
| `patch_manifest.json` | Row-to-patch mapping, source offsets, validity and georeferencing. `token_row` identifies the corresponding array row. |
| `input_manifest.json` | Complete preparation provenance. |
| `metadata.json`, `model_config.json`, `processor/` | Hardware/software versions, compute precision, model hashes/configuration and preprocessing. |
| `summary.json`, `COMPLETE` | Combined measurement/export summaries and completion status. |

For **one patch's encoder time**, read `latency.csv`, `batch_size=1`, `mode=encoder_only`: `mean_ms`, `p50_ms` and `p95_ms`. Inputs are already on the GPU; the measurement covers backbone forward and CLS extraction. For practical patch-to-vector latency, use **`mode=disk_to_cls`**: local PNG decode, checkpoint CPU preprocessing, host-to-device transfer, backbone forward, float32 CLS conversion and transfer back to CPU. These repeated timings exclude token file writing. CUDA is synchronized around each sample, with warmup first, so asynchronous GPU execution does not under-report latency. Weight loading and patch extraction are measured separately. Disk measurements usually use a warm OS cache; keep other workloads idle.

For **every accepted patch's actual encoding time**, inspect `encoding_batches_s256.csv`. The default export batch size of 1 gives one row per patch. `encode_to_host_ms` includes PNG decode, preprocessing, transfers and encoding. `write_ms` covers validation and assignment to the memory-mapped token array, which may initially write to the OS cache. The total in `cls_summary_s256.json` also includes file creation and final memory-map flushing. This is a host-level flushed-write timing, not a storage durability benchmark. The full export encodes every accepted patch once; repeated latency samples are separate work and excluded from this total. This measures encoding from prepared PNGs, not directly from the source GeoTIFF.

Each saved vector is **`model.last_hidden_state[:, 0, :]`**, with no extra L2 normalization or projection. The backbone computes other tokens internally, but only CLS is exported. Storage is always float32. DINOv3 ViT-L typically yields 1024 values: **4096 bytes = 4 KiB per patch**, or `number_of_patches * 4096` bytes of vector data; the NPY header adds a small overhead. The script reports the actual dimension and sizes from your loaded checkpoint. Float32 storage does not restore precision lost during lower-precision inference. Auto compute precision selects bf16 on supporting CUDA GPUs, fp16 on other CUDA GPUs, or fp32 for explicit CPU runs. Use `--precision fp32` in a fresh output directory for a full-precision baseline.

Inspect the stored array on the remote PC without loading the whole collection into RAM:

```text
python -c "import numpy as np; a=np.load('artifacts/dinov3/cls-run/cls_tokens_s256.npy', mmap_mode='r'); print('shape:', a.shape, 'dtype:', a.dtype, 'bytes per CLS:', a.shape[1]*a.dtype.itemsize, 'total data bytes:', a.nbytes); print('first CLS:', a[0])"
```

`--batch-sizes 1 4` optionally adds throughput measurements. `--encode-batch-size 4` saves all tokens faster when memory allows, but its per-batch time divided by four is an amortized cost, not one independent patch's latency. The default of 1 measures each patch individually. `--eval-batch-size` remains an alias for older commands; there is no evaluation stage. The default input size of 256 keeps source patches at 256x256. Changing `--sizes` explicitly resizes them for that experiment and writes a separate token file per requested size.

CUDA is required by default; `--device cpu` explicitly selects a CPU baseline. An OOM is recorded in `summary.json` and returns a nonzero exit code; no automatic CPU fallback is used. An interrupted/failed export retains a `*.partial.npy` file and must not be treated as a complete token collection. A successful export is renamed to `cls_tokens_s256.npy`; the run's `COMPLETE` marker is written only after all requested stages succeed. Use a fresh output directory to retry.

`data-reference/`, weights and outputs remain ignored by Git. Copy reference imagery separately to the remote PC and retain the supplier's usage terms. Desktop latency is not a measurement of the Jetson Orin NX at 15 W. The earlier USGS downloader is retained as a separate utility; this benchmark requires the local-reference preparation manifest and does not download imagery.
