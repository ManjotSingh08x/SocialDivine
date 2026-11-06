DINOv3 Large: patch encoding and CLS storage
============================================

Prepare satellite patches from `data-reference/` and save one raw last-layer CLS vector for **every accepted patch**. The encoding script performs no retrieval, augmentation, mean-patch pooling or plotting. Scripts have been edited and reviewed, **not executed or tested here**. Neither `plan.md` nor `WORK_LOG.md` is changed.

`prepare_reference.py` uses full **256x256 native-pixel windows, stride 256**, without overlap. The input must contain exactly one satellite map (a raster with at least three bands); anything else is an error. Incomplete right/bottom windows are discarded. It accepts a window only when **valid_pixels / 65536 > 0.95**, requiring at least 62,260 valid pixels. A valid pixel has at least one nonzero raw RGB channel, finite values in all RGB channels, and valid GDAL masks for all RGB bands. Validity is evaluated before RGB conversion. The DEM and other rasters with fewer than three bands are ignored; thermal PNG frames are not used. RGB order comes from the raster's colour tags, or an explicit `--rgb-bands R G B` override.

Non-uint8 imagery is converted to uint8 using shared per-scene 2nd/98th percentile limits estimated from a deterministic sample. This prevents independent patch contrast stretches. Invalid pixels are black. Some valid pixels can become black after clipping, so the original validity mask defines the threshold. The manifest's single `source` block keeps the map path, CRS, RGB bands and the stretch limits (`stretch_low`/`stretch_high`); any later stage that reads pixels from the GeoTIFF must reuse those limits. Each tile record keeps its pixel window, affine transform and checksums. Patch files are named `patches/rRRRRR_cCCCCC.png` (grid row, column).

Run from the repository root in your existing Python environment:

```text
python -m pip install -r tools/dinov3/requirements.txt
python tools/dinov3/prepare_reference.py --input data-reference --output artifacts/dinov3/reference-patches
python tools/dinov3/benchmark.py --model artifacts/dinov3/model-sat --local-files-only --images artifacts/dinov3/reference-patches --output artifacts/dinov3/cls-run --sizes 256 --encode-batch-size 1
```

If `reference-patches` was already successfully prepared with these settings, **reuse it and skip preparation**. Choose a fresh empty benchmark output directory so old retrieval results cannot be confused with this run. Only `manifest.json` in the prepared patch directory is required (the `COMPLETE` marker is no longer checked). The updated benchmark accepts even one patch and preserves duplicates. Nothing is inferred from source filenames or drone metadata.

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
| `cls_tokens_s256.npy` | Float32 array with shape **[number of accepted patches, CLS dimension]**. |
| `cls_summary_s256.json` | Actual CLS shape/dtype, encoding batch size and CLS definition. |
| `patch_manifest.json` | Row-to-patch mapping, source offsets, validity and georeferencing. `token_row` identifies the corresponding array row. |
| `input_manifest.json` | Complete preparation provenance. |
| `metadata.json`, `model_config.json`, `processor/` | Hardware/software versions, compute precision, model hashes/configuration and preprocessing. |
| `summary.json`, `COMPLETE` | Combined export summaries and completion status. |

No timing or latency is measured; this script only produces the reference CLS database.

Each saved vector is **`model.last_hidden_state[:, 0, :]`**, with no extra L2 normalization or projection. The backbone computes other tokens internally, but only CLS is exported. Storage is always float32. DINOv3 ViT-L typically yields 1024 values: **4096 bytes = 4 KiB per patch**, or `number_of_patches * 4096` bytes of vector data; the NPY header adds a small overhead. The script reports the actual dimension and sizes from your loaded checkpoint. Float32 storage does not restore precision lost during lower-precision inference. Auto compute precision selects bf16 on supporting CUDA GPUs, fp16 on other CUDA GPUs, or fp32 for explicit CPU runs. Use `--precision fp32` in a fresh output directory for a full-precision baseline.

Inspect the stored array on the remote PC without loading the whole collection into RAM:

```text
python -c "import numpy as np; a=np.load('artifacts/dinov3/cls-run/cls_tokens_s256.npy', mmap_mode='r'); print('shape:', a.shape, 'dtype:', a.dtype, 'bytes per CLS:', a.shape[1]*a.dtype.itemsize, 'total data bytes:', a.nbytes); print('first CLS:', a[0])"
```

`--encode-batch-size 32` (or whatever fits in memory) saves all tokens faster than the default of 1. `--eval-batch-size` remains an alias for older commands; there is no evaluation stage. The default input size of 256 keeps source patches at 256x256. Changing `--sizes` explicitly resizes them for that experiment and writes a separate token file per requested size.

CUDA is required by default; `--device cpu` explicitly selects a CPU baseline. An OOM is recorded in `summary.json` and returns a nonzero exit code; no automatic CPU fallback is used. An interrupted/failed export retains a `*.partial.npy` file and must not be treated as a complete token collection. A successful export is renamed to `cls_tokens_s256.npy`; the run's `COMPLETE` marker is written only after all requested stages succeed. Use a fresh output directory to retry.

`data-reference/`, weights and outputs remain ignored by Git. Copy reference imagery separately to the remote PC. The earlier USGS downloader is retained as a separate utility; this benchmark requires the local-reference preparation manifest and does not download imagery.
