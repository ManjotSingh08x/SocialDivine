# Encoder latency benchmark (Jetson Orin NX 16 GB, 15 W)

Measures the time of one forward pass (batch 1, 3×256×320 input) for each candidate encoder:

| Key | Model | Input (H×W) |
|---|---|---|
| `dinov2_s14_reg` / `dinov2_b14_reg` / `dinov2_l14_reg` | DINOv2 ViT-S/B/L/14 with registers | 252×322 (must be divisible by 14) |
| `dinov3_s16` / `dinov3_splus16` / `dinov3_b16` | DINOv3 ViT-S/S+/B/16 | 256×320 |
| `convnext_t` / `convnext_s` / `convnext_b` / `convnext_l` | DINOv3 ConvNeXt T/S/B/L (`--convnext-source timm` for ImageNet ConvNeXt) | 256×320 |

Weights are random by default: latency does not depend on weight values, and this avoids the gated DINOv3 download. Pass `--weights <file.pth>` to load a checkpoint.

## Setup (on the Jetson)

1. Install NVIDIA's Jetson PyTorch wheel for your JetPack version (plain `pip install torch` has no Orin GPU support). Check: `python3 -c "import torch; print(torch.cuda.is_available())"` prints `True`.
2. Clone the model code into this folder:
   ```bash
   git clone https://github.com/facebookresearch/dinov2
   git clone https://github.com/facebookresearch/dinov3
   ```
3. Set 15 W mode. Mode IDs differ by JetPack; find the 15 W ID in `/etc/nvpmodel.conf`, then:
   ```bash
   sudo nvpmodel -m <id>
   nvpmodel -q
   ```
   Leave `jetson_clocks` off unless you want a separate locked-clock run.

## Run

All models, FP32 and FP16, one process each, with `tegrastats` logging:
```bash
bash run_all.sh
```
One model:
```bash
python3 bench_encoders.py --model dinov3_s16 --dtype fp16
```

## Output

- `results_<timestamp>.csv`: per run — params, median / p90 / mean / min ms per forward pass, peak GPU memory, load time, output shapes, L4T version, power mode, xFormers availability.
- `tegrastats_<timestamp>.log`: power, temperature and clocks during the run (check for thermal throttling).
- A summary table is printed at the end. **`median_ms` is the per-image forward-pass time.**

Timing covers the encoder forward pass only (input already on GPU; no host-to-device copy, no resize). Numbers are eager PyTorch; TensorRT will be faster.

## Known issues

- DINOv3 code may require a newer Python than JetPack 6's 3.10; if DINOv3/ConvNeXt rows print `FAILED` on import, that is the likely cause.
- Without xFormers, DINOv2 uses plain attention (slower). The CSV records which was available.
