# Shared-encoder LoRA training

One DINOv3 ViT-L/16 encoder processes both RGB and thermal images. All pretrained weights (including norms) stay frozen. Rank-8 LoRA adapters with alpha 16 and dropout 0.05 train the query/value projections in every transformer block. A single shared projection head maps both modalities to normalized 512-dimensional embeddings. The implementation uses PyTorch directly and needs no PEFT dependency.

Symmetric InfoNCE averages RGB-to-thermal and thermal-to-RGB cross entropy over the cosine similarity matrix. The matching pairs are diagonal positives. Batch size is **4 pairs**, giving three in-batch negatives per query. Learning rates are **1e-5 for LoRA** and **3e-5 for the head and temperature**, with warmup, cosine decay and gradient clipping. There is no negative queue or gradient accumulation. A small batch limits negative diversity; improved retrieval is something to measure, not guaranteed.

Here, both modalities use the existing filtered paired dataset. `labeled_rgbt_pairs` is the original source of `aerial_filtered`, not a second independent dataset to concatenate; that would duplicate pairs and risk validation leakage.

## Files and data

Copy these directories together:

```text
dataset_filter/
  dinov3_thermal_rgb/
    config.yaml
    dataset.py
    model.py
    train.py
    requirements.txt
    test_training.py
    REMOTE_SETUP.md
  aerial_filtered/
    rgb/
    thermal_png16/
```

Annotations are not used for this image-level alignment objective. Exclude `runs/_offline_test` and `*.original` backups when transferring. The data root and output directory resolve relative to the config file. Use `--data-root PATH` to override the parent containing `rgb` and `thermal_png16`.

The default data contains 1465 pairs, split into 1228 train / 237 validation pairs by whole flight (seed 42). Validation is Castaic Lake flight4. The fraction is approximate because complete flights stay together; locations can still overlap across flights. Shared crops/flips preserve paired geometry. Thermal images retain their raw uint16 files, are mapped using each image's 1st/99th percentiles, repeated into three channels, and standardized. Recompute training-only thermal statistics if changing the data or split.

## Environment

Use Python 3.11 with compatible torch/torchvision and an NVIDIA GPU. From `dinov3_thermal_rgb`, create and activate a virtual environment, then install the requirements. For example, for a GPU/driver compatible with CUDA 12.8:

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

Select a different official PyTorch build if the target GPU/driver requires it. Dependencies are pinned to Transformers 4.56.2 and Hugging Face Hub <1.0. The local environment has incompatible Hub/Transformers versions; offline stand-in tests avoid that import. No global packages were modified.

Accept access to [the gated DINOv3 model](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m), then authenticate and download:

```bash
hf auth login
hf download facebook/dinov3-vitl16-pretrain-lvd1689m
```

For offline use, transfer an authorized complete model snapshot and set `model.model_id` to its local path. Do not store access tokens in code.

## Validate and train

Run from `dinov3_thermal_rgb`:

```bash
python dataset.py --check --stats
python test_training.py
python train.py --config config.yaml --epochs 1 --num-workers 0 --max-steps 2
python train.py --config config.yaml
```

Both training commands use batch size 4. The first is a real-model smoke test; the second runs the configured 40 epochs. Gradient checkpointing uses the non-reentrant implementation so adapters receive gradients even with frozen input embeddings. Training uses one GPU and automatic mixed precision where available. Use `--num-workers 0` if worker startup fails.

The offline test uses a tiny stand-in encoder with query/value projections. It checks zero-initialized LoRA equivalence to the base encoder, shared embeddings, gradients from both modalities into shared adapters, unchanged frozen weights, optimizer coverage, checkpoint round trips, paired InfoNCE, retrieval evaluation, and two real training-loop updates on real image pairs with batch size 4. It does not validate pretrained ViT-L or CUDA execution.

## Results and inference

Each run saves its resolved config, train/validation filenames, loss/LR logs, retrieval metrics, `best.pt` and `last.pt`. `best.pt` maximizes validation mean Recall@1 across both retrieval directions. The raw pretrained baseline is evaluated before any updates. Compare it with trained validation recall to assess whether fine-tuning helped. Nearby frames can be false negatives under ordinary InfoNCE.

Checkpoints contain only shared LoRA adapters, the shared head and temperature. Reconstruct the frozen weights from the same original model checkpoint. Previous dual-encoder checkpoints are incompatible. Optimizer/scheduler state and exact training resume are not implemented.

```python
import torch
from model import CrossModalDINO

ckpt = torch.load("runs/YOUR_RUN/best.pt", map_location="cpu", weights_only=True)
# Set ckpt["config"]["model"]["model_id"] if the base model moved.
model = CrossModalDINO(ckpt["config"]["model"])
model.load_trainable_state_dict(ckpt["model"])
model.eval().cuda()
# Apply validation preprocessing from dataset.py first.
# rgb_embeddings = model.encode_rgb(rgb_batch.cuda())
# thermal_embeddings = model.encode_thermal(thermal_batch.cuda())
```

References: [LoRA](https://arxiv.org/abs/2106.09685) and [the pinned DINOv3 implementation](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/models/dinov3_vit/modeling_dinov3_vit.py).
