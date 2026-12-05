# `sd/kernels` — Prebuilt CUDA/C++ Extension Notes

All custom kernels live in `submission/code/sd/kernels/csrc/` and are prebuilt for Jetson Orin NX (`sm_87`) into `submission/code/sd/kernels/lib/_sdk_sm87.so` with matching `BUILD.json` SHA-256 provenance. Every kernel keeps a Python/PyTorch fallback controlled per-kernel via `settings.KERNELS`.

## Verified Kernel Defaults (`settings.KERNELS`)

- `retrieval: True` — CAEVL f16→f32 gather + greedy NMS (bit-identical, ~8.2× on Orin).
- `dsmac_peaks: True` — DSMAC 2D peak suppression (bit-identical, ~18.9× on Orin).
- `dsmac_grad: True` — DSMAC Gaussian blur + Sobel orientation field (bit-identical, ~1.7× on Orin).
- `render: True` — GPU `render_window` map projection for DSMAC (bit-identical, ~10.4× on Orin).
- `phasecong: True` — Rerank phase-congruency scale/moment reduction (bit-identical on 2,759 tiles, ~2.02× op / ~1.10× E2E on Orin).
- `rerank_render: False` — GPU tile render inside rerank (bit-identical, ~0.85× slower due to GPU→CPU sync contention; kept off by default, toggleable via `SD_OVERRIDES`).
- `RERANK_PROCS: 0` — Multiprocessing rerank workers kept off by default (`RERANK_CFOG_GPU_SHARE = 0.75` remains faster on Orin 15W).

## Verification Commands

- Unit equivalence tests: `pytest -q submission/tests/test_kernels_*.py`
- End-to-end rerank equivalence: `python3 submission/scripts/kernels/equiv_rerank.py --kernels phasecong`
