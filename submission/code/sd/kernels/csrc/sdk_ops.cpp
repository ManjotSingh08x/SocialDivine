// torch.ops.sdk: schema definitions. CUDA implementations live in the *.cu files next to this one.
#include <torch/library.h>

TORCH_LIBRARY(sdk, m) {
  // smoke op: y = x + 1 (float32, CUDA). Proves the library loads and its kernels launch in this torch.
  m.def("ping(Tensor x) -> Tensor");
  // sd/dsmac.peaks: (H, W) float32 S, bool ok -> (n, 2) int64 (y, x) on the CPU, best first; bit-identical.
  m.def("dsmac_peaks(Tensor S, Tensor ok, float nms_px, int k) -> Tensor");
  // its separable (2r+1)^2 max filter of where(ok, S, -1e9) alone (r = max(1, int(nms_px))), for the tests
  m.def("dsmac_window_max(Tensor S, Tensor ok, float nms_px) -> Tensor");
  // CAEVL retrieval (CPU): out = toks[idx].astype(float32), bit-identical; greedy NMS of localise.nms_topk
  m.def("gather_f16_f32(Tensor toks, Tensor idx, Tensor(a!) out) -> ()");
  m.def("greedy_nms(Tensor order, Tensor e, Tensor n, float r2, int k) -> Tensor");
  // DSMAC orientation field (sd/dsmac._grad + orient_scores' per-pixel maths): 7x7 replicate blur, then Sobel ->
  // (G complex64 (fh, fw) zero-padded, mag*mag (H, W), gx, gy (empty unless want_grad)); mode = accumulation order;
  // what = 1 G / 2 mag*mag / 3 both
  m.def("gauss7(Tensor x, Tensor w, int mode) -> Tensor");
  m.def("sobel_orient(Tensor xb, Tensor V, int fh, int fw, int mode, bool want_grad, int what) -> (Tensor, Tensor, Tensor, Tensor)");
}
