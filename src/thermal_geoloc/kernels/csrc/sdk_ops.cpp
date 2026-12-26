// torch.ops.sdk: schema definitions. CUDA implementations live in the *.cu files next to this one.
#include <torch/library.h>

TORCH_LIBRARY(sdk, m) {
  // smoke op: y = x + 1 (float32, CUDA). Proves the library loads and its kernels launch in this torch.
  m.def("ping(Tensor x) -> Tensor");
  // thermal_geoloc/dsmac.peaks: (H, W) float32 S, bool ok -> (n, 2) int64 (y, x) on the CPU, best first.
  m.def("dsmac_peaks(Tensor S, Tensor ok, float nms_px, int k) -> Tensor");
  // its separable (2r+1)^2 max filter of where(ok, S, -1e9) alone (r = max(1, int(nms_px))), for the tests
  m.def("dsmac_window_max(Tensor S, Tensor ok, float nms_px) -> Tensor");
  // CAEVL retrieval (CPU): out = toks[idx].astype(float32), bit-identical; greedy NMS of localise.nms_topk
  m.def("gather_f16_f32(Tensor toks, Tensor idx, Tensor(a!) out) -> ()");
  m.def("greedy_nms(Tensor order, Tensor e, Tensor n, float r2, int k) -> Tensor");
  // DSMAC orientation field (thermal_geoloc/dsmac._grad + orient_scores' per-pixel maths): 7x7 replicate blur, then Sobel ->
  // (G complex64 (fh, fw) zero-padded, mag*mag (H, W), gx, gy (empty unless want_grad)); mode = accumulation order;
  // what = 1 G / 2 mag*mag / 3 both
  m.def("gauss7(Tensor x, Tensor w, int mode) -> Tensor");
  m.def("sobel_orient(Tensor xb, Tensor V, int fh, int fw, int mode, bool want_grad, int what) -> (Tensor, Tensor, Tensor, Tensor)");
  // one map file's part of MapSet.render (thermal_geoloc/mapsrc.py): coordinate interpolation (T = Ay @ grid given, two
  // non-zeros per Ax row: column k0 and weights aw), OpenCV's float-map bilinear remap of the image and its
  // validity (BORDER_CONSTANT 0), cov >= 0.999, first-file-wins merge into img / acc; dbg (4, Hw, Ww): map_x,
  // map_y, value, cov of this file (experiments). src: uint8 pyramid block (value lut[b], valid b > 0) or float32
  // with a uint8 valid. imode / rmode: rounding order of the float64 interpolation / the remap sum.
  m.def("render_window(Tensor Tx, Tensor Ty, Tensor ak0, Tensor aw, Tensor src, Tensor? valid, Tensor lut, "
        "Tensor tab, Tensor(a!) img, Tensor(b!) acc, int v0, int u0, int imode, int rmode, Tensor(c!)? dbg) -> ()");
  // rerank phase congruency (thermal_geoloc/rerank._phase_congruency_torch, fast) after the inverse FFTs: per scale pass
  // -> (sumAn, maxAn, raw energy, |eo| at scale 0); per pixel -> (M, m, A); modes = |z| and sum orders
  m.def("pc_scales(Tensor eo, float eps, int amode, int smode) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("pc_moments(Tensor sumAn, Tensor maxAn, Tensor energy, Tensor noise, Tensor cos, Tensor sin, float eps, "
        "float cutoff, float g, int omode) -> (Tensor, Tensor, Tensor)");
}
