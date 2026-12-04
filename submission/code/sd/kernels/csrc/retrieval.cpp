// CPU kernels of the CAEVL retrieval search (Localiser.candidates), both exact:
//
//   sdk::gather_f16_f32(toks (N, D) f16, idx (n,) i64, out (n, D) f32)   out = toks[idx].astype(np.float32)
//     numpy's fp16 -> fp32 astype was 68 of the 89 ms of `toks[near].astype(np.float32) @ qt` at L0.57 on the Orin.
//     fp16 -> fp32 is exact, so out is bit-identical whatever the conversion; numpy's own `out @ qt` then gives the
//     reference scores bit for bit. NEON vcvt on aarch64, c10::Half elsewhere; rows split over torch's threads.
//
//   sdk::greedy_nms(order (c,) i64, e (m,) f64, n (m,) f64, r2, k) -> picked (<= k,) i64
//     localise.nms_topk's loop over np.argsort(-scores) (the order is computed by numpy, unchanged): keep i if
//     (e[i]-e[j])**2 + (n[i]-n[j])**2 > r2 for every kept j. numpy's float64 scalar `**2` is libm pow(x, 2.0), which
//     differs from x*x in ~1 of 1200 values (measured on the Orin, numpy 1.26.4), so this calls libm pow too, with a
//     volatile exponent (GCC would fold pow(x, 2.0) into x*x). -ffp-contract=off: the sum is not fused.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <c10/util/Half.h>
#include <torch/library.h>

#include <cmath>
#include <cstring>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define SDK_NEON_F16 1
#endif

namespace {

inline void row_f16_to_f32(const at::Half* __restrict__ src, float* __restrict__ dst, int64_t D) {
  int64_t j = 0;
#ifdef SDK_NEON_F16
  const float16_t* s = reinterpret_cast<const float16_t*>(src);
  for (; j + 8 <= D; j += 8) {
    float16x8_t h = vld1q_f16(s + j);
    vst1q_f32(dst + j, vcvt_f32_f16(vget_low_f16(h)));
    vst1q_f32(dst + j + 4, vcvt_high_f32_f16(h));
  }
#endif
  for (; j < D; ++j) dst[j] = static_cast<float>(src[j]);
}

void gather_f16_f32_cpu(const at::Tensor& toks, const at::Tensor& idx, const at::Tensor& out) {
  TORCH_CHECK(toks.device().is_cpu() && toks.dim() == 2 && toks.scalar_type() == at::kHalf && toks.is_contiguous(),
              "toks: contiguous (N, D) float16 CPU");
  TORCH_CHECK(idx.device().is_cpu() && idx.dim() == 1 && idx.scalar_type() == at::kLong && idx.is_contiguous(),
              "idx: contiguous (n,) int64 CPU");
  const int64_t N = toks.size(0), D = toks.size(1), n = idx.size(0);
  TORCH_CHECK(out.device().is_cpu() && out.scalar_type() == at::kFloat && out.is_contiguous() && out.dim() == 2 &&
              out.size(0) == n && out.size(1) == D, "out: contiguous (n, D) float32 CPU");
  const at::Half* T = toks.data_ptr<at::Half>();
  const int64_t* I = idx.data_ptr<int64_t>();
  float* O = out.data_ptr<float>();
  for (int64_t r = 0; r < n; ++r) TORCH_CHECK(I[r] >= 0 && I[r] < N, "idx out of range");
  at::parallel_for(0, n, 256, [&](int64_t a, int64_t b) {
    for (int64_t r = a; r < b; ++r) row_f16_to_f32(T + I[r] * D, O + r * D, D);
  });
}

at::Tensor greedy_nms_cpu(const at::Tensor& order, const at::Tensor& e, const at::Tensor& n, double r2, int64_t k) {
  TORCH_CHECK(order.device().is_cpu() && order.scalar_type() == at::kLong && order.dim() == 1, "order: int64 CPU");
  TORCH_CHECK(e.scalar_type() == at::kDouble && n.scalar_type() == at::kDouble && e.numel() == n.numel() &&
              e.dim() == 1 && n.dim() == 1, "e, n: float64 (m,)");
  auto o = order.contiguous();
  auto E = e.contiguous(), Nn = n.contiguous();
  const int64_t* op = o.data_ptr<int64_t>();
  const double* ep = E.data_ptr<double>();
  const double* np_ = Nn.data_ptr<double>();
  const int64_t c = o.numel(), m = E.numel();
  std::vector<int64_t> picked;
  std::vector<double> pe, pn;
  if (k > 0) {
    picked.reserve(k);
    pe.reserve(k);
    pn.reserve(k);
  }
  volatile double two_v = 2.0;
  const double two = two_v;   // opaque to the optimiser: pow(x, two) stays a libm call
  for (int64_t t = 0; t < c; ++t) {
    const int64_t i = op[t];
    TORCH_CHECK(i >= 0 && i < m, "order out of range");
    const double ei = ep[i], ni = np_[i];
    bool far = true;
    for (size_t j = 0; j < picked.size(); ++j) {
      const double de = ei - pe[j], dn = ni - pn[j];
      const double d2 = std::pow(de, two) + std::pow(dn, two);
      if (!(d2 > r2)) { far = false; break; }
    }
    if (far) {
      picked.push_back(i);
      pe.push_back(ei);
      pn.push_back(ni);
      if ((int64_t)picked.size() >= k) break;   // Python: append, then `if len(picked) >= k: break`
    }
  }
  auto out = at::empty({(int64_t)picked.size()}, at::TensorOptions().dtype(at::kLong));
  if (!picked.empty()) std::memcpy(out.data_ptr<int64_t>(), picked.data(), picked.size() * sizeof(int64_t));
  return out;
}

}  // namespace

TORCH_LIBRARY_IMPL(sdk, CPU, m) {
  m.impl("gather_f16_f32", &gather_f16_f32_cpu);
  m.impl("greedy_nms", &greedy_nms_cpu);
}
