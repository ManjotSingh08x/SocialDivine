// sdk::pc_scales / sdk::pc_moments: thermal_geoloc/rerank._phase_congruency_torch (fast=True) after the inverse FFTs, fused.
//
// Reference (torch, float32), eo (B, O, S, H, W) complex64 filter responses:
//   an = |eo|; sumAn = an.sum(S); maxAn = an.amax(S); sumE = eo.real.sum(S); sumO = eo.imag.sum(S)
//   xe = sqrt(sumE^2 + sumO^2) + eps; me = sumE / xe; mo = sumO / xe
//   energy = (e me + o mo - |e mo - o me|).sum(S)
//   (tau, noise per (B, O) from the median of an[:, :, 0]: torch, unchanged)
//   energy = clamp(energy - noise, 0); width = (sumAn / (maxAn + eps) - 1) / (S - 1)
//   weight = reciprocal(1 + exp((cutoff - width) g)); pc = weight energy / (sumAn + eps)
//   covx = ((pc c)^2).sum(O) / (O / 2); covy = ((pc s)^2).sum(O) / (O / 2); covxy = (pc^2 c s).sum(O) * (4 / O)
//   denom = sqrt(covxy^2 + (covx - covy)^2) + eps; M = ((covy + covx) + denom) / 2; m = ((covy + covx) - denom) / 2
//   A = sumAn.argmax(O) (first maximum)
// Every op is one torch kernel, so one rounding each here (__f*_rn). torch divides by a Python scalar as a multiply
// by its float32 reciprocal (BinaryDivTrueKernel: a * (1 / b)), so "/ (S - 1)" and "/ (O / 2)" are * (1.f / 3.f)
// here, not a true division (found by the test: a true division matched M on 64-85 % of pixels).
// Unknown, measured by the test:
//   amode  |z|: 0 hypotf(re, im), 1 sqrtf(re*re + im*im)
//   smode  sum over the S = 4 scales: 0 sequential, 1 (a0 + a1) + (a2 + a3)
//   omode  sum over the O = 6 orientations: 0 sequential; 1 four accumulators (a0+a4, a1+a5, a2, a3) combined
//          ((c0 + c1) + c2) + c3; 2 the same combined (c0 + c1) + (c2 + c3)
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

namespace {

constexpr int S = 4, O = 6;

__device__ __forceinline__ float cabs_(float re, float im, int amode) {
  return amode == 1 ? sqrtf(__fadd_rn(__fmul_rn(re, re), __fmul_rn(im, im))) : hypotf(re, im);
}

__device__ __forceinline__ float sum4(const float* a, int smode) {
  if (smode == 1) return __fadd_rn(__fadd_rn(a[0], a[1]), __fadd_rn(a[2], a[3]));
  return __fadd_rn(__fadd_rn(__fadd_rn(a[0], a[1]), a[2]), a[3]);
}

__device__ __forceinline__ float sum6(const float* a, int omode) {
  if (omode == 0) {
    float s = a[0];
    for (int i = 1; i < 6; ++i) s = __fadd_rn(s, a[i]);
    return s;
  }
  const float c0 = __fadd_rn(a[0], a[4]), c1 = __fadd_rn(a[1], a[5]), c2 = a[2], c3 = a[3];
  if (omode == 1) return __fadd_rn(__fadd_rn(__fadd_rn(c0, c1), c2), c3);
  return __fadd_rn(__fadd_rn(c0, c1), __fadd_rn(c2, c3));
}

// per (b, o, pixel): sumAn, maxAn, raw energy, |eo| at scale 0
__global__ void pc_scales_kernel(const float2* __restrict__ eo, float* __restrict__ sumAn, float* __restrict__ maxAn,
                                 float* __restrict__ energy, float* __restrict__ an0, int64_t BO, int64_t HW,
                                 float eps, int amode, int smode) {
  const int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (t >= BO * HW) return;
  const int64_t bo = t / HW, p = t % HW;
  const float2* z = eo + bo * S * HW + p;
  float an[S], re[S], im[S];
  float mx = 0.f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const float2 v = z[s * HW];
    re[s] = v.x;
    im[s] = v.y;
    an[s] = cabs_(v.x, v.y, amode);
    mx = s == 0 ? an[0] : fmaxf(mx, an[s]);
  }
  const float sA = sum4(an, smode), sE = sum4(re, smode), sO = sum4(im, smode);
  const float xe = __fadd_rn(sqrtf(__fadd_rn(__fmul_rn(sE, sE), __fmul_rn(sO, sO))), eps);
  const float me = __fdiv_rn(sE, xe), mo = __fdiv_rn(sO, xe);
  float en[S];
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const float a = __fadd_rn(__fmul_rn(re[s], me), __fmul_rn(im[s], mo));
    const float b = fabsf(__fsub_rn(__fmul_rn(re[s], mo), __fmul_rn(im[s], me)));
    en[s] = __fsub_rn(a, b);
  }
  sumAn[t] = sA;
  maxAn[t] = mx;
  energy[t] = sum4(en, smode);
  an0[t] = an[0];
}

// per (b, pixel): M, m, A
__global__ void pc_moments_kernel(const float* __restrict__ sumAn, const float* __restrict__ maxAn,
                                  const float* __restrict__ energy, const float* __restrict__ noise,
                                  const float* __restrict__ cs, const float* __restrict__ sn, float* __restrict__ M,
                                  float* __restrict__ m, uint8_t* __restrict__ A, int64_t B, int64_t HW, float eps,
                                  float cutoff, float g, float r_sm1, float r_c2, float c4, int omode) {
  // r_sm1 = 1 / (S - 1), r_c2 = 1 / (O / 2): torch's float32 reciprocals of the scalar divisors; c4 = 4 / O
  const int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (t >= B * HW) return;
  const int64_t b = t / HW, p = t % HW;
  float px2[O], py2[O], pxy[O];
  float best = 0.f;
  int arg = 0;
#pragma unroll
  for (int o = 0; o < O; ++o) {
    const int64_t i = (b * O + o) * HW + p;
    const float sA = sumAn[i];
    if (o == 0 || sA > best) { best = sA; arg = o; }       // first maximum
    const float en = fmaxf(__fsub_rn(energy[i], noise[b * O + o]), 0.f);
    const float width = __fmul_rn(__fsub_rn(__fdiv_rn(sA, __fadd_rn(maxAn[i], eps)), 1.f), r_sm1);
    const float w = __fmul_rn(__frcp_rn(__fadd_rn(1.f, expf(__fmul_rn(__fsub_rn(cutoff, width), g)))), 1.f);
    const float pc = __fdiv_rn(__fmul_rn(w, en), __fadd_rn(sA, eps));
    const float a = __fmul_rn(pc, cs[o]), bb = __fmul_rn(pc, sn[o]);
    px2[o] = __fmul_rn(a, a);
    py2[o] = __fmul_rn(bb, bb);
    pxy[o] = __fmul_rn(__fmul_rn(__fmul_rn(pc, pc), cs[o]), sn[o]);
  }
  const float covx = __fmul_rn(sum6(px2, omode), r_c2);
  const float covy = __fmul_rn(sum6(py2, omode), r_c2);
  const float covxy = __fmul_rn(sum6(pxy, omode), c4);
  const float d = __fsub_rn(covx, covy);
  const float denom = __fadd_rn(sqrtf(__fadd_rn(__fmul_rn(covxy, covxy), __fmul_rn(d, d))), eps);
  const float sxy = __fadd_rn(covy, covx);
  M[t] = __fmul_rn(__fadd_rn(sxy, denom), 0.5f);    // / 2 -> * (1 / 2), exact either way
  m[t] = __fmul_rn(__fsub_rn(sxy, denom), 0.5f);
  A[t] = (uint8_t)arg;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> pc_scales_cuda(const at::Tensor& eo, double eps,
                                                                          int64_t amode, int64_t smode) {
  TORCH_CHECK(eo.is_cuda() && eo.scalar_type() == at::kComplexFloat && eo.is_contiguous() && eo.dim() == 5 &&
              eo.size(1) == O && eo.size(2) == S, "eo: contiguous (B, 6, 4, H, W) complex64 CUDA");
  c10::cuda::CUDAGuard g(eo.device());
  const int64_t B = eo.size(0), HW = eo.size(3) * eo.size(4);
  auto opt = eo.options().dtype(at::kFloat);
  auto sumAn = at::empty({B, O, eo.size(3), eo.size(4)}, opt);
  auto maxAn = at::empty_like(sumAn), energy = at::empty_like(sumAn), an0 = at::empty_like(sumAn);
  const int64_t n = B * O * HW;
  if (n) pc_scales_kernel<<<(unsigned)((n + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const float2*>(eo.data_ptr<c10::complex<float>>()), sumAn.data_ptr<float>(),
      maxAn.data_ptr<float>(), energy.data_ptr<float>(), an0.data_ptr<float>(), B * O, HW, (float)eps, (int)amode,
      (int)smode);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {sumAn, maxAn, energy, an0};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> pc_moments_cuda(const at::Tensor& sumAn, const at::Tensor& maxAn,
                                                               const at::Tensor& energy, const at::Tensor& noise,
                                                               const at::Tensor& cs, const at::Tensor& sn, double eps,
                                                               double cutoff, double g, int64_t omode) {
  for (const auto* t : {&sumAn, &maxAn, &energy, &noise, &cs, &sn})
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kFloat && t->is_contiguous(), "float32 contiguous CUDA");
  TORCH_CHECK(sumAn.dim() == 4 && sumAn.size(1) == O && noise.numel() == sumAn.size(0) * O && cs.numel() == O &&
              sn.numel() == O, "shapes");
  c10::cuda::CUDAGuard gd(sumAn.device());
  const int64_t B = sumAn.size(0), HW = sumAn.size(2) * sumAn.size(3);
  auto M = at::empty({B, sumAn.size(2), sumAn.size(3)}, sumAn.options());
  auto m = at::empty_like(M);
  auto A = at::empty(M.sizes(), M.options().dtype(at::kByte));
  const int64_t n = B * HW;
  if (n) pc_moments_kernel<<<(unsigned)((n + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      sumAn.data_ptr<float>(), maxAn.data_ptr<float>(), energy.data_ptr<float>(), noise.data_ptr<float>(),
      cs.data_ptr<float>(), sn.data_ptr<float>(), M.data_ptr<float>(), m.data_ptr<float>(), A.data_ptr<uint8_t>(), B,
      HW, (float)eps, (float)cutoff, (float)g, 1.0f / (float)(S - 1), 1.0f / (float)(O / 2.0), (float)(4.0 / O), (int)omode);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {M, m, A};
}

}  // namespace

TORCH_LIBRARY_IMPL(sdk, CUDA, m) {
  m.impl("pc_scales", &pc_scales_cuda);
  m.impl("pc_moments", &pc_moments_cuda);
}
