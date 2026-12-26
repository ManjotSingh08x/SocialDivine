// sdk::gauss7 / sdk::sobel_orient: thermal_geoloc/dsmac._grad + the per-pixel maths of orient_scores, fused.
//
// Reference (Python, thermal_geoloc/dsmac.py):
//   x  = conv2d(pad(I, 3, replicate), G7)                           G7 = outer(cv2 Gaussian(7, 1)) float32
//   gx = conv2d(pad(x, 1, replicate), Sx / 8); gy = ... Sx^T / 8   (cross-correlation, cuDNN)
//   mag = sqrt(gx*gx + gy*gy) * V;  ang2 = 2 * atan2(gy, gx)
//   G[:H, :W] = polar(mag, ang2) in a zero (fh, fw) complex64 buffer;  mag*mag feeds the energy correlation
//
// The per-pixel maths after the convolutions uses the operations torch runs, one rounding each (__fmul_rn /
// __fadd_rn, IEEE sqrtf, atan2f, cosf, sinf), so given the same gx, gy it is bit-identical. Whether the
// convolutions can be is an experiment: `mode` picks the accumulation, tests/test_kernels_dsmac_grad.py reports which
// mode (if any) reproduces cuDNN under the production flags.
//   mode 0: fp32 fmaf, taps row-major (ky outer, kx inner), acc from 0
//   mode 1: as 0 with inputs and weights rounded to TF32 (cuDNN's default on Ampere for float32 convolutions)
//   mode 2: separate __fmul_rn + __fadd_rn, row-major
//   mode 3: fp32 fmaf, taps column-major (kx outer, ky inner)
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <tuple>

namespace {

__device__ __forceinline__ float tf32(float x) {
  uint32_t u;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(u) : "f"(x));
  return __uint_as_float(u);
}

__device__ __forceinline__ float tap(float acc, float w, float v, int mode) {
  if (mode == 1) return fmaf(tf32(w), tf32(v), acc);
  if (mode == 2) return __fadd_rn(acc, __fmul_rn(w, v));
  return fmaf(w, v, acc);
}

__device__ __forceinline__ int clampi(int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); }

constexpr int TB = 16;  // output tile side

// (2R+1)^2 cross-correlation with replicate borders, shared-memory tile with an R halo.
template <int R>
__global__ void conv_replicate(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                               int H, int W, int mode) {
  constexpr int K = 2 * R + 1, S = TB + 2 * R;
  __shared__ float tile[S][S + 1];
  __shared__ float wk[K * K];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int ox = blockIdx.x * TB, oy = blockIdx.y * TB;
  for (int i = ty * TB + tx; i < K * K; i += TB * TB) wk[i] = w[i];
  for (int yy = ty; yy < S; yy += TB)
    for (int xx = tx; xx < S; xx += TB)
      tile[yy][xx] = x[(int64_t)clampi(oy + yy - R, H - 1) * W + clampi(ox + xx - R, W - 1)];
  __syncthreads();
  const int X = ox + tx, Y = oy + ty;
  if (X >= W || Y >= H) return;
  float acc = 0.f;
  if (mode == 3) {
    for (int kx = 0; kx < K; ++kx)
      for (int ky = 0; ky < K; ++ky) acc = tap(acc, wk[ky * K + kx], tile[ty + ky][tx + kx], 0);
  } else {
    for (int ky = 0; ky < K; ++ky)
      for (int kx = 0; kx < K; ++kx) acc = tap(acc, wk[ky * K + kx], tile[ty + ky][tx + kx], mode);
  }
  y[(int64_t)Y * W + X] = acc;
}

__device__ __forceinline__ float sobel(const float* __restrict__ x, int X, int Y, int H, int W,
                                       const float* __restrict__ k, int mode) {
  float acc = 0.f;
  if (mode == 3) {
    for (int kx = 0; kx < 3; ++kx)
      for (int ky = 0; ky < 3; ++ky)
        acc = tap(acc, k[ky * 3 + kx], x[(int64_t)clampi(Y + ky - 1, H - 1) * W + clampi(X + kx - 1, W - 1)], 0);
  } else {
    for (int ky = 0; ky < 3; ++ky)
      for (int kx = 0; kx < 3; ++kx)
        acc = tap(acc, k[ky * 3 + kx], x[(int64_t)clampi(Y + ky - 1, H - 1) * W + clampi(X + kx - 1, W - 1)], mode);
  }
  return acc;
}

__constant__ float kSx[9] = {-0.125f, 0.f, 0.125f, -0.25f, 0.f, 0.25f, -0.125f, 0.f, 0.125f};
__constant__ float kSy[9] = {-0.125f, -0.25f, -0.125f, 0.f, 0.f, 0.f, 0.125f, 0.25f, 0.125f};

// Over the whole (fh, fw) FFT buffer: inside (H, W) the orientation field, outside zero (no separate zero fill).
__global__ void sobel_orient_kernel(const float* __restrict__ xb, const float* __restrict__ V,
                                    float2* __restrict__ G, float* __restrict__ mag2, float* __restrict__ gxo,
                                    float* __restrict__ gyo, int H, int W, int fh, int fw, int mode) {
  // G == nullptr: only mag2 (and gx / gy), over (H, W); mag2 == nullptr: only G, over (fh, fw)
  const int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  const int cw = G != nullptr ? fw : W;
  if (t >= (int64_t)(G != nullptr ? fh : H) * cw) return;
  const int Y = (int)(t / cw), X = (int)(t % cw);
  if (Y >= H || X >= W) {
    G[t] = make_float2(0.f, 0.f);    // only reached with G (outside the image, inside the FFT buffer)
    return;
  }
  const float gx = sobel(xb, X, Y, H, W, kSx, mode);
  const float gy = sobel(xb, X, Y, H, W, kSy, mode);
  const int64_t o = (int64_t)Y * W + X;
  if (gxo != nullptr) { gxo[o] = gx; gyo[o] = gy; }
  // torch: sqrt(gx*gx + gy*gy) * V, 2 * atan2(gy, gx), polar(mag, ang2) = (mag*cos, mag*sin): one rounding per op
  const float mag = __fmul_rn(sqrtf(__fadd_rn(__fmul_rn(gx, gx), __fmul_rn(gy, gy))), V[o]);
  if (mag2 != nullptr) mag2[o] = __fmul_rn(mag, mag);
  if (G != nullptr) {
    const float ang2 = __fmul_rn(2.f, atan2f(gy, gx));
    G[t] = make_float2(__fmul_rn(mag, cosf(ang2)), __fmul_rn(mag, sinf(ang2)));
  }
}

void check2d(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.dim() == 2 && t.scalar_type() == at::kFloat, name, ": (H, W) float32 CUDA");
}

at::Tensor gauss7_cuda(const at::Tensor& x_in, const at::Tensor& w_in, int64_t mode) {
  check2d(x_in, "x");
  TORCH_CHECK(w_in.numel() == 49 && w_in.scalar_type() == at::kFloat && w_in.is_cuda(), "w: 7x7 float32 CUDA");
  c10::cuda::CUDAGuard guard(x_in.device());
  auto x = x_in.contiguous();
  auto w = w_in.contiguous();
  const int H = (int)x.size(0), W = (int)x.size(1);
  auto y = at::empty_like(x);
  dim3 b(TB, TB), g((W + TB - 1) / TB, (H + TB - 1) / TB);
  conv_replicate<3><<<g, b, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), w.data_ptr<float>(),
                                                                   y.data_ptr<float>(), H, W, (int)mode);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

// -> (G complex64 (fh, fw), mag*mag (H, W), gx (H, W), gy (H, W)); gx / gy only when want_grad.
// what: 1 = G only, 2 = mag2 only, 3 = both (an output not asked for comes back empty). Writing them in separate
// calls lets the caller free mag2 (after the energy correlation) before G exists: peak memory as the reference.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> sobel_orient_cuda(const at::Tensor& xb_in,
                                                                             const at::Tensor& V_in, int64_t fh,
                                                                             int64_t fw, int64_t mode,
                                                                             bool want_grad, int64_t what) {
  check2d(xb_in, "xb");
  check2d(V_in, "V");
  TORCH_CHECK(xb_in.sizes() == V_in.sizes(), "xb, V: same shape");
  const int H = (int)xb_in.size(0), W = (int)xb_in.size(1);
  TORCH_CHECK(fh >= H && fw >= W, "FFT buffer smaller than the image");
  c10::cuda::CUDAGuard guard(xb_in.device());
  auto xb = xb_in.contiguous();
  auto V = V_in.contiguous();
  TORCH_CHECK(what >= 1 && what <= 3, "what: 1 G, 2 mag2, 3 both");
  const bool wantG = what & 1, wantM = what & 2;
  auto G = wantG ? at::empty({fh, fw}, xb.options().dtype(at::kComplexFloat))
                 : at::empty({0}, xb.options().dtype(at::kComplexFloat));
  auto mag2 = wantM ? at::empty_like(xb) : at::empty({0}, xb.options());
  auto gx = want_grad ? at::empty_like(xb) : at::empty({0}, xb.options());   // empty unless asked for
  auto gy = want_grad ? at::empty_like(xb) : at::empty({0}, xb.options());
  const int64_t n = wantG ? fh * fw : (int64_t)H * W;
  sobel_orient_kernel<<<(unsigned)((n + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      xb.data_ptr<float>(), V.data_ptr<float>(),
      wantG ? reinterpret_cast<float2*>(G.data_ptr<c10::complex<float>>()) : nullptr,
      wantM ? mag2.data_ptr<float>() : nullptr, want_grad ? gx.data_ptr<float>() : nullptr,
      want_grad ? gy.data_ptr<float>() : nullptr, H, W, (int)fh, (int)fw, (int)mode);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {G, mag2, gx, gy};
}

}  // namespace

TORCH_LIBRARY_IMPL(sdk, CUDA, m) {
  m.impl("gauss7", &gauss7_cuda);
  m.impl("sobel_orient", &sobel_orient_cuda);
}
