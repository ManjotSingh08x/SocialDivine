// sdk::render_window: one map file's contribution to MapSet.render (thermal_geoloc/mapsrc.py), on the GPU.
//
// Reference, per map file (MapSource.render) and merge (MapSet._render):
//   map_x = (Ay @ mx @ Ax.T).astype(float32), map_y likewise      (_interp_grid: float64 BLAS, then rounded)
//   img   = cv2.remap(src, map_x, map_y, INTER_LINEAR, BORDER_CONSTANT 0)    src = LUT[block] (pyramid uint8)
//   cov   = cv2.remap(valid.astype(float32), ...) >= 0.999                     valid = block > 0
//   merge: pixels not yet valid take this file's img where cov passes (first file wins)
//
// The caller computes T = Ay @ mx (the identical numpy call) and passes it with Ax's two non-zeros per output
// column (rows of Ax have exactly two: x0 and x0 + 1). The kernel does the second product and everything after.
// imode: how the two float64 products are summed (to match OpenBLAS's dgemm):
//   0  fma(t1, w1, t0 * w0)        sequential fused multiply-add over k (k0 then k0 + 1)
//   1  t0 * w0 + t1 * w1           each rounded
//   2  fma(t0, w0, t1 * w1)        sequential fma, k descending
// rmode: how OpenCV's remapBilinear sums S0*w0 + S1*w1 + S2*w2 + S3*w3 (float):
//   0  ((p0 + p1) + p2) + p3, every op rounded       1  fma chain from p0: fma(S3,w3, fma(S2,w2, fma(S1,w1, p0)))
//   2  fma(S3,w3, fma(S2,w2, fma(S0,w0, p1)))         3  fma(S0,w0, p1) + fma(S2,w2, p3)
// OpenCV's float-map path: X = cvRound(map_x * 32) (half to even), source pixel X >> 5 (saturated to short),
// weights from the 32 x 32 table of products (1 - fy, fy) x (1 - fx, fx) (exact: multiples of 1/1024).
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

namespace {

__device__ __forceinline__ double interp2(double t0, double w0, double t1, double w1, int imode) {
  if (imode == 1) return __dadd_rn(__dmul_rn(t0, w0), __dmul_rn(t1, w1));
  if (imode == 2) return __fma_rn(t0, w0, __dmul_rn(t1, w1));
  return __fma_rn(t1, w1, __dmul_rn(t0, w0));
}

__device__ __forceinline__ float sum4(float S0, float S1, float S2, float S3, const float* w, int rmode) {
  switch (rmode) {
    case 0:
      return __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(S0, w[0]), __fmul_rn(S1, w[1])), __fmul_rn(S2, w[2])),
                       __fmul_rn(S3, w[3]));
    case 2:
      return __fmaf_rn(S3, w[3], __fmaf_rn(S2, w[2], __fmaf_rn(S0, w[0], __fmul_rn(S1, w[1]))));
    case 3:
      return __fadd_rn(__fmaf_rn(S0, w[0], __fmul_rn(S1, w[1])), __fmaf_rn(S2, w[2], __fmul_rn(S3, w[3])));
    default:
      return __fmaf_rn(S3, w[3], __fmaf_rn(S2, w[2], __fmaf_rn(S1, w[1], __fmul_rn(S0, w[0]))));
  }
}

__device__ __forceinline__ int sat_short(int v) { return v < -32768 ? -32768 : (v > 32767 ? 32767 : v); }

// U8: src is the uint8 pyramid block (value = lut[b], valid = b > 0); else src float32 + valid uint8 (native read).
template <bool U8>
__global__ void render_window_kernel(const double* __restrict__ Tx, const double* __restrict__ Ty,
                                     const int* __restrict__ ak0, const double* __restrict__ aw, int Hw, int Ww,
                                     const void* __restrict__ srcp, const uint8_t* __restrict__ validp,
                                     const float* __restrict__ lut, int sh, int sw, const float* __restrict__ tab,
                                     float* __restrict__ img, bool* __restrict__ acc, int W, int v0, int u0,
                                     int imode, int rmode, float* __restrict__ dbg) {
  const int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (t >= (int64_t)Hw * Ww) return;
  const int i = (int)(t / Ww), j = (int)(t % Ww);
  const int k0 = ak0[j];
  const double w0 = aw[2 * j], w1 = aw[2 * j + 1];
  const float mxf = __double2float_rn(interp2(Tx[i * 17 + k0], w0, Tx[i * 17 + k0 + 1], w1, imode));
  const float myf = __double2float_rn(interp2(Ty[i * 17 + k0], w0, Ty[i * 17 + k0 + 1], w1, imode));
  const int X = __float2int_rn(__fmul_rn(mxf, 32.f)), Y = __float2int_rn(__fmul_rn(myf, 32.f));
  const int sx = sat_short(X >> 5), sy = sat_short(Y >> 5);
  const float* w = tab + (((Y & 31) << 5) + (X & 31)) * 4;
  float val = 0.f, cov = 0.f;
  const bool full = (unsigned)sx < (unsigned)max(sw - 1, 0) && (unsigned)sy < (unsigned)max(sh - 1, 0);
  const bool none = sx >= sw || sx + 1 < 0 || sy >= sh || sy + 1 < 0;
  if (!none) {
    float S[4], V[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int x = sx + (c & 1), y = sy + (c >> 1);
      const bool in = full || (x >= 0 && x < sw && y >= 0 && y < sh);
      if (in) {
        const int64_t o = (int64_t)y * sw + x;
        if (U8) {
          const uint8_t b = static_cast<const uint8_t*>(srcp)[o];
          S[c] = lut[b];
          V[c] = b > 0 ? 1.f : 0.f;
        } else {
          S[c] = static_cast<const float*>(srcp)[o];
          V[c] = validp[o] ? 1.f : 0.f;
        }
      } else {
        S[c] = 0.f;   // BORDER_CONSTANT, cval 0
        V[c] = 0.f;
      }
    }
    val = sum4(S[0], S[1], S[2], S[3], w, rmode);
    cov = sum4(V[0], V[1], V[2], V[3], w, rmode);
  }
  if (dbg != nullptr) {
    const int64_t n = (int64_t)Hw * Ww;
    dbg[t] = mxf;
    dbg[n + t] = myf;
    dbg[2 * n + t] = val;
    dbg[3 * n + t] = cov;
  }
  const int64_t p = (int64_t)(v0 + i) * W + (u0 + j);
  if (!acc[p] && cov >= 0.999f) {
    img[p] = val;
    acc[p] = true;
  }
}

void render_window_cuda(const at::Tensor& Tx, const at::Tensor& Ty, const at::Tensor& ak0, const at::Tensor& aw,
                        const at::Tensor& src, const c10::optional<at::Tensor>& valid, const at::Tensor& lut,
                        const at::Tensor& tab, const at::Tensor& img, const at::Tensor& acc, int64_t v0, int64_t u0,
                        int64_t imode, int64_t rmode, const c10::optional<at::Tensor>& dbg) {
  TORCH_CHECK(Tx.is_cuda() && Tx.scalar_type() == at::kDouble && Tx.dim() == 2 && Tx.size(1) == 17 &&
              Tx.is_contiguous() && Ty.sizes() == Tx.sizes() && Ty.is_contiguous() && Ty.scalar_type() == at::kDouble,
              "Tx, Ty: contiguous (Hw, 17) float64 CUDA");
  const int Hw = (int)Tx.size(0), Ww = (int)ak0.size(0);
  TORCH_CHECK(ak0.is_cuda() && ak0.scalar_type() == at::kInt && ak0.is_contiguous(), "ak0: int32 (Ww,)");
  TORCH_CHECK(aw.is_cuda() && aw.scalar_type() == at::kDouble && aw.is_contiguous() && aw.numel() == 2 * Ww,
              "aw: float64 (Ww, 2)");
  TORCH_CHECK(src.is_cuda() && src.dim() == 2 && src.is_contiguous(), "src: contiguous 2-D CUDA");
  const bool u8 = src.scalar_type() == at::kByte;
  TORCH_CHECK(u8 || (src.scalar_type() == at::kFloat && valid.has_value() && valid->is_cuda() &&
                     valid->scalar_type() == at::kByte && valid->sizes() == src.sizes() && valid->is_contiguous()),
              "src: uint8 block, or float32 with a uint8 valid of the same shape");
  TORCH_CHECK(lut.is_cuda() && lut.scalar_type() == at::kFloat && lut.numel() == 256, "lut: 256 float32");
  TORCH_CHECK(tab.is_cuda() && tab.scalar_type() == at::kFloat && tab.numel() == 32 * 32 * 4, "tab: 4096 float32");
  TORCH_CHECK(img.is_cuda() && img.scalar_type() == at::kFloat && img.dim() == 2 && img.is_contiguous(), "img");
  TORCH_CHECK(acc.is_cuda() && acc.scalar_type() == at::kBool && acc.sizes() == img.sizes() && acc.is_contiguous(),
              "acc");
  const int H = (int)img.size(0), W = (int)img.size(1);
  TORCH_CHECK(v0 >= 0 && u0 >= 0 && v0 + Hw <= H && u0 + Ww <= W, "window outside the output");
  float* dbgp = nullptr;
  if (dbg.has_value()) {
    TORCH_CHECK(dbg->is_cuda() && dbg->scalar_type() == at::kFloat && dbg->is_contiguous() &&
                dbg->numel() == 4 * (int64_t)Hw * Ww, "dbg: float32 (4, Hw, Ww)");
    dbgp = dbg->data_ptr<float>();
  }
  c10::cuda::CUDAGuard guard(img.device());
  const int64_t n = (int64_t)Hw * Ww;
  if (n == 0) return;
  const unsigned blocks = (unsigned)((n + 255) / 256);
  auto stream = at::cuda::getCurrentCUDAStream();
  const int sh = (int)src.size(0), sw = (int)src.size(1);
  if (u8) {
    render_window_kernel<true><<<blocks, 256, 0, stream>>>(
        Tx.data_ptr<double>(), Ty.data_ptr<double>(), ak0.data_ptr<int>(), aw.data_ptr<double>(), Hw, Ww,
        src.data_ptr<uint8_t>(), nullptr, lut.data_ptr<float>(), sh, sw, tab.data_ptr<float>(), img.data_ptr<float>(),
        acc.data_ptr<bool>(), W, (int)v0, (int)u0, (int)imode, (int)rmode, dbgp);
  } else {
    render_window_kernel<false><<<blocks, 256, 0, stream>>>(
        Tx.data_ptr<double>(), Ty.data_ptr<double>(), ak0.data_ptr<int>(), aw.data_ptr<double>(), Hw, Ww,
        src.data_ptr<float>(), valid->data_ptr<uint8_t>(), lut.data_ptr<float>(), sh, sw, tab.data_ptr<float>(),
        img.data_ptr<float>(), acc.data_ptr<bool>(), W, (int)v0, (int)u0, (int)imode, (int)rmode, dbgp);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

TORCH_LIBRARY_IMPL(sdk, CUDA, m) { m.impl("render_window", &render_window_cuda); }
