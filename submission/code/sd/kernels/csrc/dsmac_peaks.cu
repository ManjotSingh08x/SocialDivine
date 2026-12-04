// sdk::dsmac_peaks: sd/dsmac.peaks (greedy NMS over local maxima of the DSMAC score map), same results bit for bit.
//
// Reference (Python):
//   S2 = where(ok, S, -1e9); mx = max_pool rows (2r+1) then columns (2r+1) of S2, -inf padding
//   cand = nonzero((S2 == mx) & ok)                       row-major
//   cand = cand[argsort(S2[cand], descending=True)][:20k] same ATen argsort call, same input order -> same order
//   greedy: keep (y, x) if (y-a)^2 + (x-b)^2 > nms_px^2 for every kept (a, b), until k kept
//
// The (2r+1) window max is a van Herk / Gil-Werman filter (prefix / suffix max inside segments of length 2r+1):
// 3 compares per pixel per pass instead of 2r+1, exact because max only compares values. The -1e9 fill is fused
// into the first pass, the local-max test into one kernel; the greedy NMS (<= 20k x k) runs in C++ on the host.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <vector>

namespace {

constexpr float kFill = -1e9f;

__device__ __forceinline__ float fmax_exact(float a, float b) { return a > b ? a : b; }

// Prefix (P) and suffix (Q) max inside each segment [s*w, min((s+1)*w, n)) of every line.
// Element (line l, pos i) at l*ls + i*es. Thread -> (line, segment), lines fastest (coalesced when ls == 1).
template <bool MASK>
__global__ void seg_scan(const float* __restrict__ x, const bool* __restrict__ ok, float* __restrict__ P,
                         float* __restrict__ Q, int lines, int n, int64_t ls, int64_t es, int w) {
  const int nseg = (n + w - 1) / w;
  const int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (t >= (int64_t)lines * nseg) return;
  const int l = (int)(t % lines), s = (int)(t / lines);
  const int a = s * w, b = min(a + w, n);
  const int64_t base = l * ls;
  float m = -INFINITY;
  for (int i = a; i < b; ++i) {
    const int64_t o = base + i * es;
    float v = x[o];
    if (MASK && !ok[o]) v = kFill;
    m = fmax_exact(m, v);
    P[o] = m;
  }
  m = -INFINITY;
  for (int i = b - 1; i >= a; --i) {
    const int64_t o = base + i * es;
    float v = x[o];
    if (MASK && !ok[o]) v = kFill;
    m = fmax_exact(m, v);
    Q[o] = m;
  }
}

// out[l, i] = max over [max(0, i-r), min(n-1, i+r)] from the segment prefix / suffix maxima.
__global__ void seg_combine(const float* __restrict__ P, const float* __restrict__ Q, float* __restrict__ out,
                            int lines, int n, int64_t ls, int64_t es, int r) {
  const int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (t >= (int64_t)lines * n) return;
  const int l = (int)(t % lines), i = (int)(t / lines);
  const int w = 2 * r + 1;
  const int lo = max(0, i - r), hi = min(n - 1, i + r);
  const int64_t base = l * ls;
  float v;
  if (lo / w != hi / w) {
    v = fmax_exact(Q[base + lo * es], P[base + hi * es]);
  } else if (lo % w == 0) {
    v = P[base + hi * es];    // window starts at its segment's start
  } else {
    v = Q[base + lo * es];    // window ends at the line's end (only case left for a window inside one segment)
  }
  out[base + i * es] = v;
}

// Row pass in shared memory: one block per row, coalesced load / store (the strided seg_scan over rows was
// ~100 ms on a 3.9k map on the Orin). smem: X (W) then P (W); Q overwrites X in place.
__global__ void row_max_smem(const float* __restrict__ x, const bool* __restrict__ ok, float* __restrict__ out,
                             int W, int r) {
  extern __shared__ float sm[];
  float* X = sm;
  float* P = sm + W;
  const int w = 2 * r + 1;
  const int64_t base = (int64_t)blockIdx.x * W;
  for (int i = threadIdx.x; i < W; i += blockDim.x) X[i] = ok[base + i] ? x[base + i] : kFill;
  __syncthreads();
  const int nseg = (W + w - 1) / w;
  for (int s = threadIdx.x; s < nseg; s += blockDim.x) {
    const int a = s * w, b = min(a + w, W);
    float m = -INFINITY;
    for (int i = a; i < b; ++i) { m = fmax_exact(m, X[i]); P[i] = m; }
    m = -INFINITY;
    for (int i = b - 1; i >= a; --i) { m = fmax_exact(m, X[i]); X[i] = m; }   // X becomes Q
  }
  __syncthreads();
  for (int i = threadIdx.x; i < W; i += blockDim.x) {
    const int lo = max(0, i - r), hi = min(W - 1, i + r);
    float v;
    if (lo / w != hi / w) v = fmax_exact(X[lo], P[hi]);
    else if (lo % w == 0) v = P[hi];
    else v = X[lo];
    out[base + i] = v;
  }
}

__global__ void local_max(const float* __restrict__ S, const bool* __restrict__ ok, const float* __restrict__ mx,
                          bool* __restrict__ m, int64_t n) {
  const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i < n) m[i] = ok[i] && (S[i] == mx[i]);   // ok -> S2 == S
}

inline unsigned blocks(int64_t n, int t) { return (unsigned)((n + t - 1) / t); }

// Separable (2r+1)^2 max filter of where(ok, S, -1e9); returns mx (H, W).
at::Tensor window_max(const at::Tensor& S, const at::Tensor& ok, int r) {
  const int H = (int)S.size(0), W = (int)S.size(1), w = 2 * r + 1;
  auto stream = at::cuda::getCurrentCUDAStream();
  auto P = at::empty_like(S), Q = at::empty_like(S), rowmax = at::empty_like(S);
  const int T = 256;
  // rows: shared memory (one block per row) when 2 W floats fit, else the strided global-memory path
  int dev = 0, smem_max = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&smem_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  const size_t smem = 2 * (size_t)W * sizeof(float);
  if (smem <= (size_t)smem_max) {
    if (smem > 48 * 1024)
      C10_CUDA_CHECK(cudaFuncSetAttribute(row_max_smem, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    row_max_smem<<<H, T, smem, stream>>>(S.data_ptr<float>(), ok.data_ptr<bool>(), rowmax.data_ptr<float>(), W, r);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    // lines = H rows (stride W), positions along x (stride 1)
    seg_scan<true><<<blocks((int64_t)H * ((W + w - 1) / w), T), T, 0, stream>>>(
        S.data_ptr<float>(), ok.data_ptr<bool>(), P.data_ptr<float>(), Q.data_ptr<float>(), H, W, W, 1, w);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    seg_combine<<<blocks((int64_t)H * W, T), T, 0, stream>>>(P.data_ptr<float>(), Q.data_ptr<float>(),
                                                             rowmax.data_ptr<float>(), H, W, W, 1, r);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  // columns: lines = W columns (stride 1, coalesced), positions along y (stride W)
  auto mx = at::empty_like(S);
  seg_scan<false><<<blocks((int64_t)W * ((H + w - 1) / w), T), T, 0, stream>>>(
      rowmax.data_ptr<float>(), nullptr, P.data_ptr<float>(), Q.data_ptr<float>(), W, H, 1, W, w);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  seg_combine<<<blocks((int64_t)H * W, T), T, 0, stream>>>(P.data_ptr<float>(), Q.data_ptr<float>(),
                                                           mx.data_ptr<float>(), W, H, 1, W, r);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return mx;
}

// Exposed for the equivalence test of the filter alone.
at::Tensor dsmac_window_max_cuda(const at::Tensor& S_in, const at::Tensor& ok_in, double nms_px) {
  TORCH_CHECK(S_in.is_cuda() && S_in.dim() == 2 && S_in.scalar_type() == at::kFloat, "S: (H, W) float32 CUDA");
  TORCH_CHECK(ok_in.is_cuda() && ok_in.sizes() == S_in.sizes() && ok_in.scalar_type() == at::kBool, "ok: bool");
  c10::cuda::CUDAGuard guard(S_in.device());
  const int r = std::max(1, (int)nms_px);    // Python: max(1, int(nms_px)), int() truncates toward zero
  return window_max(S_in.contiguous(), ok_in.contiguous(), r);
}

at::Tensor dsmac_peaks_cuda(const at::Tensor& S_in, const at::Tensor& ok_in, double nms_px, int64_t k) {
  TORCH_CHECK(S_in.is_cuda() && S_in.dim() == 2 && S_in.scalar_type() == at::kFloat, "S: (H, W) float32 CUDA");
  TORCH_CHECK(ok_in.is_cuda() && ok_in.sizes() == S_in.sizes() && ok_in.scalar_type() == at::kBool, "ok: bool");
  c10::cuda::CUDAGuard guard(S_in.device());
  auto S = S_in.contiguous();
  auto ok = ok_in.contiguous();
  const int r = std::max(1, (int)nms_px);
  auto mx = window_max(S, ok, r);
  auto m = at::empty(S.sizes(), ok.options());
  const int64_t n = S.numel();
  local_max<<<blocks(n, 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      S.data_ptr<float>(), ok.data_ptr<bool>(), mx.data_ptr<float>(), m.data_ptr<bool>(), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto out_opts = at::TensorOptions().dtype(at::kLong);
  auto cand = at::nonzero(m);                        // (c, 2) row-major, as torch.nonzero in the reference
  if (cand.size(0) == 0) return at::empty({0, 2}, out_opts);
  auto flat = cand.select(1, 0) * S.size(1) + cand.select(1, 1);
  auto vals = S.view({-1}).index_select(0, flat);   // S2[cand] == S[cand] (ok there)
  auto order = at::argsort(vals, /*dim=*/-1, /*descending=*/true);   // the reference's torch.argsort(descending=True)
  auto top = cand.index_select(0, order).slice(0, 0, 20 * k).cpu();
  const int64_t c = top.size(0);
  const int64_t* p = top.data_ptr<int64_t>();
  const double r2 = nms_px * nms_px;
  std::vector<int64_t> kept;
  kept.reserve(2 * k);
  for (int64_t i = 0; i < c && (int64_t)kept.size() < 2 * k; ++i) {
    const int64_t y = p[2 * i], x = p[2 * i + 1];
    bool far = true;
    for (size_t j = 0; j < kept.size(); j += 2) {
      const int64_t dy = y - kept[j], dx = x - kept[j + 1];
      if (!((double)(dy * dy + dx * dx) > r2)) { far = false; break; }   // Python: int > float
    }
    if (far) { kept.push_back(y); kept.push_back(x); }
  }
  auto out = at::empty({(int64_t)kept.size() / 2, 2}, out_opts);
  std::copy(kept.begin(), kept.end(), out.data_ptr<int64_t>());
  return out;
}

}  // namespace

TORCH_LIBRARY_IMPL(sdk, CUDA, m) {
  m.impl("dsmac_window_max", &dsmac_window_max_cuda);
  m.impl("dsmac_peaks", &dsmac_peaks_cuda);
}
