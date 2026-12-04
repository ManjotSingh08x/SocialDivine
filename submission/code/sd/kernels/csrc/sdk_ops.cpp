// torch.ops.sdk: schema definitions. CUDA implementations live in the *.cu files next to this one.
#include <torch/library.h>

TORCH_LIBRARY(sdk, m) {
  // smoke op: y = x + 1 (float32, CUDA). Proves the library loads and its kernels launch in this torch.
  m.def("ping(Tensor x) -> Tensor");
}
