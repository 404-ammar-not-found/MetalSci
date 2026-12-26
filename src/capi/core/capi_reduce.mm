#include "metalsci/capi/metal_capi.h"
#include "../buffer_handle.h"
#include "metalsci/metal/dtype.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/reduce.h"
#include "metalsci/runtime/dispatcher.h"

using namespace metalsci;

// --- Compensated reductions ----------------------------------------------------

namespace {
// Reduce kernels compiled once, on first use.
KernelLibrary& reduce_lib() {
  static KernelLibrary lib(MetalContext::instance());
  static int once = (register_reduce_kernels(lib), 0);
  (void)once;
  return lib;
}
}  // namespace

int metal_reduce_sum_f32(const float* x, int64_t n, int compensated, float* out) {
  if (!x || !out || n<0 || n>UINT32_MAX) return 2;
  try {
    MetalContext& ctx = MetalContext::instance();
    Dispatcher disp(ctx);
    auto dx = ctx.from_host(x, {n}, DType::F32);
    *out = reduce_sum_f32(ctx, reduce_lib(), disp, *dx, n, compensated != 0);
    return 0;
  } catch (...) {
    return 1;
  }
}

int metal_reduce_sum_resident(metal_buffer_t x, int64_t n, int compensated,
                              float* out) {
  if (!x || !out) return 2;
  try {
    auto& b = *static_cast<BufferHandle*>(x);
    MetalContext& ctx = MetalContext::instance();
    Dispatcher disp(ctx);
    *out = reduce_sum_f32(ctx, reduce_lib(), disp, *b, n, compensated != 0);
    return 0;
  } catch (...) {
    return 1;
  }
}
