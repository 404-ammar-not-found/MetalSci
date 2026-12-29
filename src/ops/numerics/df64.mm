#include "metalsci/ops/df64.h"

#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_buffer.h"
#include "metalsci/runtime/dispatcher.h"

#include "kernels_df64.h" // generated: metalsci::kernels::df64_msl

#include <cstdint>
#include <vector>

#include "metalsci/core/validation.h"

namespace metalsci {
namespace {
struct DFDims {
  uint32_t n;
};
} // namespace

void register_df64_kernels(KernelLibrary &lib) {
  lib.add_source("df64", kernels::df64_msl);
}

void df64_elementwise(KernelLibrary &lib, Dispatcher &disp, DF64Op op,
                      MetalBuffer &a, MetalBuffer &b, MetalBuffer &out,
                      int64_t n) {
  if (&a == &out || &b == &out)
    throw std::invalid_argument("df64 alias");
  const auto count = checked_extent(n, 2);
  for (auto *buf : {&a, &b, &out})
    require_f32(*buf, count);
  if (!n)
    return;
  const char *name = op == DF64Op::Add   ? "df64_add"
                     : op == DF64Op::Mul ? "df64_mul"
                                         : "df64_div";
  DFDims d{static_cast<uint32_t>(n)};
  std::vector<MetalBuffer *> bufs = {&a, &b, &out};
  disp.dispatch_1d(lib.pipeline(name), bufs, n, &d, sizeof(d));
}

void df64_stencil3(KernelLibrary &lib, Dispatcher &disp, MetalBuffer &x,
                   MetalBuffer &out, MetalBuffer &coef, int64_t n,
                   bool use_df64) {
  const auto count = checked_extent(n, use_df64 ? 2 : 1);
  require_f32(x, count);
  require_f32(out, count);
  require_f32(coef, use_df64 ? 6 : 3);
  if (&x == &out || &coef == &out)
    throw std::invalid_argument("stencil alias");
  if (!n)
    return;
  DFDims d{static_cast<uint32_t>(n)};
  std::vector<MetalBuffer *> bufs = {&x, &out, &coef};
  disp.dispatch_1d(lib.pipeline(use_df64 ? "df64_stencil3" : "f32_stencil3"),
                   bufs, n, &d, sizeof(d));
}

} // namespace metalsci
