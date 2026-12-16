#include "gpu_test_util.h"

#include "metalsci/metal/metal_context.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/ops/elementwise.h"

namespace testutil {

metalsci::MetalContext& ctx() { return metalsci::MetalContext::instance(); }

metalsci::KernelLibrary& lib() {
  static metalsci::KernelLibrary l(metalsci::MetalContext::instance());
  static int once = (metalsci::register_elementwise_kernels(l), 0);
  (void)once;
  return l;
}

}  // namespace testutil
