#include "metalsci/capi/metal_capi.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/runtime/dispatcher.h"
#include "kernels_kalman.h"
#include <algorithm>
#include <cstring>

using namespace metalsci;

int metal_kalman(int steps, int batch, int n, int m, int schedules, const float* a, const float* gain,
                 const float* observations, const float* x0, float* states) {
  if (steps < 1 || batch < 1 || n < 1 || n > 16 || m < 1 ||
      (schedules != 1 && schedules != batch) || !a || !gain || !observations || !x0 || !states ||
      int64_t(steps) * std::max<int64_t>(int64_t(n) * schedules, batch) > UINT32_MAX / uint32_t(std::max(n, m))) return 2;
  try {
    auto& ctx = MetalContext::instance();
    static KernelLibrary lib(ctx);
    static const bool ready = (lib.add_source("kalman", kernels::kalman_msl), true);
    (void)ready;
    auto transition = ctx.from_host(a, {steps, schedules, n, n}, DType::F32);
    auto k = ctx.from_host(gain, {steps, schedules, n, m}, DType::F32);
    auto z = ctx.from_host(observations, {steps, batch, m}, DType::F32);
    auto initial = ctx.from_host(x0, {batch, n}, DType::F32);
    auto out = ctx.alloc({steps, batch, n}, DType::F32);
    int shape[] = {steps, batch, n, m, schedules};
    Dispatcher d(ctx);
    d.dispatch_1d(lib.pipeline("kalman_scan"),
                  {transition.get(), k.get(), z.get(), initial.get(), out.get()},
                  batch, shape, sizeof(shape));
    d.wait();
    std::memcpy(states, out->contents(), out->num_elements() * sizeof(float));
    return 0;
  } catch (...) { return 1; }
}
