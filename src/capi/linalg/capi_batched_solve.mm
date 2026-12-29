#include "../buffer_handle.h"
#include "../last_error.h"
#include "metalsci/capi/metal_capi.h"
#include "metalsci/metal/dtype.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/batched_solve.h"
#include "metalsci/runtime/dispatcher.h"
#include <cstring>

using namespace metalsci;

// --- Batched tiny-system solve
// -------------------------------------------------

namespace {
KernelLibrary &batched_solve_lib() {
  static KernelLibrary lib(MetalContext::instance(),
                           register_batched_solve_kernels);
  return lib;
}
} // namespace

int metal_batched_solve_f32(const float *A, const float *rhs, float *x,
                            float *pivmin, int64_t batch, int64_t n, int spd) {
  metalsci::capi::clear_last_error();
  if (!A || !rhs || !x || n < 2 || n > 8 || batch < 1 ||
      batch > UINT32_MAX / (n * n))
    return 2;
  try {
    MetalContext &ctx = MetalContext::instance();
    Dispatcher disp(ctx);
    auto dA = ctx.from_host(A, {batch, n, n}, DType::F32);
    auto dR = ctx.from_host(rhs, {batch, n}, DType::F32);
    auto dX = ctx.alloc({batch, n}, DType::F32);
    auto dP = ctx.alloc({batch}, DType::F32);
    batched_solve_f32(batched_solve_lib(), disp, *dA, *dR, *dX, *dP, batch, n,
                      spd != 0);
    disp.wait();
    std::memcpy(x, dX->contents(),
                sizeof(float) * static_cast<size_t>(batch * n));
    if (pivmin)
      std::memcpy(pivmin, dP->contents(),
                  sizeof(float) * static_cast<size_t>(batch));
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

int metal_batched_solve_resident(metal_buffer_t A, metal_buffer_t rhs,
                                 metal_buffer_t x, metal_buffer_t pivmin,
                                 int64_t batch, int64_t n, int spd) {
  metalsci::capi::clear_last_error();
  if (!A || !rhs || !x || n < 2 || n > 8 || batch < 1 ||
      batch > UINT32_MAX / (n * n))
    return 2;
  try {
    MetalContext &ctx = MetalContext::instance();
    Dispatcher disp(ctx);
    auto &dA = *static_cast<BufferHandle *>(A);
    auto &dR = *static_cast<BufferHandle *>(rhs);
    auto &dX = *static_cast<BufferHandle *>(x);
    // pivmin is optional; the kernel always writes it, so give it somewhere to
    // go.
    static thread_local std::shared_ptr<MetalBuffer> scratch;
    BufferHandle *dP = static_cast<BufferHandle *>(pivmin);
    if (!dP && (!scratch || scratch->num_elements() < batch))
      scratch = ctx.alloc({batch}, DType::F32);
    batched_solve_f32(batched_solve_lib(), disp, *dA, *dR, *dX,
                      dP ? **dP : *scratch, batch, n, spd != 0);
    disp.wait();
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

void metal_batched_solve_cpu_f32(const float *A, const float *rhs, float *x,
                                 int64_t batch, int64_t n) {
  metalsci::capi::clear_last_error();
  try {
    batched_solve_cpu_f32(A, rhs, x, batch, n);
  } catch (const std::exception &e) {
    metalsci::capi::record(e.what());
  } catch (...) {
    metalsci::capi::record("unknown error");
  }
}

int metal_batched_solve_cpu_ex(const float *A, const float *rhs, float *x,
                               float *pivmin, int64_t batch, int64_t n,
                               int spd) {
  metalsci::capi::clear_last_error();
  if (!A || !rhs || !x || n < 2 || n > 8 || batch <= 0 ||
      batch > UINT32_MAX / (n * n))
    return 2;
  try {
    batched_solve_cpu_ex(A, rhs, x, pivmin, batch, n, spd != 0);
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}
