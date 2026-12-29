#include "../buffer_handle.h"
#include "../last_error.h"
#include "metalsci/capi/metal_capi.h"
#include "metalsci/metal/dtype.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/cholesky.h"
#include <cstring>

using namespace metalsci;

// --- Blocked Cholesky
// ----------------------------------------------------------

int metal_cholesky_resident(metal_buffer_t A, int64_t n) {
  metalsci::capi::clear_last_error();
  if (!A)
    return -1;
  try {
    auto &b = *static_cast<BufferHandle *>(A);
    return cholesky_f32(MetalContext::instance(), cholesky_lib(), *b, n);
  } catch (const std::exception &e) {
    return metalsci::capi::fail(-1, e.what());
  } catch (...) {
    return metalsci::capi::fail(-1, "unknown error");
  }
}

int metal_cholesky_f32(float *A, int64_t n) {
  metalsci::capi::clear_last_error();
  if (!A || n < 1 || n > 65535)
    return -1;
  try {
    MetalContext &ctx = MetalContext::instance();
    auto d = ctx.from_host(A, {n, n}, DType::F32);
    int info = cholesky_f32(ctx, cholesky_lib(), *d, n);
    std::memcpy(A, d->contents(), sizeof(float) * static_cast<size_t>(n * n));
    return info;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(-1, e.what());
  } catch (...) {
    return metalsci::capi::fail(-1, "unknown error");
  }
}
