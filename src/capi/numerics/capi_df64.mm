#include "../buffer_handle.h"
#include "../last_error.h"
#include "metalsci/capi/metal_capi.h"
#include "metalsci/metal/dtype.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/df64.h"
#include "metalsci/runtime/dispatcher.h"
#include <cstring>

using namespace metalsci;

// --- Double-single (df64) extended precision
// -----------------------------------

namespace {
KernelLibrary &df64_lib() {
  static KernelLibrary lib(MetalContext::instance(), register_df64_kernels);
  return lib;
}
} // namespace

int metal_df64_binop(const float *a, const float *b, float *out, int64_t n,
                     int op) {
  metalsci::capi::clear_last_error();
  if (!a || !b || !out || op < 0 || op > 2 || n < 0 || n > UINT32_MAX / 2)
    return 2;
  try {
    MetalContext &ctx = MetalContext::instance();
    Dispatcher disp(ctx);
    auto da = ctx.from_host(a, {n * 2}, DType::F32);
    auto db = ctx.from_host(b, {n * 2}, DType::F32);
    auto dout = ctx.alloc({n * 2}, DType::F32);
    const DF64Op o =
        op == 1 ? DF64Op::Mul : (op == 2 ? DF64Op::Div : DF64Op::Add);
    df64_elementwise(df64_lib(), disp, o, *da, *db, *dout, n);
    disp.wait();
    std::memcpy(out, dout->contents(),
                sizeof(float) * static_cast<size_t>(n * 2));
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

int metal_df64_binop_resident(metal_buffer_t a, metal_buffer_t b,
                              metal_buffer_t out, int64_t n, int op) {
  metalsci::capi::clear_last_error();
  if (!a || !b || !out || op < 0 || op > 2 || n < 0 || n > UINT32_MAX / 2)
    return 2;
  try {
    Dispatcher disp(MetalContext::instance());
    auto &da = *static_cast<BufferHandle *>(a);
    auto &db = *static_cast<BufferHandle *>(b);
    auto &dout = *static_cast<BufferHandle *>(out);
    const DF64Op o =
        op == 1 ? DF64Op::Mul : (op == 2 ? DF64Op::Div : DF64Op::Add);
    df64_elementwise(df64_lib(), disp, o, *da, *db, *dout, n);
    disp.wait();
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

int metal_df64_stencil3(const float *x, float *out, const float *coef,
                        int64_t n, int use_df64) {
  metalsci::capi::clear_last_error();
  if (!x || !out || !coef || n < 0 || n > UINT32_MAX / (use_df64 ? 2 : 1))
    return 2;
  try {
    MetalContext &ctx = MetalContext::instance();
    Dispatcher disp(ctx);
    const int64_t w = use_df64 ? 2 : 1;
    auto dx = ctx.from_host(x, {n * w}, DType::F32);
    auto dc = ctx.from_host(coef, {use_df64 ? 6 : 3}, DType::F32);
    auto dout = ctx.alloc({n * w}, DType::F32);
    df64_stencil3(df64_lib(), disp, *dx, *dout, *dc, n, use_df64 != 0);
    disp.wait();
    std::memcpy(out, dout->contents(),
                sizeof(float) * static_cast<size_t>(n * w));
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}
