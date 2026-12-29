// C ABI for reproducible reductions (include/metalsci/capi/metal_capi_repro.h).
#include "../last_error.h"
#include "metalsci/capi/metal_capi_repro.h"

#include "../buffer_handle.h"
#include "metalsci/cpu/repro_cpu.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/repro.h"

#include <stdexcept>

using namespace metalsci;

namespace {

ReproLaunch launch(int groups, int tg) {
  ReproLaunch l;
  l.groups = groups > 0 ? groups : 0;
  l.tg = tg > 0 ? tg : 256;
  return l;
}

template <class F> int guarded(F &&f) {
  try {
    f();
    return 0;
  } catch (const MetalUnavailable &e) {
    return metalsci::capi::fail(3, e.what());
  } catch (const std::invalid_argument &e) {
    return metalsci::capi::fail(2, e.what());
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

} // namespace

extern "C" {

int metal_repro_sum_f32(const float *x, int64_t n, int groups, int tg,
                        float *out) {
  metalsci::capi::clear_last_error();
  if (!out || (n > 0 && !x))
    return 2;
  return guarded([&] { *out = repro_sum(x, n, launch(groups, tg)); });
}

int metal_repro_dot_f32(const float *x, const float *y, int64_t n, int groups,
                        int tg, float *out) {
  metalsci::capi::clear_last_error();
  if (!out || (n > 0 && (!x || !y)))
    return 2;
  return guarded([&] { *out = repro_dot(x, y, n, launch(groups, tg)); });
}

int metal_repro_gemv_f32(const float *A, const float *x, float *y, int64_t M,
                         int64_t N, int groups, int tg) {
  metalsci::capi::clear_last_error();
  return guarded([&] { repro_gemv(A, x, y, M, N, launch(groups, tg)); });
}

int metal_repro_sum_axis0_f32(const float *a, float *out, int64_t M, int64_t N,
                              int groups, int tg) {
  metalsci::capi::clear_last_error();
  return guarded([&] { repro_sum_axis0(a, out, M, N, launch(groups, tg)); });
}

int metal_repro_residual_f64(const double *A, const double *x, const double *b,
                             double *out, int64_t n, int groups, int tg) {
  metalsci::capi::clear_last_error();
  if (n < 0 || n > 0x7fffffff)
    return 2;
  return guarded(
      [&] { repro_residual(A, x, b, out, static_cast<int>(n), groups, tg); });
}

int metal_repro_sum_resident(void *x, int64_t n, int groups, int tg,
                             float *out) {
  metalsci::capi::clear_last_error();
  if (!x || !out)
    return 2;
  return guarded([&] {
    auto &b = *static_cast<BufferHandle *>(x);
    *out = repro_sum_f32(repro_library(), *b, n, launch(groups, tg));
  });
}

int metal_repro_dot_resident(void *x, void *y, int64_t n, int groups, int tg,
                             float *out) {
  metalsci::capi::clear_last_error();
  if (!x || !y || !out)
    return 2;
  return guarded([&] {
    auto &bx = *static_cast<BufferHandle *>(x);
    auto &by = *static_cast<BufferHandle *>(y);
    *out = repro_dot_f32(repro_library(), *bx, *by, n, launch(groups, tg));
  });
}

int metal_repro_sum_cpu_f32(const float *x, int64_t n, float *out) {
  metalsci::capi::clear_last_error();
  if (!out || n < 0 || n > UINT32_MAX || (n > 0 && !x))
    return 2;
  return guarded([&] { *out = repro_sum_cpu(x, n); });
}

int metal_repro_dot_cpu_f32(const float *x, const float *y, int64_t n,
                            float *out) {
  metalsci::capi::clear_last_error();
  if (!out || n < 0 || n > UINT32_MAX || (n > 0 && (!x || !y)))
    return 2;
  return guarded([&] { *out = repro_dot_cpu(x, y, n); });
}

int metal_repro_gemv_cpu_f32(const float *A, const float *x, float *y,
                             int64_t M, int64_t N) {
  metalsci::capi::clear_last_error();
  if (M < 0 || N < 0 || M > UINT32_MAX || N > UINT32_MAX ||
      (M > 0 && (N > UINT32_MAX / M || !A || !x || !y)))
    return 2;
  return guarded([&] { repro_gemv_cpu(A, x, y, M, N); });
}

int metal_repro_residual_cpu_f64(const double *A, const double *x,
                                 const double *b, double *out, int64_t n) {
  metalsci::capi::clear_last_error();
  if (n < 0 || n > 65535 || (n > 0 && (!A || !x || !b || !out)))
    return 2;
  return guarded([&] { repro_residual_cpu_f64(A, x, b, out, n); });
}

} // extern "C"
