// C ABI for Track R (include/jaxmetal/capi/metal_capi_repro.h).
#include "jaxmetal/capi/metal_capi_repro.h"

#include "jaxmetal/cpu/repro_cpu.h"
#include "jaxmetal/metal/metal_buffer.h"
#include "jaxmetal/metal/metal_context.h"
#include "jaxmetal/ops/repro.h"

#include <memory>
#include <stdexcept>

using namespace jaxmetal;

namespace {

// Same handle type as metal_capi.mm's resident buffers.
using BufferHandle = std::shared_ptr<MetalBuffer>;

ReproLaunch launch(int groups, int tg) {
  ReproLaunch l;
  l.groups = groups > 0 ? groups : 0;
  l.tg = tg > 0 ? tg : 256;
  return l;
}

template <class F>
int guarded(F&& f) {
  try {
    f();
    return 0;
  } catch (const MetalUnavailable&) {
    return 3;
  } catch (const std::invalid_argument&) {
    return 2;
  } catch (...) {
    return 1;
  }
}

}  // namespace

extern "C" {

int metal_repro_sum_f32(const float* x, int64_t n, int groups, int tg, float* out) {
  if (!out || (n > 0 && !x)) return 2;
  return guarded([&] { *out = repro_sum(x, n, launch(groups, tg)); });
}

int metal_repro_dot_f32(const float* x, const float* y, int64_t n, int groups, int tg,
                        float* out) {
  if (!out || (n > 0 && (!x || !y))) return 2;
  return guarded([&] { *out = repro_dot(x, y, n, launch(groups, tg)); });
}

int metal_repro_gemv_f32(const float* A, const float* x, float* y, int64_t M, int64_t N,
                         int groups, int tg) {
  return guarded([&] { repro_gemv(A, x, y, M, N, launch(groups, tg)); });
}

int metal_repro_sum_axis0_f32(const float* a, float* out, int64_t M, int64_t N, int groups,
                              int tg) {
  return guarded([&] { repro_sum_axis0(a, out, M, N, launch(groups, tg)); });
}

int metal_repro_residual_f64(const double* A, const double* x, const double* b, double* out,
                             int64_t n, int groups, int tg) {
  if (n < 0 || n > 0x7fffffff) return 2;
  return guarded([&] { repro_residual(A, x, b, out, static_cast<int>(n), groups, tg); });
}

int metal_repro_sum_resident(void* x, int64_t n, int groups, int tg, float* out) {
  if (!x || !out) return 2;
  return guarded([&] {
    auto& b = *static_cast<BufferHandle*>(x);
    *out = repro_sum_f32(repro_library(), *b, n, launch(groups, tg));
  });
}

int metal_repro_dot_resident(void* x, void* y, int64_t n, int groups, int tg, float* out) {
  if (!x || !y || !out) return 2;
  return guarded([&] {
    auto& bx = *static_cast<BufferHandle*>(x);
    auto& by = *static_cast<BufferHandle*>(y);
    *out = repro_dot_f32(repro_library(), *bx, *by, n, launch(groups, tg));
  });
}

int metal_repro_sum_cpu_f32(const float* x, int64_t n, float* out) {
  if (!out || n < 0 || (n > 0 && !x)) return 2;
  return guarded([&] { *out = repro_sum_cpu(x, n); });
}

int metal_repro_dot_cpu_f32(const float* x, const float* y, int64_t n, float* out) {
  if (!out || n < 0 || (n > 0 && (!x || !y))) return 2;
  return guarded([&] { *out = repro_dot_cpu(x, y, n); });
}

int metal_repro_gemv_cpu_f32(const float* A, const float* x, float* y, int64_t M, int64_t N) {
  if (M < 0 || N < 0 || (M > 0 && (!A || !x || !y))) return 2;
  return guarded([&] { repro_gemv_cpu(A, x, y, M, N); });
}

int metal_repro_residual_cpu_f64(const double* A, const double* x, const double* b,
                                 double* out, int64_t n) {
  if (n < 0 || (n > 0 && (!A || !x || !b || !out))) return 2;
  return guarded([&] { repro_residual_cpu_f64(A, x, b, out, n); });
}

}  // extern "C"
