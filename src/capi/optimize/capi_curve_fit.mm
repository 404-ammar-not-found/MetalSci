#include "../../ops/optimize/fit_workspace.h"
#include "../last_error.h"
#include "kernels_curve_fit.h"
#include "metalsci/capi/metal_capi_curve_fit.h"
#include "metalsci/ops/curve_fit.h"
#include <stdexcept>

const char *metal_curve_fit_source() {
  metalsci::capi::clear_last_error();
  return metalsci::kernels::curve_fit_msl;
}

// Private benchmark/test counters, cumulative for this dylib.
extern "C" int metal_fit_pool_stats(uint64_t out[4]) {
  metalsci::capi::clear_last_error();
  if (!out)
    return 2;
  try {
    const auto s = metalsci::detail::fit_pool().stats();
    out[0] = s.allocations;
    out[1] = s.hits;
    out[2] = s.entries;
    out[3] = s.bytes;
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

static int fit(bool peaks, const float *x, const float *y, const float *initial,
               float *params, float *rss, int32_t *status, int32_t *iterations,
               int64_t batch, int64_t samples, int n, int limit,
               const float *weights = nullptr, const float *bounds = nullptr,
               float *cov = nullptr, bool absolute = false, int loss = 0,
               float scale = 1, float *objective = nullptr) {
  @autoreleasepool {
    try {
      metalsci::fit_loss_f32(x, y, initial, params, rss, status, iterations,
                             batch, samples, n, limit, peaks, weights, bounds,
                             cov, absolute, loss, scale, objective);
      return 0;
    } catch (const std::invalid_argument &e) {
      return metalsci::capi::fail(2, e.what());
    } catch (const std::exception &e) {
      return metalsci::capi::fail(1, e.what());
    } catch (...) {
      return metalsci::capi::fail(1, "unknown error");
    }
  }
}

int metal_fit_loss_f32(const float *x, const float *y, const float *initial,
                       float *params, float *rss, int32_t *status,
                       int32_t *iterations, int64_t batch, int64_t samples,
                       int n, int limit, int lorentz, const float *weights,
                       const float *bounds, float *cov, int absolute, int loss,
                       float scale, float *objective) {
  metalsci::capi::clear_last_error();
  if (!bounds || !objective || (lorentz && n != 4))
    return metalsci::capi::fail(2, "invalid arguments");
  return fit(lorentz, x, y, initial, params, rss, status, iterations, batch,
             samples, n, limit, weights, bounds, cov, absolute, loss, scale,
             objective);
}

int metal_fit_options_f32(const float *x, const float *y, const float *initial,
                          float *params, float *rss, int32_t *status,
                          int32_t *iterations, int64_t batch, int64_t samples,
                          int n, int limit, int lorentz, const float *weights,
                          const float *bounds, float *cov, int absolute) {
  metalsci::capi::clear_last_error();
  if (!bounds || (lorentz && n != 4))
    return metalsci::capi::fail(2, "invalid arguments");
  return fit(lorentz, x, y, initial, params, rss, status, iterations, batch,
             samples, n, limit, weights, bounds, cov, absolute);
}

int metal_curve_fit_f32(const float *x, const float *y, const float *initial,
                        float *params, float *rss, int32_t *status,
                        int32_t *iterations, int64_t batch, int64_t samples,
                        int n, int limit) {
  metalsci::capi::clear_last_error();
  return fit(false, x, y, initial, params, rss, status, iterations, batch,
             samples, n, limit);
}

int metal_fit_peaks_f32(const float *x, const float *y, const float *initial,
                        float *params, float *rss, int32_t *status,
                        int32_t *iterations, int64_t batch, int64_t samples,
                        int n, int limit) {
  metalsci::capi::clear_last_error();
  return fit(true, x, y, initial, params, rss, status, iterations, batch,
             samples, n, limit);
}
