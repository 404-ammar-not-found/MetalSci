#include "metalsci/capi/metal_capi_curve_fit.h"
#include "metalsci/ops/curve_fit.h"
#include "kernels_curve_fit.h"
#include <cstdio>
#include <stdexcept>

const char* metal_curve_fit_source() { return metalsci::kernels::curve_fit_msl; }

static int fit(bool peaks, const float* x, const float* y, const float* initial,
                        float* params, float* rss, int32_t* status, int32_t* iterations,
                        int64_t batch, int64_t samples, int n, int limit) {
  @autoreleasepool {
    try {
      metalsci::curve_fit_f32(x, y, initial, params, rss, status, iterations,
                              batch, samples, n, limit, peaks);
      return 0;
    } catch (const std::invalid_argument&) {
      return 2;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "curve_fit: %s\n", e.what());
      return 1;
    } catch (...) { return 1; }
  }
}

int metal_curve_fit_f32(const float* x, const float* y, const float* initial,
                        float* params, float* rss, int32_t* status, int32_t* iterations,
                        int64_t batch, int64_t samples, int n, int limit) {
  return fit(false, x, y, initial, params, rss, status, iterations, batch, samples, n, limit);
}

int metal_fit_peaks_f32(const float* x, const float* y, const float* initial,
                        float* params, float* rss, int32_t* status, int32_t* iterations,
                        int64_t batch, int64_t samples, int n, int limit) {
  return fit(true, x, y, initial, params, rss, status, iterations, batch, samples, n, limit);
}
