#include "../last_error.h"
#include "metalsci/capi/metal_capi_curve_fit.h"
#include "metalsci/cpu/fit_cpu.h"

// The native fitter catches exceptions and returns the established status
// codes.
int metal_cpu_curve_fit_f32(const float *x, const float *y, const float *init,
                            float *params, float *rss, int32_t *status,
                            int32_t *iterations, int64_t batch, int64_t samples,
                            int n, int limit) {
  metalsci::capi::clear_last_error();
  return metalsci::fit_cpu(x, y, init, params, rss, status, iterations, batch,
                           samples, n, limit);
}
int metal_cpu_curve_fit_f64(const double *x, const double *y,
                            const double *init, double *params, double *rss,
                            int32_t *status, int32_t *iterations, int64_t batch,
                            int64_t samples, int n, int limit) {
  metalsci::capi::clear_last_error();
  return metalsci::fit_cpu(x, y, init, params, rss, status, iterations, batch,
                           samples, n, limit);
}
