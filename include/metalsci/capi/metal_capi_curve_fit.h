#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
// Row-major y[batch,samples], initial/params[batch,n], diagnostics[batch].
// n=4 Gaussian, n=3 exponential. Return 0 on dispatch success; inspect status
// per row: 0 converged, 1 limit, 2 invalid, 3 rank deficient, 4 stalled.
int metal_curve_fit_f32(const float *x, const float *y, const float *initial,
                        float *params, float *rss, int32_t *status,
                        int32_t *iterations, int64_t batch, int64_t samples,
                        int n, int limit);
// Native CPU, same two models, layout and per-row status as
// metal_curve_fit_f32.
int metal_cpu_curve_fit_f32(const float *x, const float *y,
                            const float *initial, float *params, float *rss,
                            int32_t *status, int32_t *iterations, int64_t batch,
                            int64_t samples, int n, int limit);
int metal_cpu_curve_fit_f64(const double *x, const double *y,
                            const double *initial, double *params, double *rss,
                            int32_t *status, int32_t *iterations, int64_t batch,
                            int64_t samples, int n, int limit);
// Same layout for Lorentzian (n=4), Gaussian images (n=6, x[2,samples]).
int metal_fit_peaks_f32(const float *x, const float *y, const float *initial,
                        float *params, float *rss, int32_t *status,
                        int32_t *iterations, int64_t batch, int64_t samples,
                        int n, int limit);
// n=3 decay, 4 Gaussian (lorentz=1 selects Lorentzian), 5 Voigt, 6 image.
// bounds[2,n] required. Optional weights[batch,samples], cov[batch,n,n].
int metal_fit_options_f32(const float *x, const float *y, const float *initial,
                          float *params, float *rss, int32_t *status,
                          int32_t *iterations, int64_t batch, int64_t samples,
                          int n, int limit, int lorentz, const float *weights,
                          const float *bounds, float *cov, int absolute);
// As above, loss=0 linear, 1 Huber, 2 soft_l1. objective[batch] is
// twice SciPy cost; rss is always unweighted. Robust covariance unsupported.
int metal_fit_loss_f32(const float *x, const float *y, const float *initial,
                       float *params, float *rss, int32_t *status,
                       int32_t *iterations, int64_t batch, int64_t samples,
                       int n, int limit, int lorentz, const float *weights,
                       const float *bounds, float *cov, int absolute, int loss,
                       float scale, float *objective);
// Borrowed process-lifetime MSL for the optional MLX adapter.
const char *metal_curve_fit_source(void);
#ifdef __cplusplus
}
#endif
