#pragma once
#include <cstdint>

namespace metalsci {
// Synchronous host interface. n=4 Gaussian, n=3 exponential. See C header
// for shapes (peaks=true selects Lorentzian/2D Gaussian) and per-row status.
// Invalid dimensions throw invalid_argument.
void curve_fit_f32(const float *x, const float *y, const float *initial,
                   float *params, float *rss, int32_t *status,
                   int32_t *iterations, int64_t batch, int64_t samples, int n,
                   int limit, bool peaks = false,
                   const float *weights = nullptr,
                   const float *bounds = nullptr, float *cov = nullptr,
                   bool absolute = false);
void fit_loss_f32(const float *x, const float *y, const float *initial,
                  float *params, float *rss, int32_t *status,
                  int32_t *iterations, int64_t batch, int64_t samples, int n,
                  int limit, bool peaks, const float *weights,
                  const float *bounds, float *cov, bool absolute, int loss,
                  float scale, float *objective);
} // namespace metalsci
