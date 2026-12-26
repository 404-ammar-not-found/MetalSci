#pragma once
#include <cstdint>
namespace metalsci {
int fit_cpu(const float* x, const float* y, const float* init, float* params,
                            float* rss, int32_t* status, int32_t* iterations, int64_t batch,
                            int64_t samples, int n, int limit);
int fit_cpu(const double* x, const double* y, const double* init, double* params,
                            double* rss, int32_t* status, int32_t* iterations, int64_t batch,
                            int64_t samples, int n, int limit);
}  // namespace metalsci
