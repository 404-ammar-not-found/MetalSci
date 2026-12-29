#pragma once
#include <cstdint>
#include <functional>

namespace metalsci {
// Null shuffle selects a device-side permutation. Otherwise fill n uint32 rows.
using Shuffle = int (*)(uint32_t *);
void resident_emeans(const float *data, float *centers, uint32_t *labels,
                     uint32_t *revivals, uint32_t n, uint32_t d, uint32_t k,
                     uint32_t batch, uint32_t epochs, double peak,
                     double threshold, uint32_t seed, Shuffle shuffle,
                     bool parallel_shuffle = false);
// Host state is contiguous, row-major float64. Order is supplied by the caller
// so the Python frontend can preserve its exact seeded shuffle and donor draws.
using Assignment =
    std::function<void(const double *, const double *, int64_t, int64_t *)>;
using Revival = std::function<void(double *, double *)>;
void emeans_epoch(const double *data, const int64_t *order, int64_t n,
                  int64_t d, int64_t k, int64_t batch, int64_t epoch,
                  int64_t epochs, double peak, double *centers, double *sums,
                  double *counts, int64_t *labels,
                  const Assignment &assign = {}, const Revival &revive = {});
double emeans_finalize(const double *data, int64_t n, int64_t d, int64_t k,
                       int64_t batch, double scale, double *centers,
                       double *sums, double *counts, int64_t *labels,
                       const Assignment &assign = {});
} // namespace metalsci
