#pragma once
// C ABI for the bitwise-reproducible reductions. Built into
// libmetalsci.dylib; bound from python/metalsci/repro.py.
//
// Return codes: 0 ok, 1 runtime/GPU error, 2 invalid argument, 3 no Metal
// device. groups <= 0 picks a default; tg <= 0 picks 256. Every GPU result is
// bitwise equal to the *_cpu function and independent of (groups, tg).
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int metal_repro_sum_f32(const float *x, int64_t n, int groups, int tg,
                        float *out);
int metal_repro_dot_f32(const float *x, const float *y, int64_t n, int groups,
                        int tg, float *out);
int metal_repro_gemv_f32(const float *A, const float *x, float *y, int64_t M,
                         int64_t N, int groups, int tg);
int metal_repro_sum_axis0_f32(const float *a, float *out, int64_t M, int64_t N,
                              int groups, int tg);
// out = b - A x (square n), df64 internally, see metalsci::repro_residual.
int metal_repro_residual_f64(const double *A, const double *x, const double *b,
                             double *out, int64_t n, int groups, int tg);

// Resident forms (metal_buffer_t from metal_capi.h), for benchmarks.
int metal_repro_sum_resident(void *x, int64_t n, int groups, int tg,
                             float *out);
int metal_repro_dot_resident(void *x, void *y, int64_t n, int groups, int tg,
                             float *out);

// CPU references.
int metal_repro_sum_cpu_f32(const float *x, int64_t n, float *out);
int metal_repro_dot_cpu_f32(const float *x, const float *y, int64_t n,
                            float *out);
int metal_repro_gemv_cpu_f32(const float *A, const float *x, float *y,
                             int64_t M, int64_t N);
int metal_repro_residual_cpu_f64(const double *A, const double *x,
                                 const double *b, double *out, int64_t n);

#ifdef __cplusplus
}
#endif
