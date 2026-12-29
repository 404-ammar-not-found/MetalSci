#pragma once
// C ABI for refined batched tiny solves (metalsci::refine_batch_solve_f64).
// Built into libmetalsci.dylib; bound from python/metalsci/_refine_batch.py.
//
// Return codes: 0 ok, 1 runtime/GPU error, 2 invalid argument, 3 no Metal
// device.
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// A [batch, n, n], b [batch, n], x [batch, n] row-major f64; 2 <= n <= 8.
// pivmin, corr [batch] f32 outputs, either may be NULL (see refine_batch.h).
// iters: maximum refinement steps (0..64). limbs: 3 (default), or 2 for
// comparison.
int metal_refine_batch_f64(const double *A, const double *b, double *x,
                           float *pivmin, float *corr, int64_t batch, int64_t n,
                           int iters, int limbs);

#ifdef __cplusplus
}
#endif
