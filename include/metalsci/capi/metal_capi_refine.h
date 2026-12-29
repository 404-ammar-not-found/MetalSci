#pragma once
// C ABI for mixed-precision iterative refinement. Built into
// libmetalsci.dylib. See metalsci::refine_solve_spd
// (include/metalsci/ops/refine.h).
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Solve A x = b for symmetric positive definite A ([n,n] row-major f64), b [n]
// f64. f32 Cholesky on the GPU, df64 residual on the GPU, f32 correction
// solves.
//
//   max_iter      0: plain f32 factor-and-solve (converged = 0); 1..1000
//   refinements reproducible  nonzero: bitwise launch-invariant residual;
//   groups/tg set its
//                 launch (<= 0 picks defaults; tg <= 1024). Ignored when zero.
//   iters, converged, bwd_err, factor_ms   outputs; each may be NULL.
//     bwd_err = ||b - A x||inf / (||A||inf ||x||inf + ||b||inf), recomputed on
//     the host from the f64 inputs. converged = 1 only if the iteration
//     contracted and settled AND bwd_err <= 2^-44.
//
// Host inputs must be finite and pre-scaled into f32's exponent range.
// Returns 0 success (including non-convergence: check *converged), 2 invalid
// argument, 3 no Metal GPU, 4 Cholesky failed (not SPD in f32; x = NaN),
// 1 internal/GPU error. On any nonzero return, converged = 0 and, if x is
// non-NULL and n is valid, x is filled with NaN.
int metal_refine_solve_spd(const double *A, const double *b, double *x,
                           int64_t n, int max_iter, int reproducible,
                           int groups, int tg, int *iters, int *converged,
                           double *bwd_err, double *factor_ms);

#ifdef __cplusplus
}
#endif
