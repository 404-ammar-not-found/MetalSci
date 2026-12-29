#pragma once
// Refined batched tiny solves, entirely on the GPU (one thread per system, n <=
// 8). f32 LU in registers, then iterative refinement with a three-limb
// (~72-bit) residual. See kernels/linalg/refine_batch.metal and
// docs/features/linalg/REFINED_BATCH.md.
#include <cstdint>

namespace metalsci {

class KernelLibrary;
class Dispatcher;
class MetalBuffer;

constexpr int64_t kRefineBatchMaxN = 8;
constexpr int kRefineBatchDefaultIters = 5;
// Number of f32 limbs carried per f64 input/output value.
constexpr int kRefineBatchLimbs = 3;

// Compile + register df64.metal + refine.metal + refine_batch.metal as ONE
// module, so two_sum/two_prod and the four-limb accumulator are reused, not
// copied. Call once.
void register_refine_batch_kernels(KernelLibrary &lib);

// Process-lifetime library with the kernels above registered (thread-safe
// init).
KernelLibrary &refine_batch_library();

// GPU kernel on limb planes. All buffers f32:
//   A      [3][batch][n][n]   limb planes of A, plane 0 = high limb
//   b      [3][batch][n]
//   x      [3][batch][n]      output limbs of the solution
//   pivmin [batch]            min|U_kk|/max|U_kk| of the f32 LU, or exactly 0
//   when the
//                             system is singular or any input/output is
//                             non-finite
//   corr   [batch]            ||d||inf / ||x||inf of the last correction
//   computed (the
//                             rejected one if refinement stagnated); +inf if
//                             iters == 0. Never NaN.
// iters is the maximum number of refinement steps (0 = plain f32 LU solve).
// Throws std::invalid_argument for n outside [2, 8] or undersized buffers.
// Does not wait; the caller synchronises.
void refine_batch_f32_limbs(KernelLibrary &lib, Dispatcher &disp,
                            MetalBuffer &A, MetalBuffer &b, MetalBuffer &x,
                            MetalBuffer &pivmin, MetalBuffer &corr,
                            int64_t batch, int64_t n, int iters);

// Host entry: f64 in, f64 out. Each system is scaled by powers of two (exact)
// so that max|A| and max|b| lie in [0.5, 1), split into `limbs` f32 limbs (3,
// or 2 to measure what the third limb buys; the third plane is then zero),
// solved on the GPU and recombined as x = (x1 + x2) + x3 in double, then
// unscaled.
//   A [batch][n][n], b [batch][n], x [batch][n] (f64); pivmin, corr [batch]
//   (may be null).
// Non-finite inputs give pivmin == 0 for that system only.
void refine_batch_solve_f64(const double *A, const double *b, double *x,
                            float *pivmin, float *corr, int64_t batch,
                            int64_t n, int iters, int limbs);

} // namespace metalsci
