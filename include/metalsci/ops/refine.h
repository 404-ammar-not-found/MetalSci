#pragma once
// Track S: mixed-precision iterative refinement for dense SPD systems.
//   S1 trsv_solve_f32     correction solve on the Cholesky factor (Accelerate, no copy)
//   S2 refine_residual    df64 residual on the GPU
//   S3 refine_solve_spd   the driver (f32 GPU Cholesky + df64 residual + f32 correction)
//   R7 integration        RefineOptions::reproducible switches the residual to the
//                         bitwise launch-invariant repro_residual_df64 (ops/repro.h)
// See docs/features/linalg/REFINED_SOLVE.md.
#include <cstdint>

namespace metalsci {

class MetalContext;
class KernelLibrary;
class Dispatcher;
class MetalBuffer;

// Compile + register the refinement kernels into `lib`. Call once. Compiles
// kernels/numerics/df64.metal and kernels/linalg/refine.metal as ONE module so the residual reuses
// df64.metal's error-free transforms rather than a silent copy of them. Also
// registers the Cholesky kernels (the driver needs both in one library).
void register_refine_kernels(KernelLibrary& lib);

// ---- S1: correction solve -----------------------------------------------------

// Solve (L Lᵀ) x = r in place, f32, where L is the [n,n] row-major lower-triangular
// Cholesky factor left by cholesky_f32 (upper triangle ignored). Two Accelerate
// cblas_strsv calls run directly on L.contents() and x.contents() -- unified
// memory, no copy, no command buffer. The CPU is used on purpose: a GPU TRSV at order
// N is serial in N and measured ~1000x slower (docs/features/linalg/GPU_CHOLESKY.md).
// The caller must have waited for any GPU work that writes L or x.
void trsv_solve_f32(MetalBuffer& L, MetalBuffer& x, int64_t n);

// Test hook for RefineTrsvNoCopy: the matrix and vector pointers most recently handed
// to cblas_strsv by trsv_solve_f32 (this thread).
void trsv_last_blas_ptrs(const void** L, const void** x);

// ---- S2: df64 residual -----------------------------------------------------------

// r = b - (A_hi + A_lo) x, on the GPU, one threadgroup per row.
//   A_hi, A_lo  [n,n] f32 (n*n floats each): the two limbs of A
//   x, b, r     n df64 values = 2n floats, interleaved (hi, lo)
// use_df64=false runs the plain-f32 kernel (A_hi, x.hi, b.hi only; r.lo = 0), kept
// only as the accuracy baseline. Does not wait; the caller synchronises.
void refine_residual(KernelLibrary& lib, Dispatcher& disp, MetalBuffer& A_hi,
                     MetalBuffer& A_lo, MetalBuffer& x, MetalBuffer& b,
                     MetalBuffer& r, int64_t n, bool use_df64 = true);

// ---- S3: refinement driver ---------------------------------------------------------

// Process-wide library with the refine + Cholesky kernels registered (lazily created).
KernelLibrary& refine_library();

// Normwise backward-error threshold for `converged` (2^-44 ~= 5.7e-14 < 1e-13). The
// floor set by df64's ~48-bit representation of A and x is ~2^-48 per term.
constexpr double kRefineBwdTol = 0x1p-44;
// Stop when a correction is below this fraction of ‖x‖∞ (df64 unit roundoff).
constexpr double kRefineStepTol = 0x1p-48;
// A step that does not shrink the previous one by at least this factor ends the
// iteration (stagnation or divergence); it is NOT applied.
constexpr double kRefineRatio = 0.5;
// `converged` additionally needs the last applied step to be <= this times ‖x‖∞.
constexpr double kRefineSettledTol = 0x1p-20;
constexpr int kRefineMaxIterLimit = 1000;
constexpr int64_t kRefineMaxN = 46340;   // n*n fits int32 (cblas lda, kernel indexing)

struct RefineOptions {
  int max_iter = 10;          // 0: plain f32 factor-and-solve, no refinement
  bool reproducible = false;  // residual via repro_residual_df64 (R7)
  int groups = 0;             // repro residual launch; <= 0 default. Ignored otherwise.
  int tg = 0;                 // repro residual launch; <= 0 -> 256. Ignored otherwise.
};

enum class RefineStop : int {
  kNone = 0,        // not started (invalid input / Cholesky failure)
  kPlainF32 = 1,    // max_iter == 0
  kSmallStep = 2,   // ‖d‖∞ <= kRefineStepTol ‖x‖∞
  kStagnated = 3,   // ‖d_k‖∞ > kRefineRatio ‖d_{k-1}‖∞ (also catches divergence)
  kMaxIter = 4,
  kNonFinite = 5,   // residual, correction or iterate overflowed / went NaN
};

struct RefineInfo {
  int iters = 0;              // corrections applied after the initial f32 solve
  bool converged = false;
  double bwd_err = 0.0;       // ‖b-Ax‖∞ / (‖A‖∞‖x‖∞ + ‖b‖∞), host, on the f64 inputs
  double factor_ms = 0.0;     // wall time of cholesky_f32 (one command buffer + wait)
  int chol_info = 0;          // LAPACK-style info from cholesky_f32
  RefineStop stop = RefineStop::kNone;
};

// Solve A x = b, A [n,n] row-major symmetric positive definite, f64 on the host.
//
// A_hi = f32(A), A_lo = f32(A - A_hi) stay resident on the GPU for the whole solve.
// cholesky_f32 factors A_hi's LOWER triangle once; every residual b - (A_hi+A_lo) x
// uses the FULL matrix, so the result is for A as given (a factor of a slightly
// asymmetric A only slows convergence). Each correction solves L Lᵀ d = r in f32
// with r scaled by an exact power of two, so tiny residuals do not underflow.
// The iterate is kept in f64 on the host and split to df64 for the GPU.
//
// x receives the iterate with the smallest measured residual. info->converged is
// true only if the iteration contracted, settled (last applied step <=
// kRefineSettledTol ‖x‖∞), stopped without NaN/Inf, AND an independent host
// recomputation of the backward error on the f64 inputs is <= kRefineBwdTol.
// max_iter == 0 returns the plain f32 solve with converged = false.
//
// Inputs must be finite and pre-scaled into f32's exponent range.
// Returns 0 (including non-convergence; see info), or 4 if the f32 Cholesky failed
// (info->chol_info > 0, x filled with NaN, no iterations). Throws
// std::invalid_argument for bad arguments, MetalUnavailable without a GPU,
// std::runtime_error on GPU failure.
int refine_solve_spd(const double* A, const double* b, double* x, int64_t n,
                     RefineInfo* info, const RefineOptions& opt = RefineOptions());

}  // namespace metalsci
