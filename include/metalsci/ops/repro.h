#pragma once
// Bitwise-reproducible reductions on the GPU: sum, dot, gemv, axis-0 sum
// and the df64 residual r = b - A x.
//
// Every result is the CORRECTLY ROUNDED exact value (one RNE rounding of an
// exact integer superaccumulator — see include/metalsci/cpu/repro_cpu.h for the
// format), so the bits are independent of the launch shape, the input order,
// the batch split, and equal to the CPU reference (repro_sum_cpu & co.).
//
// Launch shape is a runtime parameter so tests can vary it:
//   ReproLaunch{groups, tg}: `groups` threadgroups of `tg` threads.
//   groups <= 0 picks a default; tg must be in [1, 1024] (and <= the pipeline's
//   maxTotalThreadsPerThreadgroup). Invalid arguments throw
//   std::invalid_argument; GPU errors throw std::runtime_error; no Metal device
//   throws MetalUnavailable.
//
// Constants (must match kernels/numerics/repro.metal, src/cpu/repro_cpu.cpp and
// python/metalsci/repro_ref.py): 20 limbs x 32 bits, LSB 2^-298, renormalise
// every 2^24 adds per thread.

#include <cstdint>

namespace metalsci {

class KernelLibrary;
class MetalBuffer;

struct ReproLaunch {
  int64_t groups = 0; // <= 0: default
  int64_t tg = 256;
};

void register_repro_kernels(KernelLibrary &lib);

// Process-wide library with the repro kernels registered (lazily created).
KernelLibrary &repro_library();

// ---- resident (MetalBuffer) forms; all block until the result is ready
// --------
float repro_sum_f32(KernelLibrary &lib, MetalBuffer &x, int64_t n,
                    ReproLaunch l = {});
float repro_dot_f32(KernelLibrary &lib, MetalBuffer &x, MetalBuffer &y,
                    int64_t n, ReproLaunch l = {});
// y[M] = A[M,N] @ x[N]  (row-major A), each row a reproducible dot.
void repro_gemv_f32(KernelLibrary &lib, MetalBuffer &A, MetalBuffer &x,
                    MetalBuffer &y, int64_t M, int64_t N, ReproLaunch l = {});
// out[N] = sum over rows of a[M,N]  (the reproducible reduce_sum_axis0).
void reduce_sum_axis0_repro(KernelLibrary &lib, MetalBuffer &a,
                            MetalBuffer &out, int64_t M, int64_t N,
                            ReproLaunch l = {});
// r = b - A x, n x n. A = a_hi (+ a_lo if non-null), x/b df64 as separate hi/lo
// f32 buffers. r holds 2n floats, interleaved (hi, lo) per row.
void repro_residual_df64(KernelLibrary &lib, MetalBuffer &a_hi,
                         MetalBuffer *a_lo, MetalBuffer &x_hi,
                         MetalBuffer &x_lo, MetalBuffer &b_hi,
                         MetalBuffer &b_lo, MetalBuffer &r, int64_t n,
                         ReproLaunch l = {});

// ---- host-pointer conveniences (copy in, run, copy out)
// -------------------------
float repro_sum(const float *x, int64_t n, ReproLaunch l = {});
float repro_dot(const float *x, const float *y, int64_t n, ReproLaunch l = {});
void repro_gemv(const float *A, const float *x, float *y, int64_t M, int64_t N,
                ReproLaunch l = {});
void repro_sum_axis0(const float *a, float *out, int64_t M, int64_t N,
                     ReproLaunch l = {});

// Reproducible residual: out[i] = (b - A x)[i] for square n, computed with A, x
// and b split to df64 (hi = f32(v), lo = f32(v - hi)), every product exact, one
// df64 rounding per row; out[i] = double(hi) + double(lo). Bitwise invariant to
// (groups, tg) and to column permutation. groups <= 0 / tg <= 0 pick defaults.
// Throws std::invalid_argument if a finite input does not fit f32's exponent
// range (scale by a power of two first). NaN/Inf inputs propagate to NaN/Inf
// rows.
void repro_residual(const double *A, const double *x, const double *b,
                    double *out, int n, int groups, int tg);

// TEST-ONLY: repro_sum with kernels/numerics/repro.metal compiled under FAST
// math, to show the integer design does not depend on safe math.
float repro_sum_fastmath_for_test(const float *x, int64_t n,
                                  ReproLaunch l = {});

} // namespace metalsci
