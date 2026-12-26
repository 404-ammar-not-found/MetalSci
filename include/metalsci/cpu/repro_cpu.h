#pragma once
// Bitwise-reproducible f32 reductions — CPU reference (Track R1).
//
// ALGORITHM: an EXACT INTEGER SUPERACCUMULATOR, not ReproBLAS binning.
//
// Every finite f32 is +/- m * 2^e with m < 2^24 and e >= -149, and every product
// of two finite f32s is +/- m * 2^e with m < 2^48 and e >= -298. So every term we
// ever add is an integer multiple of 2^-298 (kBias). The accumulator holds that
// integer exactly, in kLimbs signed 64-bit limbs of radix 2^32:
//
//      value = sum_k limb[k] * 2^(32k) * 2^-298
//
// Integer addition is associative and commutative, so the accumulated integer
// is identical for ANY order, permutation, thread count or split; the final value
// is then rounded ONCE, round-to-nearest-even, to f32 (or to df64 = hi + lo).
// Result: the correctly rounded exact sum (0 ulp, not just <= 2 ulp), and the bits
// are a pure function of the input multiset. The GPU kernels (kernels/numerics/repro.metal)
// implement the same integer algorithm; no floating-point arithmetic takes part
// in accumulation or rounding, so FMA contraction and fast math cannot change the
// result (the inputs are reinterpreted as uint32 bits).
//
// Why not ReproBLAS's K=3 binned summation (the plan's suggestion)? Its error bound
// is relative to max|x| (~n * 2^-(W(K-1)) * max|x|), not to the sum: on cancelling
// data (sum << max|x|) it cannot meet "<= 2 ulp of the exact sum". See
// docs/features/numerics/REPRODUCIBLE_REDUCTIONS.md, "Refuted".
//
// CONSTANTS (must match kernels/numerics/repro.metal and python/metalsci/repro_ref.py):
//   kLimbs = 20  -> 640 bits. Products occupy bits [0, 554] (2^-298 .. 2^256);
//                   the remaining ~85 bits are carry headroom (n < 2^80).
//   kBias  = 298 -> LSB weight 2^-298 (smallest f32 subnormal squared).
//   Lazy carries: each add puts < 2^33 into a limb, so a limb overflows int64
//   only after 2^30 adds; accumulators renormalise every kRenormInterval = 2^24
//   adds (the "renormalisation interval"), far inside that.
//
// SPECIAL VALUES (IEEE-consistent):
//   any NaN -> NaN; +Inf and -Inf -> NaN; otherwise an Inf wins (sum).
//   Products: NaN*x -> NaN; Inf*0 -> NaN; Inf*finite -> signed Inf.
//   Finite inputs are summed EXACTLY, including subnormals (never flushed).
//   A finite exact result that rounds past FLT_MAX gives +/-Inf, deterministically
//   (no intermediate overflow: e.g. dot([1e30,1e30],[1e30,-1e30]) == 0 exactly).
//   Exact zero -> +0, except -0 when every term is -0 (as IEEE addition gives).

#include <cstdint>

namespace metalsci {
namespace repro {

constexpr int kLimbs = 20;
constexpr int kBias = 298;
constexpr uint32_t kRenormInterval = 1u << 24;

// flags (OR-merged, so also order-independent)
constexpr uint32_t kFlagNaN = 1u;
constexpr uint32_t kFlagPosInf = 2u;
constexpr uint32_t kFlagNegInf = 4u;
constexpr uint32_t kFlagNotNegZero = 8u;  // saw a term that is not -0

struct ReproAcc {
  int64_t limb[kLimbs];
  uint32_t flags;
  uint32_t pending;  // adds since the last renormalisation
};

void acc_init(ReproAcc& a);
void acc_add(ReproAcc& a, float x);                   // a += x        (exact)
void acc_add_product(ReproAcc& a, float x, float y,   // a += x*y      (exact)
                     bool negate = false);            //   or a -= x*y
void acc_merge(ReproAcc& dst, const ReproAcc& src);   // dst += src    (exact)
void acc_normalize(ReproAcc& a);                      // canonical limbs
float acc_to_f32(const ReproAcc& a);                  // one RNE rounding
// df64 collapse: hi = RNE(exact), lo = RNE(exact - hi). |exact-(hi+lo)| <=
// 2^-48 |exact| unless lo underflows.
void acc_to_df64(const ReproAcc& a, float* hi, float* lo);
// Canonical, order-independent bit pattern of the accumulated value (for tests):
// true iff the normalised limbs and flags are equal.
bool acc_equal(const ReproAcc& a, const ReproAcc& b);

// Plan-compatible names (the plan called the accumulator "BinnedF32").
using BinnedF32 = ReproAcc;
inline void binned_init(BinnedF32& a) { acc_init(a); }
inline void binned_add(BinnedF32& a, float x) { acc_add(a, x); }
inline void binned_merge(BinnedF32& a, const BinnedF32& b) { acc_merge(a, b); }
inline float binned_to_f32(const BinnedF32& a) { return acc_to_f32(a); }

}  // namespace repro

// Correctly rounded sum / dot of f32 data. Bitwise equal to the GPU versions.
float repro_sum_cpu(const float* x, int64_t n);
float repro_dot_cpu(const float* x, const float* y, int64_t n);
// y[M] = A[M,N] (row-major) @ x[N], each row a repro dot.
void repro_gemv_cpu(const float* A, const float* x, float* y, int64_t M, int64_t N);
// out[N] = column sums of a[M,N].
void repro_sum_axis0_cpu(const float* a, float* out, int64_t M, int64_t N);
// r = b - A x for square n, A = a_hi (+ a_lo if non-null), x, b, r all df64
// (hi/lo float pairs). Exact accumulation, collapsed to df64 per row.
void repro_residual_cpu(const float* a_hi, const float* a_lo,
                        const float* x_hi, const float* x_lo,
                        const float* b_hi, const float* b_lo,
                        float* r_hi, float* r_lo, int64_t n);

// df64 split used by every double-facing residual entry point:
// hi = f32(v), lo = f32(v - hi). Returns false if a finite v overflows f32.
bool repro_split_df64(double v, float* hi, float* lo);
// CPU reference of metalsci::repro_residual (ops/repro.h): same split, same exact
// accumulation, out[i] = double(r_hi) + double(r_lo). Throws std::invalid_argument
// on f32 exponent-range overflow.
void repro_residual_cpu_f64(const double* A, const double* x, const double* b,
                            double* out, int64_t n);

}  // namespace metalsci
