// CPU reference for the exact integer superaccumulator (see repro_cpu.h).
// Compiled with -ffp-contract=off (CMakeLists.txt); it does no FP arithmetic in
// accumulation or rounding anyway — floats are read and written as bits.
#include "metalsci/cpu/repro_cpu.h"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace metalsci {
namespace repro {
namespace {

constexpr uint32_t kFlagAny = 16u; // saw at least one term (for the -0 rule)

inline uint32_t bits_of(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
}
inline float float_of(uint32_t u) {
  float x;
  std::memcpy(&x, &u, 4);
  return x;
}

// a += (neg ? -1 : 1) * m * 2^(p - kBias), m < 2^48, p + 79 < 32*kLimbs.
inline void add_mag(ReproAcc &a, uint32_t p, uint64_t m, bool neg) {
  const uint32_t k = p >> 5, s = p & 31;
  const uint64_t v0 = (m & 0xffffffffull) << s; // < 2^63
  const uint64_t v1 = (m >> 32) << s;           // < 2^47
  const int64_t t0 = static_cast<int64_t>(v0 & 0xffffffffull);
  const int64_t t1 =
      static_cast<int64_t>(v0 >> 32) + static_cast<int64_t>(v1 & 0xffffffffull);
  const int64_t t2 = static_cast<int64_t>(v1 >> 32);
  if (neg) {
    a.limb[k] -= t0;
    a.limb[k + 1] -= t1;
    a.limb[k + 2] -= t2;
  } else {
    a.limb[k] += t0;
    a.limb[k + 1] += t1;
    a.limb[k + 2] += t2;
  }
  if (++a.pending >= kRenormInterval)
    acc_normalize(a);
}

// Round the canonical magnitude (normalised limbs, value >= 0) to unsigned f32
// bits, round-to-nearest-even. Overflow -> 0x7f800000.
uint32_t round_mag(const int64_t *mag) {
  int h = kLimbs - 1;
  while (h >= 0 && mag[h] == 0)
    --h;
  if (h < 0)
    return 0;
  if (static_cast<uint64_t>(mag[h]) >> 32)
    return 0x7f800000u;
  const auto L = [&](int i) -> uint64_t {
    return (i >= 0 && i < kLimbs) ? static_cast<uint64_t>(mag[i]) : 0;
  };
  const int msb = 32 * h + 31 - __builtin_clz(static_cast<uint32_t>(mag[h]));
  if (msb - kBias > 127)
    return 0x7f800000u;
  int lsb = msb - 23;
  if (lsb < 149)
    lsb = 149; // f32 quantum floor: 2^-149 == bit 149
  if (msb < lsb - 1)
    return 0; // below half the smallest subnormal: rounds to 0
  const int cnt = msb - lsb + 1; // 0..24
  const int i = lsb >> 5, sh = lsb & 31;
  const uint64_t w = (L(i) | (L(i + 1) << 32)) >> sh;
  uint32_t M = cnt > 0 ? static_cast<uint32_t>(w & ((1ull << cnt) - 1)) : 0;
  const int rpos = lsb - 1;
  const bool rbit = (L(rpos >> 5) >> (rpos & 31)) & 1;
  bool sticky = (L(rpos >> 5) & ((1ull << (rpos & 31)) - 1)) != 0;
  for (int j = 0; j < (rpos >> 5) && !sticky; ++j)
    sticky = mag[j] != 0;
  if (rbit && (sticky || (M & 1)))
    ++M;
  if (M == (1u << 24)) {
    M >>= 1;
    ++lsb;
  }
  if (M >= (1u << 23)) {
    const int E = lsb - kBias + 150;
    if (E >= 255)
      return 0x7f800000u;
    return (static_cast<uint32_t>(E) << 23) | (M & 0x7fffffu);
  }
  return M; // subnormal or zero (lsb == 149)
}

inline bool special_bits(uint32_t f, uint32_t *out) {
  if ((f & kFlagNaN) || ((f & kFlagPosInf) && (f & kFlagNegInf))) {
    *out = 0x7fc00000u;
    return true;
  }
  if (f & kFlagPosInf) {
    *out = 0x7f800000u;
    return true;
  }
  if (f & kFlagNegInf) {
    *out = 0xff800000u;
    return true;
  }
  return false;
}

// Round the accumulator to f32 bits (one rounding of the exact value).
uint32_t round_acc(const ReproAcc &in) {
  uint32_t sp;
  if (special_bits(in.flags, &sp))
    return sp;
  ReproAcc a = in;
  acc_normalize(a);
  const bool neg = a.limb[kLimbs - 1] < 0;
  if (neg) {
    for (int k = 0; k < kLimbs; ++k)
      a.limb[k] = -a.limb[k];
    acc_normalize(a);
  }
  bool zero = true;
  for (int k = 0; k < kLimbs; ++k)
    zero = zero && a.limb[k] == 0;
  if (zero) {
    const bool all_negzero =
        (in.flags & kFlagAny) && !(in.flags & kFlagNotNegZero);
    return all_negzero ? 0x80000000u : 0u;
  }
  return round_mag(a.limb) | (neg ? 0x80000000u : 0u);
}

// For x = +/- m 2^e (e >= -149), the bit index is e + kBias.
inline uint32_t exp_index(uint32_t E) { return (E ? E : 1u) + 148u; } // e+298

} // namespace

void acc_init(ReproAcc &a) {
  for (int k = 0; k < kLimbs; ++k)
    a.limb[k] = 0;
  a.flags = 0;
  a.pending = 0;
}

void acc_normalize(ReproAcc &a) {
  for (int k = 0; k < kLimbs - 1; ++k) {
    const int64_t c = a.limb[k] >> 32; // floor division (arithmetic shift)
    a.limb[k] &= 0xffffffffll;
    a.limb[k + 1] += c;
  }
  a.pending = 0;
}

void acc_add(ReproAcc &a, float x) {
  const uint32_t u = bits_of(x);
  const uint32_t E = (u >> 23) & 0xff, f = u & 0x7fffff;
  const bool neg = (u >> 31) != 0;
  a.flags |= kFlagAny;
  if (E == 255) {
    a.flags |= f ? kFlagNaN : (neg ? kFlagNegInf : kFlagPosInf);
    return;
  }
  if (u != 0x80000000u)
    a.flags |= kFlagNotNegZero;
  if (E == 0 && f == 0)
    return;
  const uint64_t m = E ? (f | 0x800000u) : f;
  add_mag(a, exp_index(E), m, neg);
}

void acc_add_product(ReproAcc &a, float x, float y, bool negate) {
  const uint32_t ux = bits_of(x), uy = bits_of(y);
  const uint32_t Ex = (ux >> 23) & 0xff, fx = ux & 0x7fffff;
  const uint32_t Ey = (uy >> 23) & 0xff, fy = uy & 0x7fffff;
  const bool neg = (((ux ^ uy) >> 31) != 0) != negate;
  a.flags |= kFlagAny;
  const bool zx = (Ex == 0 && fx == 0), zy = (Ey == 0 && fy == 0);
  if (Ex == 255 || Ey == 255) {
    if ((Ex == 255 && fx) || (Ey == 255 && fy) || zx || zy)
      a.flags |= kFlagNaN;
    else
      a.flags |= neg ? kFlagNegInf : kFlagPosInf;
    return;
  }
  if (zx || zy) {
    if (!neg)
      a.flags |= kFlagNotNegZero;
    return;
  }
  a.flags |= kFlagNotNegZero;
  const uint64_t mx = Ex ? (fx | 0x800000u) : fx;
  const uint64_t my = Ey ? (fy | 0x800000u) : fy;
  // bit index of the product's LSB: (ex + 298) + (ey + 298) - 298
  add_mag(a, exp_index(Ex) + exp_index(Ey) - kBias, mx * my, neg);
}

void acc_merge(ReproAcc &dst, const ReproAcc &src) {
  ReproAcc s = src;
  acc_normalize(s);
  acc_normalize(dst);
  for (int k = 0; k < kLimbs; ++k)
    dst.limb[k] += s.limb[k];
  dst.flags |= s.flags;
  acc_normalize(dst);
}

float acc_to_f32(const ReproAcc &a) { return float_of(round_acc(a)); }

void acc_to_df64(const ReproAcc &a, float *hi, float *lo) {
  const uint32_t hb = round_acc(a);
  *hi = float_of(hb);
  if (((hb >> 23) & 0xff) == 255) { // NaN / Inf (special or overflow)
    *lo = 0.0f;
    return;
  }
  ReproAcc r = a;
  acc_add(r, float_of(hb ^ 0x80000000u));            // r = exact - hi, exactly
  r.flags = (r.flags & ~kFlagAny) | kFlagNotNegZero; // exact zero -> +0
  *lo = float_of(round_acc(r));
}

bool acc_equal(const ReproAcc &a, const ReproAcc &b) {
  ReproAcc x = a, y = b;
  acc_normalize(x);
  acc_normalize(y);
  if (x.flags != y.flags)
    return false;
  for (int k = 0; k < kLimbs; ++k)
    if (x.limb[k] != y.limb[k])
      return false;
  return true;
}

} // namespace repro

using namespace repro;

float repro_sum_cpu(const float *x, int64_t n) {
  ReproAcc a{};
  acc_init(a);
  for (int64_t i = 0; i < n; ++i)
    acc_add(a, x[i]);
  return acc_to_f32(a);
}

float repro_dot_cpu(const float *x, const float *y, int64_t n) {
  ReproAcc a{};
  acc_init(a);
  for (int64_t i = 0; i < n; ++i)
    acc_add_product(a, x[i], y[i]);
  return acc_to_f32(a);
}

void repro_gemv_cpu(const float *A, const float *x, float *y, int64_t M,
                    int64_t N) {
  for (int64_t r = 0; r < M; ++r)
    y[r] = repro_dot_cpu(A + r * N, x, N);
}

void repro_sum_axis0_cpu(const float *a, float *out, int64_t M, int64_t N) {
  for (int64_t j = 0; j < N; ++j) {
    ReproAcc acc{};
    acc_init(acc);
    for (int64_t i = 0; i < M; ++i)
      acc_add(acc, a[i * N + j]);
    out[j] = acc_to_f32(acc);
  }
}

void repro_residual_cpu(const float *a_hi, const float *a_lo, const float *x_hi,
                        const float *x_lo, const float *b_hi, const float *b_lo,
                        float *r_hi, float *r_lo, int64_t n) {
  for (int64_t r = 0; r < n; ++r) {
    ReproAcc acc{};
    acc_init(acc);
    acc_add(acc, b_hi[r]);
    acc_add(acc, b_lo[r]);
    for (int64_t c = 0; c < n; ++c) {
      const float ah = a_hi[r * n + c];
      acc_add_product(acc, ah, x_hi[c], true);
      acc_add_product(acc, ah, x_lo[c], true);
      if (a_lo) {
        const float al = a_lo[r * n + c];
        acc_add_product(acc, al, x_hi[c], true);
        acc_add_product(acc, al, x_lo[c], true);
      }
    }
    acc_to_df64(acc, &r_hi[r], &r_lo[r]);
  }
}

bool repro_split_df64(double v, float *hi, float *lo) {
  const float h = static_cast<float>(v);
  if (std::isfinite(v) && !std::isfinite(h))
    return false;
  *hi = h;
  *lo =
      std::isfinite(h) ? static_cast<float>(v - static_cast<double>(h)) : 0.0f;
  return true;
}

void repro_residual_cpu_f64(const double *A, const double *x, const double *b,
                            double *out, int64_t n) {
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  std::vector<float> ah(nn), al(nn), xh(n), xl(n), bh(n), bl(n), rh(n), rl(n);
  for (size_t i = 0; i < nn; ++i)
    if (!repro_split_df64(A[i], &ah[i], &al[i]))
      throw std::invalid_argument(
          "repro_residual: A outside f32 exponent range");
  for (int64_t i = 0; i < n; ++i)
    if (!repro_split_df64(x[i], &xh[i], &xl[i]) ||
        !repro_split_df64(b[i], &bh[i], &bl[i]))
      throw std::invalid_argument(
          "repro_residual: x or b outside f32 exponent range");
  repro_residual_cpu(ah.data(), al.data(), xh.data(), xl.data(), bh.data(),
                     bl.data(), rh.data(), rl.data(), n);
  for (int64_t i = 0; i < n; ++i)
    out[i] = static_cast<double>(rh[i]) + static_cast<double>(rl[i]);
}

} // namespace metalsci
