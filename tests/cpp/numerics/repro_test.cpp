// Bitwise-reproducible reductions (exact integer superaccumulator).
//
//   ReproCpu*      CPU reference (src/cpu/repro_cpu.cpp)
//   ReproGpu*      GPU sum (kernels/numerics/repro.metal) vs the CPU reference
//   ReproDot*      exact dot products
//   ReproGemv*     gemv and the axis-0 reduction
//   ReproResidual* df64 residual r = b - A x
//
// Every "invariant" test has a companion showing the naive method is NOT
// invariant on the same kind of data, so none of them can pass vacuously.

#include "gpu_test_util.h"
#include "test_framework.h"

#include "metalsci/cpu/repro_cpu.h"
#include "metalsci/metal/dtype.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/reduce.h"
#include "metalsci/ops/repro.h"
#include "metalsci/runtime/dispatcher.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace metalsci;
using namespace metalsci::repro;

namespace {

uint32_t bits(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
}
float from_bits(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// Mirrors python/metalsci/oracles.py::adversarial_sum: n/4 pairs (h, -h) with
// |h| log-uniform in [2^20, 2^40), the rest tiny in [2^-20, 1) with 3:1
// positive bias, shuffled. Exact sum = sum of the tiny values; naive f32
// summation loses them.
std::vector<float> adversarial(int64_t n, uint32_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> uh(20, 40), ut(-20, 0), u01(0, 1);
  std::vector<float> x;
  x.reserve(n);
  const int64_t pairs = n / 4;
  for (int64_t i = 0; i < pairs; ++i) {
    float h =
        static_cast<float>(std::exp2(uh(rng)) * (u01(rng) < 0.5 ? -1 : 1));
    x.push_back(h);
    x.push_back(-h);
  }
  while (static_cast<int64_t>(x.size()) < n)
    x.push_back(
        static_cast<float>(std::exp2(ut(rng)) * (u01(rng) < 0.75 ? 1 : -1)));
  std::shuffle(x.begin(), x.end(), rng);
  return x;
}

// Random values with mixed exponents: k * 2^(e) with |k| < 2^24, e in [-30,
// -10].
std::vector<float> randomish(int64_t n, uint32_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<int32_t> k(-(1 << 24) + 1, (1 << 24) - 1);
  std::uniform_int_distribution<int> e(-30, -10);
  std::vector<float> x(n);
  for (auto &v : x)
    v = std::ldexp(static_cast<float>(k(rng)), e(rng));
  return x;
}

std::vector<float> specials(int64_t n, uint32_t seed, int kind) {
  std::vector<float> x = randomish(n, seed);
  std::mt19937_64 rng(seed + 99);
  std::uniform_int_distribution<int64_t> pos(0, n - 1);
  const float inf = std::numeric_limits<float>::infinity();
  switch (kind) {
  case 0:
    x[pos(rng)] = std::numeric_limits<float>::quiet_NaN();
    break;
  case 1:
    x[pos(rng)] = inf;
    break;
  case 2:
    x[pos(rng)] = -inf;
    break;
  case 3:
    if (n >= 2) {
      x[0] = inf;
      x[n - 1] = -inf;
    }
    break;
  case 4:
    for (auto &v : x)
      v = 0.0f;
    break;
  case 5:
    for (auto &v : x)
      v = -0.0f;
    break;
  case 6: // subnormals mixed with small normals
    for (int64_t i = 0; i < n; ++i)
      x[i] =
          from_bits(static_cast<uint32_t>(rng() & 0x80ffffffu)); // E in {0,1}
    break;
  default:
    break;
  }
  return x;
}

// Exact fixed-point value of an f32 at scale 2^kScale (requires exponent >=
// -kScale).
constexpr int kScale = 60;
__int128 fixed_of(float x) {
  if (x == 0)
    return 0;
  int e;
  const float m = std::frexp(x, &e); // x = m 2^e, 0.5 <= |m| < 1
  const auto mi =
      static_cast<int64_t>(std::ldexp(m, 24)); // exact 24-bit integer
  const int sh = e - 24 + kScale;
  if (sh < 0)
    testing::fail("fixed_of: value too small for the test's fixed point");
  return static_cast<__int128>(mi) << sh;
}
__int128 iabs(__int128 v) { return v < 0 ? -v : v; }

// |result - exact| measured in ulps of the result's binade, via exact fixed
// point.
double ulp_err(float res, __int128 exact) {
  const __int128 diff = iabs(fixed_of(res) - exact);
  if (res == 0)
    return diff == 0 ? 0.0 : 1e30;
  const int sh = std::ilogb(res) - 23 + kScale;
  return static_cast<double>(diff) / std::ldexp(1.0, sh);
}

KernelLibrary &rlib() { return repro_library(); }

std::shared_ptr<MetalBuffer> dev(const std::vector<float> &v) {
  if (v.empty())
    return testutil::ctx().alloc({1}, DType::F32);
  return testutil::ctx().from_host(v.data(), {static_cast<int64_t>(v.size())},
                                   DType::F32);
}

float gpu_sum(const std::vector<float> &v, ReproLaunch l = {}) {
  auto b = dev(v);
  return repro_sum_f32(rlib(), *b, static_cast<int64_t>(v.size()), l);
}
float gpu_dot(const std::vector<float> &x, const std::vector<float> &y,
              ReproLaunch l = {}) {
  auto bx = dev(x), by = dev(y);
  return repro_dot_f32(rlib(), *bx, *by, static_cast<int64_t>(x.size()), l);
}

const ReproLaunch kLaunches[] = {{1, 32},   {1, 1024},   {7, 64},
                                 {64, 256}, {1024, 256}, {4096, 128}};

void check_bits_eq(float a, float b, const std::string &what) {
  if (std::isnan(a) && std::isnan(b)) {
    if (bits(a) != bits(b))
      testing::fail(what + ": NaN payload differs");
    return;
  }
  if (bits(a) != bits(b)) {
    char buf[200];
    std::snprintf(buf, sizeof buf, "%s: bits %08x (%.9g) != %08x (%.9g)",
                  what.c_str(), bits(a), a, bits(b), b);
    testing::fail(buf);
  }
}

} // namespace

// ============================== CPU reference
// ======================================

TEST(ReproCpuPermutationInvariant) {
  auto x = adversarial(100000, 1);
  const uint32_t ref = bits(repro_sum_cpu(x.data(), x.size()));
  std::mt19937 rng(2);
  for (int p = 0; p < 50; ++p) {
    std::shuffle(x.begin(), x.end(), rng);
    CHECK(bits(repro_sum_cpu(x.data(), x.size())) == ref);
  }
}

TEST(ReproCpuMergeInvariant) {
  auto x = adversarial(100000, 3);
  const uint32_t ref = bits(repro_sum_cpu(x.data(), x.size()));
  std::mt19937 rng(4);
  for (int trial = 0; trial < 10; ++trial) {
    std::set<int64_t> cuts;
    std::uniform_int_distribution<int64_t> pos(
        1, static_cast<int64_t>(x.size()) - 1);
    while (cuts.size() < 20)
      cuts.insert(pos(rng));
    std::vector<int64_t> b(cuts.begin(), cuts.end());
    b.insert(b.begin(), 0);
    b.push_back(static_cast<int64_t>(x.size()));
    std::vector<ReproAcc> pool;
    for (size_t i = 0; i + 1 < b.size(); ++i) {
      ReproAcc a;
      acc_init(a);
      for (int64_t j = b[i]; j < b[i + 1]; ++j)
        acc_add(a, x[j]);
      pool.push_back(a);
    }
    while (pool.size() > 1) { // random merge tree
      std::uniform_int_distribution<size_t> pick(0, pool.size() - 1);
      size_t i = pick(rng), j = pick(rng);
      if (i == j)
        continue;
      acc_merge(pool[i], pool[j]);
      pool.erase(pool.begin() + j);
    }
    CHECK(bits(acc_to_f32(pool[0])) == ref);
    ReproAcc seq;
    acc_init(seq);
    for (float v : x)
      acc_add(seq, v);
    CHECK(acc_equal(seq, pool[0]));
  }
}

TEST(ReproCpuAccuracy) {
  double worst = 0;
  for (uint32_t seed = 0; seed < 20; ++seed) {
    for (int kind = 0; kind < 2; ++kind) {
      auto x = kind ? adversarial(100000 + seed, seed)
                    : randomish(100000 + seed, seed);
      __int128 exact = 0;
      for (float v : x)
        exact += fixed_of(v);
      const float r = repro_sum_cpu(x.data(), x.size());
      const double e = ulp_err(r, exact);
      worst = std::max(worst, e);
      CHECK(e <= 0.5); // correctly rounded (plan asks <= 2 ulp)
    }
  }
  std::printf("  worst error = %.3f ulp (bound 0.5 = correctly rounded)\n",
              worst);
}

TEST(ReproCpuNaiveIsNotReproducible) {
  auto x = adversarial(100000, 1);
  std::set<uint32_t> seen;
  std::mt19937 rng(2);
  for (int p = 0; p < 50; ++p) {
    std::shuffle(x.begin(), x.end(), rng);
    float s = 0;
    for (float v : x)
      s += v;
    seen.insert(bits(s));
  }
  std::printf("  naive f32 loop: %zu distinct results over 50 permutations\n",
              seen.size());
  CHECK(seen.size() > 1);
}

TEST(ReproCpuSpecials) {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  auto S = [](std::vector<float> v) {
    return repro_sum_cpu(v.data(), v.size());
  };
  CHECK(std::isnan(S({1.0f, nan, 2.0f})));
  CHECK(S({1.0f, inf, 2.0f}) == inf);
  CHECK(S({1.0f, -inf}) == -inf);
  CHECK(std::isnan(S({inf, 1.0f, -inf})));
  CHECK(std::isnan(S({inf, nan})));
  CHECK(bits(S({0.0f, 0.0f, 0.0f})) == 0u);      // all +0 -> +0
  CHECK(bits(S({})) == 0u);                      // empty -> +0
  CHECK(bits(S({-0.0f, -0.0f})) == 0x80000000u); // all -0 -> -0 (IEEE)
  CHECK(bits(S({-0.0f, 0.0f})) == 0u);
  CHECK(bits(S({1.0f, -1.0f})) == 0u); // exact cancellation -> +0
  // Subnormals are summed exactly (never flushed).
  const float tiny = from_bits(1); // 2^-149
  std::vector<float> sub(1000, tiny);
  CHECK(bits(S(sub)) == 1000u); // 1000 * 2^-149 exactly
  CHECK(bits(S({from_bits(0x007fffff), tiny})) ==
        0x00800000u);                              // carries into normal
  CHECK(bits(S({FLT_MIN, -tiny})) == 0x007fffffu); // normal -> subnormal
  // Tie rounding: 1 + 2^-24 is a tie between 1 and 1+2^-23 -> even (1).
  CHECK(S({1.0f, std::ldexp(1.0f, -24)}) == 1.0f);
  CHECK(S({1.0f, std::ldexp(1.0f, -24), std::ldexp(1.0f, -60)}) ==
        1.0f + std::ldexp(1.0f, -23));
}

TEST(ReproCpuOverflowBoundary) {
  const float inf = std::numeric_limits<float>::infinity();
  auto S = [](std::vector<float> v) {
    return repro_sum_cpu(v.data(), v.size());
  };
  CHECK(S({FLT_MAX, FLT_MAX}) == inf);
  CHECK(S({-FLT_MAX, -FLT_MAX}) == -inf);
  CHECK(S({FLT_MAX, FLT_MAX, -FLT_MAX}) ==
        FLT_MAX); // naive: inf - FLT_MAX = inf
  // FLT_MAX + half an ulp (2^103) ties with 2^128 and FLT_MAX's mantissa is odd
  // -> inf
  CHECK(S({FLT_MAX, std::ldexp(1.0f, 103)}) == inf);
  CHECK(S({FLT_MAX, std::ldexp(1.0f, 102)}) == FLT_MAX); // below the tie
  CHECK(S({FLT_MAX, std::ldexp(1.0f, 103), -std::ldexp(1.0f, 80)}) == FLT_MAX);
  // A long run of FLT_MAX that cancels: exact, no intermediate overflow.
  std::vector<float> v;
  for (int i = 0; i < 100000; ++i) {
    v.push_back(FLT_MAX);
    v.push_back(-FLT_MAX);
  }
  v.push_back(3.0f);
  CHECK(S(v) == 3.0f);
}

TEST(ReproCpuDf64Collapse) {
  // hi = RNE(exact), lo = RNE(exact - hi): 1 + 2^-30 + 2^-50 -> (1, 2^-30 +
  // 2^-50)
  ReproAcc a;
  acc_init(a);
  acc_add(a, 1.0f);
  acc_add(a, std::ldexp(1.0f, -30));
  acc_add(a, std::ldexp(1.0f, -50));
  float hi, lo;
  acc_to_df64(a, &hi, &lo);
  CHECK(hi == 1.0f);
  CHECK(lo == std::ldexp(1.0f, -30) + std::ldexp(1.0f, -50));
  acc_add(a, std::ldexp(1.0f, -80)); // now needs 51 bits below 2^-30: lo rounds
  acc_to_df64(a, &hi, &lo);
  CHECK(hi == 1.0f && lo == std::ldexp(1.0f, -30) + std::ldexp(1.0f, -50));
  // negative exact zero after cancellation -> (+0, +0)
  ReproAcc z;
  acc_init(z);
  acc_add(z, 2.0f);
  acc_add(z, -2.0f);
  acc_to_df64(z, &hi, &lo);
  CHECK(bits(hi) == 0u && bits(lo) == 0u);
}

// ================================ GPU sum
// ==========================================

TEST(ReproGpuEqualsCpuBitwise) {
  const int64_t sizes[] = {1, 2, 31, 32, 33, 1000, 1 << 20, (1 << 24) + 7};
  int checked = 0;
  for (int64_t n : sizes) {
    std::vector<std::vector<float>> sets = {randomish(n, 11),
                                            adversarial(n, 12)};
    if (n <= (1 << 20)) {
      for (int k = 0; k <= 6; ++k)
        if (!(k == 3 && n < 2))
          sets.push_back(specials(n, 13 + k, k));
    } else {
      sets.push_back(specials(n, 13, 3));
    }
    for (auto &x : sets) {
      check_bits_eq(gpu_sum(x), repro_sum_cpu(x.data(), x.size()),
                    "n=" + std::to_string(n));
      ++checked;
    }
  }
  std::printf("  %d (n, data) cases bit-identical CPU == GPU\n", checked);
}

TEST(ReproGpuLaunchInvariant) {
  for (int kind = 0; kind < 3; ++kind) {
    auto x = kind == 0   ? adversarial((1 << 20) + 3, 21)
             : kind == 1 ? randomish(100003, 22)
                         : specials(4097, 23, 6);
    const float cpu = repro_sum_cpu(x.data(), x.size());
    for (const auto &l : kLaunches)
      check_bits_eq(gpu_sum(x, l), cpu,
                    "launch (" + std::to_string(l.groups) + "," +
                        std::to_string(l.tg) + ")");
  }
}

TEST(ReproGpuPermutationInvariant) {
  auto x = adversarial(1 << 18, 31);
  const float ref = gpu_sum(x);
  std::mt19937 rng(32);
  for (int p = 0; p < 20; ++p) {
    std::shuffle(x.begin(), x.end(), rng);
    check_bits_eq(gpu_sum(x, kLaunches[p % 6]), ref,
                  "permutation " + std::to_string(p));
  }
}

TEST(ReproGpuTreeSumIsNotReproducible) {
  // The existing uncompensated tree sum (fixed launch shape) on permutations of
  // the same adversarial data: the bits change.
  MetalContext &ctx = testutil::ctx();
  KernelLibrary &l = testutil::lib();
  static int once = (register_reduce_kernels(l), 0);
  (void)once;
  Dispatcher disp(ctx);
  auto x = adversarial(1 << 18, 31);
  std::set<uint32_t> seen;
  std::mt19937 rng(32);
  for (int p = 0; p < 20; ++p) {
    std::shuffle(x.begin(), x.end(), rng);
    auto b = dev(x);
    seen.insert(bits(
        reduce_sum_f32(ctx, l, disp, *b, x.size(), /*compensated=*/false)));
  }
  std::printf("  tree sum: %zu distinct results over 20 permutations\n",
              seen.size());
  CHECK(seen.size() > 1);
}

TEST(ReproGpuAccuracy) {
  for (uint32_t seed = 0; seed < 5; ++seed) {
    auto x = adversarial(300001 + seed, 40 + seed);
    __int128 exact = 0;
    for (float v : x)
      exact += fixed_of(v);
    CHECK(ulp_err(gpu_sum(x, kLaunches[seed]), exact) <= 0.5);
  }
}

TEST(ReproGpuFastMathImmune) {
  // The design reads inputs as uint bits and does integer arithmetic only, so a
  // fast-math compile of kernels/numerics/repro.metal must give the SAME bits.
  // (Contrast: kernels/core/reduce.metal degrades to a tree sum under fast
  // math.) The accuracy tests above are the guard that would catch a
  // non-integer regression.
  for (int kind = 0; kind < 3; ++kind) {
    auto x = kind == 0 ? adversarial(1 << 16, 50)
                       : specials(5000, 51, kind == 1 ? 6 : 3);
    check_bits_eq(repro_sum_fastmath_for_test(x.data(), x.size(), {64, 256}),
                  repro_sum_cpu(x.data(), x.size()), "fast-math build");
  }
}

TEST(ReproGpuRejectsBadLaunch) {
  std::vector<float> x(100, 1.0f);
  CHECK_THROWS(gpu_sum(x, {1, 0}));
  CHECK_THROWS(gpu_sum(x, {1, 2048}));
  CHECK(gpu_sum(x, {3, 1}) == 100.0f);   // tg=1: legal, just slow
  CHECK(gpu_sum(x, {5, 100}) == 100.0f); // tg not a multiple of 32
  CHECK(gpu_sum({}, {}) == 0.0f);
}

// ================================ dot
// ==============================================

TEST(ReproDotGpuEqualsCpu) {
  const int64_t sizes[] = {1, 33, 1000, 1 << 20};
  for (int64_t n : sizes) {
    auto x = randomish(n, 60), y = adversarial(n, 61);
    check_bits_eq(gpu_dot(x, y), repro_dot_cpu(x.data(), y.data(), n),
                  "dot n=" + std::to_string(n));
    auto z = specials(
        n, 62, 6); // subnormal * subnormal products underflow f32: exact here
    check_bits_eq(gpu_dot(z, y), repro_dot_cpu(z.data(), y.data(), n),
                  "dot sub n=" + std::to_string(n));
  }
}

TEST(ReproDotPermutationAndLaunchInvariant) {
  auto x = adversarial(200003, 63), y = randomish(200003, 64);
  const float ref = repro_dot_cpu(x.data(), y.data(), x.size());
  std::vector<size_t> idx(x.size());
  for (size_t i = 0; i < idx.size(); ++i)
    idx[i] = i;
  std::mt19937 rng(65);
  for (int p = 0; p < 6; ++p) {
    std::shuffle(idx.begin(), idx.end(), rng);
    std::vector<float> xp(x.size()), yp(y.size());
    for (size_t i = 0; i < idx.size(); ++i) {
      xp[i] = x[idx[i]];
      yp[i] = y[idx[i]];
    }
    check_bits_eq(gpu_dot(xp, yp, kLaunches[p]), ref,
                  "dot perm/launch " + std::to_string(p));
  }
}

TEST(ReproDotAccuracy) {
  // Exact dot via 128-bit fixed point: |x|,|y| in [2^-10, 2^10) -> products
  // have LSB >= 2^-67, so scale 2^70 is exact; use doubles (exact 48-bit
  // products).
  std::mt19937_64 rng(66);
  std::uniform_real_distribution<double> ue(-10, 10), us(0, 1);
  for (int t = 0; t < 5; ++t) {
    const int n = 50000;
    std::vector<float> x(n), y(n);
    for (int i = 0; i < n; ++i) {
      x[i] = static_cast<float>(std::exp2(ue(rng)) * (us(rng) < .5 ? -1 : 1));
      y[i] = static_cast<float>(std::exp2(ue(rng)) * (us(rng) < .5 ? -1 : 1));
    }
    __int128 exact = 0;
    for (int i = 0; i < n; ++i) {
      const double p =
          static_cast<double>(x[i]) * static_cast<double>(y[i]); // exact
      int e;
      const double m = std::frexp(p, &e);
      const auto mi = static_cast<int64_t>(std::ldexp(m, 53));
      exact += static_cast<__int128>(mi) << (e - 53 + 70);
    }
    const float r = gpu_dot(x, y, kLaunches[t]);
    int e;
    const double rr = static_cast<double>(r);
    // exact - r in units of 2^-70, then in ulps of r
    double m = std::frexp(rr, &e);
    const __int128 rf =
        static_cast<__int128>(static_cast<int64_t>(std::ldexp(m, 53)))
        << (e - 53 + 70);
    const double diff = static_cast<double>(iabs(rf - exact));
    const double ulp = std::ldexp(1.0, std::ilogb(r) - 23 + 70);
    CHECK(diff / ulp <= 0.5);
  }
}

TEST(ReproDotCancellation) {
  // x.y == 0 exactly (every product appears once with each sign), but a naive
  // f32 dot in a shuffled order leaves a visible residue.
  std::mt19937_64 rng(67);
  std::uniform_real_distribution<double> ue(7, 11), uf(1, 2);
  std::vector<float> x, y;
  for (int i = 0; i < 5000; ++i) {
    float a = static_cast<float>(uf(rng) * std::exp2(ue(rng)));
    float b = static_cast<float>(uf(rng) * std::exp2(ue(rng) - 10));
    x.push_back(a);
    y.push_back(b);
    x.push_back(a);
    y.push_back(-b);
  }
  std::vector<size_t> idx(x.size());
  for (size_t i = 0; i < idx.size(); ++i)
    idx[i] = i;
  std::shuffle(idx.begin(), idx.end(), rng);
  std::vector<float> xs(x.size()), ys(y.size());
  for (size_t i = 0; i < idx.size(); ++i) {
    xs[i] = x[idx[i]];
    ys[i] = y[idx[i]];
  }
  float naive = 0;
  for (size_t i = 0; i < xs.size(); ++i)
    naive += xs[i] * ys[i];
  std::printf("  naive f32 dot = %.3g, exact = 0\n", naive);
  CHECK(std::fabs(naive) >= 1e-2f);
  CHECK(bits(gpu_dot(xs, ys)) == 0u);
  CHECK(bits(repro_dot_cpu(xs.data(), ys.data(), xs.size())) == 0u);
}

TEST(ReproDotSpecials) {
  const float inf = std::numeric_limits<float>::infinity();
  auto D = [](std::vector<float> a, std::vector<float> b) {
    const float c = repro_dot_cpu(a.data(), b.data(), a.size());
    check_bits_eq(gpu_dot(a, b), c, "dot specials");
    return c;
  };
  CHECK(std::isnan(D({inf, 1}, {0, 1}))); // inf * 0
  CHECK(D({inf, 1}, {-2, 1}) == -inf);
  CHECK(std::isnan(D({inf, inf}, {1, -1})));
  CHECK(D({1e30f, 1e30f}, {1e30f, -1e30f}) == 0.0f); // no intermediate overflow
  CHECK(D({1e30f, 1e30f}, {1e30f, 1e30f}) == inf);   // exact result overflows
  CHECK(D({from_bits(1)}, {0.5f}) == 0.0f);          // 2^-150: tie -> even (0)
  CHECK(D({from_bits(1), from_bits(1)}, {0.5f, std::ldexp(1.0f, -40)}) ==
        from_bits(1));
}

// ================================ gemv / axis0
// =====================================

TEST(ReproGemvGpuEqualsCpu) {
  const int64_t shapes[][2] = {{1, 1}, {7, 33}, {64, 1000}, {300, 4097}};
  for (auto &s : shapes) {
    const int64_t M = s[0], N = s[1];
    auto A = adversarial(M * N, 70), x = randomish(N, 71);
    std::vector<float> yg(M), yc(M);
    repro_gemv(A.data(), x.data(), yg.data(), M, N);
    repro_gemv_cpu(A.data(), x.data(), yc.data(), M, N);
    for (int64_t r = 0; r < M; ++r)
      check_bits_eq(yg[r], yc[r], "gemv row");
  }
}

TEST(ReproGemvColumnPermutationAndLaunchInvariant) {
  const int64_t M = 37, N = 5003;
  auto A = adversarial(M * N, 72), x = randomish(N, 73);
  std::vector<float> ref(M);
  repro_gemv(A.data(), x.data(), ref.data(), M, N);
  std::vector<int64_t> perm(N);
  for (int64_t i = 0; i < N; ++i)
    perm[i] = i;
  std::mt19937 rng(74);
  for (int t = 0; t < 6; ++t) {
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<float> Ap(M * N), xp(N), y(M);
    for (int64_t c = 0; c < N; ++c) {
      xp[c] = x[perm[c]];
      for (int64_t r = 0; r < M; ++r)
        Ap[r * N + c] = A[r * N + perm[c]];
    }
    repro_gemv(Ap.data(), xp.data(), y.data(), M, N, kLaunches[t]);
    for (int64_t r = 0; r < M; ++r)
      check_bits_eq(y[r], ref[r], "gemv perm");
  }
}

TEST(ReproGemvBatchSplitInvariant) {
  const int64_t M = 101, N = 777;
  auto A = adversarial(M * N, 75), x = randomish(N, 76);
  std::vector<float> whole(M);
  repro_gemv(A.data(), x.data(), whole.data(), M, N);
  for (int64_t k : {1, 13, 50, 100}) {
    std::vector<float> y(M);
    repro_gemv(A.data(), x.data(), y.data(), k, N, {3, 64});
    repro_gemv(A.data() + k * N, x.data(), y.data() + k, M - k, N, {5, 128});
    for (int64_t r = 0; r < M; ++r)
      check_bits_eq(y[r], whole[r], "split k=" + std::to_string(k));
  }
}

TEST(ReproGemvAxis0MatchesCpuSum) {
  const int64_t M = 4099, N = 37;
  auto a = adversarial(M * N, 77);
  for (const auto &l :
       {ReproLaunch{}, ReproLaunch{1, 32}, ReproLaunch{64, 1024}}) {
    std::vector<float> out(N);
    repro_sum_axis0(a.data(), out.data(), M, N, l);
    for (int64_t j = 0; j < N; ++j) {
      std::vector<float> col(M);
      for (int64_t i = 0; i < M; ++i)
        col[i] = a[i * N + j];
      check_bits_eq(out[j], repro_sum_cpu(col.data(), M), "axis0 col");
    }
  }
}

// ================================ residual
// =====================================

namespace {

// Shewchuk expansion: an exact sum of doubles as non-overlapping components.
void grow(std::vector<double> &e, double b) {
  std::vector<double> out;
  double q = b;
  for (double ei : e) {
    const double s = q + ei;
    const double bv = s - q;
    const double err = (q - (s - bv)) + (ei - bv);
    if (err != 0)
      out.push_back(err);
    q = s;
  }
  out.push_back(q);
  e.swap(out);
}

struct ResCase {
  int n;
  std::vector<double> A, x, b; // every value exactly df64-representable
};

double df64_round(double v) { // value -> nearest df64 (hi + lo), as a double
  const float h = static_cast<float>(v);
  const float l = static_cast<float>(v - h);
  return static_cast<double>(h) + static_cast<double>(l);
}

// Hard case: b ~= A x so the residual is tiny relative to |b| (cancellation).
ResCase make_case(int n, uint32_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> g;
  ResCase c{n, std::vector<double>(n * n), std::vector<double>(n),
            std::vector<double>(n)};
  for (auto &v : c.A)
    v = df64_round(g(rng));
  for (auto &v : c.x)
    v = df64_round(g(rng));
  for (int i = 0; i < n; ++i) {
    long double s = 0;
    for (int j = 0; j < n; ++j)
      s += static_cast<long double>(c.A[i * n + j]) * c.x[j];
    c.b[i] = df64_round(static_cast<double>(s));
  }
  return c;
}

// max_i |r_i - exact_i| / |exact_i|
double residual_rel_err(const ResCase &c, const std::vector<double> &r) {
  double worst = 0;
  for (int i = 0; i < c.n; ++i) {
    std::vector<double> e;
    auto split = [](double v, float &h, float &l) {
      h = static_cast<float>(v);
      l = static_cast<float>(v - h);
    };
    float bh, bl;
    split(c.b[i], bh, bl);
    grow(e, bh);
    grow(e, bl);
    for (int j = 0; j < c.n; ++j) {
      float ah, al, xh, xl;
      split(c.A[i * c.n + j], ah, al);
      split(c.x[j], xh, xl);
      grow(e, -static_cast<double>(ah) * xh);
      grow(e, -static_cast<double>(ah) * xl);
      grow(e, -static_cast<double>(al) * xh);
      grow(e, -static_cast<double>(al) * xl);
    }
    double exact = 0;
    for (double v : e)
      exact += v; // nonoverlapping: rounded value, rel err ~2^-52
    std::vector<double> d = e;
    grow(d, -r[i]);
    double diff = 0;
    for (double v : d)
      diff += v;
    if (exact == 0) {
      worst = std::max(worst, std::fabs(diff) == 0 ? 0.0 : 1.0);
    } else {
      worst = std::max(worst, std::fabs(diff) / std::fabs(exact));
    }
  }
  return worst;
}

} // namespace

TEST(ReproResidualAccuracy) {
  for (uint32_t seed = 0; seed < 4; ++seed) {
    ResCase c = make_case(64, 80 + seed);
    std::vector<double> r(64);
    repro_residual(c.A.data(), c.x.data(), c.b.data(), r.data(), 64, 0, 0);
    double rn = 0, bn = 0;
    for (int i = 0; i < 64; ++i) {
      rn = std::max(rn, std::fabs(r[i]));
      bn = std::max(bn, std::fabs(c.b[i]));
    }
    const double err = residual_rel_err(c, r);
    if (seed == 0)
      std::printf("  |r|/|b| = %.2e, rel err = %.2e (bound 2^-44 = %.2e)\n",
                  rn / bn, err, std::ldexp(1.0, -44));
    CHECK(rn < 1e-6 * bn); // really the cancellation case
    CHECK(err <= std::ldexp(1.0, -44));
  }
}

TEST(ReproResidualPlainF32IsWorse) {
  // Companion: a straightforward f32 residual of the same inputs is
  // far less accurate relative to the tiny r (guards against a vacuous pass).
  ResCase c = make_case(64, 80);
  std::vector<double> r(64);
  for (int i = 0; i < 64; ++i) {
    float s = static_cast<float>(c.b[i]);
    for (int j = 0; j < 64; ++j)
      s -= static_cast<float>(c.A[i * 64 + j]) * static_cast<float>(c.x[j]);
    r[i] = s;
  }
  CHECK(residual_rel_err(c, r) > 1e-3);
}

TEST(ReproResidualLaunchAndPermutationInvariant) {
  const int n = 97;
  ResCase c = make_case(n, 90);
  std::vector<double> ref(n), cpu(n);
  repro_residual(c.A.data(), c.x.data(), c.b.data(), ref.data(), n, 0, 0);
  repro_residual_cpu_f64(c.A.data(), c.x.data(), c.b.data(), cpu.data(), n);
  CHECK(std::memcmp(ref.data(), cpu.data(), n * 8) == 0);
  std::vector<int> perm(n);
  for (int i = 0; i < n; ++i)
    perm[i] = i;
  std::mt19937 rng(91);
  for (const auto &l : kLaunches) {
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<double> Ap(n * n), xp(n), r(n);
    for (int j = 0; j < n; ++j) {
      xp[j] = c.x[perm[j]];
      for (int i = 0; i < n; ++i)
        Ap[i * n + j] = c.A[i * n + perm[j]];
    }
    repro_residual(Ap.data(), xp.data(), c.b.data(), r.data(), n,
                   static_cast<int>(l.groups), static_cast<int>(l.tg));
    CHECK(std::memcmp(r.data(), ref.data(), n * 8) == 0);
  }
}

TEST(ReproResidualF32AMatchesCpu) {
  const int64_t n = 33;
  auto ah = randomish(n * n, 92), xh = randomish(n, 93), xl = randomish(n, 94);
  auto bh = randomish(n, 95), bl = randomish(n, 96);
  for (auto &v : xl)
    v = std::ldexp(v, -24);
  std::vector<float> rh(n), rl(n);
  repro_residual_cpu(ah.data(), nullptr, xh.data(), xl.data(), bh.data(),
                     bl.data(), rh.data(), rl.data(), n);
  MetalContext &ctx = testutil::ctx();
  auto dA = dev(ah), dxh = dev(xh), dxl = dev(xl), dbh = dev(bh), dbl = dev(bl);
  auto dr = ctx.alloc({2 * n}, DType::F32);
  repro_residual_df64(rlib(), *dA, nullptr, *dxh, *dxl, *dbh, *dbl, *dr, n,
                      {2, 64});
  const float *g = static_cast<const float *>(dr->contents());
  for (int64_t i = 0; i < n; ++i) {
    check_bits_eq(g[2 * i], rh[i], "residual hi");
    check_bits_eq(g[2 * i + 1], rl[i], "residual lo");
  }
}

TEST(ReproResidualErrors) {
  double A[4] = {1e300, 0, 0, 1}, x[2] = {1, 1}, b[2] = {0, 0}, r[2];
  CHECK_THROWS(repro_residual(A, x, b, r, 2, 0, 0)); // outside f32 range
  double A2[4] = {NAN, 0, 0, 1};
  repro_residual(A2, x, b, r, 2, 0, 0); // NaN propagates, no throw
  CHECK(std::isnan(r[0]));
  CHECK(r[1] == -1.0);
  CHECK_THROWS(repro_residual(A2, x, b, r, 2, 0, 4096)); // bad tg
}
