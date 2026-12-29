// Refined batched tiny solves (kernels/linalg/refine_batch.metal,
// ops/refine_batch).
//
//   RefineBatched*   f32 LU + three-limb refinement, one GPU thread per system
//
// The reference is a double LU followed by refinement with a double-double
// residual (std::fma gives exact products): accurate to ~cond * 2^-100, far
// below the 2^-50 bounds asserted here. Matrices are H_u diag(sigma) H_v with
// Householder reflectors, so the 2-norm condition number is set directly.

#include "gpu_test_util.h"
#include "test_framework.h"

#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/refine_batch.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace metalsci;

namespace {

struct Batch {
  int64_t batch = 0, n = 0;
  std::vector<double> A, b;
};

// Householder reflector I - 2 v v^T / v^T v applied on the left of M (n x n,
// row-major).
void reflect_rows(std::vector<double> &M, int64_t n,
                  const std::vector<double> &v) {
  double vv = 0.0;
  for (double t : v)
    vv += t * t;
  for (int64_t j = 0; j < n; ++j) {
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i)
      s += v[static_cast<size_t>(i)] * M[static_cast<size_t>(i * n + j)];
    for (int64_t i = 0; i < n; ++i)
      M[static_cast<size_t>(i * n + j)] -=
          2.0 * v[static_cast<size_t>(i)] * s / vv;
  }
}

// cond is log-uniform in [1, cmax].
Batch make_batch(int64_t batch, int64_t n, double cmax, uint32_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> g(0.0, 1.0);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  Batch B;
  B.batch = batch;
  B.n = n;
  B.A.resize(static_cast<size_t>(batch * n * n));
  B.b.resize(static_cast<size_t>(batch * n));
  std::vector<double> M(static_cast<size_t>(n * n)), v(static_cast<size_t>(n));
  for (int64_t s = 0; s < batch; ++s) {
    const double c = std::pow(cmax, u(rng));
    std::fill(M.begin(), M.end(), 0.0);
    for (int64_t i = 0; i < n; ++i)
      M[static_cast<size_t>(i * n + i)] =
          std::pow(c, -static_cast<double>(i) / static_cast<double>(n - 1));
    for (int r = 0; r < 2; ++r) { // left: two reflectors
      for (auto &t : v)
        t = g(rng);
      reflect_rows(M, n, v);
    }
    // Right multiplication by a reflector = reflect the transpose's rows.
    std::vector<double> T(static_cast<size_t>(n * n));
    for (int64_t i = 0; i < n; ++i)
      for (int64_t j = 0; j < n; ++j)
        T[static_cast<size_t>(j * n + i)] = M[static_cast<size_t>(i * n + j)];
    for (int r = 0; r < 2; ++r) {
      for (auto &t : v)
        t = g(rng);
      reflect_rows(T, n, v);
    }
    const double scale = std::ldexp(1.0, static_cast<int>(rng() % 9) - 4);
    for (int64_t i = 0; i < n; ++i)
      for (int64_t j = 0; j < n; ++j)
        B.A[static_cast<size_t>(s * n * n + i * n + j)] =
            scale * T[static_cast<size_t>(j * n + i)];
    for (int64_t i = 0; i < n; ++i)
      B.b[static_cast<size_t>(s * n + i)] = g(rng);
  }
  return B;
}

// ---- double reference
// --------------------------------------------------------------

struct LU {
  int64_t n;
  std::vector<double> a;
  std::vector<int64_t> piv;
};

LU lu_factor(const double *A, int64_t n) {
  LU f{n, std::vector<double>(A, A + n * n),
       std::vector<int64_t>(static_cast<size_t>(n))};
  auto &a = f.a;
  for (int64_t k = 0; k < n; ++k) {
    int64_t p = k;
    for (int64_t i = k + 1; i < n; ++i)
      if (std::fabs(a[static_cast<size_t>(i * n + k)]) >
          std::fabs(a[static_cast<size_t>(p * n + k)]))
        p = i;
    f.piv[static_cast<size_t>(k)] = p;
    for (int64_t j = 0; j < n; ++j)
      std::swap(a[static_cast<size_t>(k * n + j)],
                a[static_cast<size_t>(p * n + j)]);
    for (int64_t i = k + 1; i < n; ++i) {
      const double m =
          a[static_cast<size_t>(i * n + k)] / a[static_cast<size_t>(k * n + k)];
      a[static_cast<size_t>(i * n + k)] = m;
      for (int64_t j = k + 1; j < n; ++j)
        a[static_cast<size_t>(i * n + j)] -=
            m * a[static_cast<size_t>(k * n + j)];
    }
  }
  return f;
}

void lu_apply(const LU &f, double *r) {
  const int64_t n = f.n;
  for (int64_t k = 0; k < n; ++k)
    std::swap(r[k], r[f.piv[static_cast<size_t>(k)]]);
  for (int64_t i = 1; i < n; ++i)
    for (int64_t j = 0; j < i; ++j)
      r[i] -= f.a[static_cast<size_t>(i * n + j)] * r[j];
  for (int64_t i = n - 1; i >= 0; --i) {
    for (int64_t j = i + 1; j < n; ++j)
      r[i] -= f.a[static_cast<size_t>(i * n + j)] * r[j];
    r[i] /= f.a[static_cast<size_t>(i * n + i)];
  }
}

inline void two_sum(double a, double b, double &s, double &e) {
  s = a + b;
  const double bb = s - a;
  e = (a - (s - bb)) + (b - bb);
}

// Reference solution as an unevaluated double-double (hi[i] + lo[i]).
void reference(const Batch &B, std::vector<double> &hi, std::vector<double> &lo,
               std::vector<double> *plain = nullptr) {
  const int64_t n = B.n;
  hi.assign(static_cast<size_t>(B.batch * n), 0.0);
  lo.assign(static_cast<size_t>(B.batch * n), 0.0);
  if (plain)
    plain->assign(static_cast<size_t>(B.batch * n), 0.0);
  std::vector<double> r(static_cast<size_t>(n));
  for (int64_t s = 0; s < B.batch; ++s) {
    const double *A = &B.A[static_cast<size_t>(s * n * n)];
    const double *b = &B.b[static_cast<size_t>(s * n)];
    double *xh = &hi[static_cast<size_t>(s * n)];
    double *xl = &lo[static_cast<size_t>(s * n)];
    LU f = lu_factor(A, n);
    std::copy(b, b + n, xh);
    lu_apply(f, xh);
    if (plain)
      std::copy(xh, xh + n, &(*plain)[static_cast<size_t>(s * n)]);
    for (int step = 0; step < 4; ++step) {
      for (int64_t i = 0; i < n; ++i) {
        double sh = b[i], sl = 0.0;
        for (int64_t j = 0; j < n; ++j) {
          const double p = -A[i * n + j] * xh[j];
          const double pe =
              std::fma(-A[i * n + j], xh[j], -p); // exact remainder
          double t, e;
          two_sum(sh, p, t, e);
          sh = t;
          sl += e + pe - A[i * n + j] * xl[j];
        }
        r[static_cast<size_t>(i)] = sh + sl;
      }
      lu_apply(f, r.data());
      for (int64_t i = 0; i < n; ++i) {
        double t, e, h, l;
        two_sum(xh[i], r[static_cast<size_t>(i)], t, e);
        two_sum(t, xl[i] + e, h, l);
        xh[i] = h;
        xl[i] = l;
      }
    }
  }
}

// Relative inf-norm forward error per system against the double-double
// reference.
std::vector<double> fwd_err(const Batch &B, const std::vector<double> &x,
                            const std::vector<double> &hi,
                            const std::vector<double> &lo) {
  std::vector<double> e(static_cast<size_t>(B.batch));
  for (int64_t s = 0; s < B.batch; ++s) {
    double num = 0.0, den = 0.0;
    for (int64_t i = 0; i < B.n; ++i) {
      const size_t o = static_cast<size_t>(s * B.n + i);
      num = std::max(num, std::fabs((x[o] - hi[o]) - lo[o]));
      den = std::max(den, std::fabs(hi[o]));
    }
    e[static_cast<size_t>(s)] = num / den;
  }
  return e;
}

double quantile(std::vector<double> v, double q) {
  std::sort(v.begin(), v.end());
  return v[static_cast<size_t>(
      std::min<double>(static_cast<double>(v.size()) - 1,
                       q * static_cast<double>(v.size() - 1)))];
}

struct Out {
  std::vector<double> x;
  std::vector<float> pivmin, corr;
};

Out solve(const Batch &B, int iters = kRefineBatchDefaultIters, int limbs = 3) {
  Out o{std::vector<double>(static_cast<size_t>(B.batch * B.n)),
        std::vector<float>(static_cast<size_t>(B.batch)),
        std::vector<float>(static_cast<size_t>(B.batch))};
  refine_batch_solve_f64(B.A.data(), B.b.data(), o.x.data(), o.pivmin.data(),
                         o.corr.data(), B.batch, B.n, iters, limbs);
  return o;
}

bool same_bits(double a, double b) {
  return std::memcmp(&a, &b, sizeof a) == 0;
}

constexpr double kTight = 0x1p-50; // ~8.9e-16: a few f64 ulps

} // namespace

// Converged systems are f64-accurate, and the double LU baseline is not better.
TEST(RefineBatchedAccuracy) {
  testutil::ctx();
  for (int64_t n = 2; n <= 8; ++n) {
    Batch B = make_batch(4096, n, 1e4, 100 + static_cast<uint32_t>(n));
    std::vector<double> hi, lo, plain;
    reference(B, hi, lo, &plain);
    Out o = solve(B);
    auto e = fwd_err(B, o.x, hi, lo);
    auto el = fwd_err(B, plain, hi, lo);
    int64_t conv = 0;
    for (int64_t s = 0; s < B.batch; ++s) {
      CHECK(o.pivmin[static_cast<size_t>(s)] > 0.0f);
      if (o.corr[static_cast<size_t>(s)] <= static_cast<float>(kTight)) {
        ++conv;
        CHECK(e[static_cast<size_t>(s)] <= kTight);
      }
    }
    const double med = quantile(e, 0.5), p999 = quantile(e, 0.999);
    std::printf(
        "n=%lld conv=%lld/%lld fwd median %.3g p99.9 %.3g max %.3g | double LU "
        "median %.3g p99.9 %.3g\n",
        static_cast<long long>(n), static_cast<long long>(conv),
        static_cast<long long>(B.batch), med, p999, quantile(e, 1.0),
        quantile(el, 0.5), quantile(el, 0.999));
    CHECK(conv >= B.batch * 999 / 1000);
    CHECK(med <= quantile(el, 0.5));
    CHECK(p999 <= 10.0 * quantile(el, 0.999));
    CHECK(quantile(e, 1.0) <= kTight);
  }
}

// Companion: the same data solved in plain f32 (iters = 0), and with only two
// limbs, must be measurably worse. Under fast math the three-limb path would
// collapse to one of these, so RefineBatchedAccuracy cannot pass vacuously.
TEST(RefineBatchedBeatsF32) {
  testutil::ctx();
  Batch B = make_batch(4096, 6, 1e4, 7);
  std::vector<double> hi, lo;
  reference(B, hi, lo);
  const double m3 = quantile(fwd_err(B, solve(B).x, hi, lo), 0.5);
  const double m0 = quantile(fwd_err(B, solve(B, 0).x, hi, lo), 0.5);
  const double m2 = quantile(
      fwd_err(B, solve(B, kRefineBatchDefaultIters, 2).x, hi, lo), 0.5);
  std::printf("median fwd err: f32 %.3g, two limbs %.3g, three limbs %.3g\n",
              m0, m2, m3);
  CHECK(m0 > 1e-8);
  CHECK(m0 >= 1e5 * m3);
  CHECK(m2 >= 10.0 * m3);
}

TEST(RefineBatchedConvergenceFlag) {
  testutil::ctx();
  Batch B = make_batch(2048, 8, 1e4, 9);
  Out o = solve(B, 0);
  for (float c : o.corr)
    CHECK(std::isinf(c)); // no refinement, no evidence
  // Three steps leave some systems short of the f64 threshold; more steps never
  // hurt.
  Out o3 = solve(B, 3), o5 = solve(B, 5);
  int64_t c3 = 0, c5 = 0;
  for (int64_t s = 0; s < B.batch; ++s) {
    c3 += o3.corr[static_cast<size_t>(s)] <= static_cast<float>(kTight);
    c5 += o5.corr[static_cast<size_t>(s)] <= static_cast<float>(kTight);
  }
  CHECK(c5 >= c3);
  CHECK(c5 == B.batch);
}

// Ill-conditioned beyond f32 LU's reach: never claim convergence while wrong.
TEST(RefineBatchedReportsIllConditioned) {
  testutil::ctx();
  for (double cond : {1e9, 1e12}) {
    Batch C = make_batch(2048, 8, cond, 12); // cond log-uniform in [1, cond]
    std::vector<double> hi, lo;
    reference(C, hi, lo);
    Out o = solve(C);
    auto e = fwd_err(C, o.x, hi, lo);
    int64_t flagged = 0;
    for (int64_t s = 0; s < C.batch; ++s) {
      const bool claims =
          o.pivmin[static_cast<size_t>(s)] > 0.0f &&
          o.corr[static_cast<size_t>(s)] <= static_cast<float>(kTight);
      if (claims)
        CHECK(e[static_cast<size_t>(s)] <= kTight * 64);
      else
        ++flagged;
      CHECK(!std::isnan(o.corr[static_cast<size_t>(s)]));
    }
    std::printf("cond<=%.0e: %lld/%lld flagged not converged\n", cond,
                static_cast<long long>(flagged),
                static_cast<long long>(C.batch));
    CHECK(flagged > 0); // the flag has power
  }
}

// Exactly singular and non-finite systems: pivmin == 0, and their neighbours
// are bitwise what they would be without them.
TEST(RefineBatchedSingularNoLeak) {
  testutil::ctx();
  const int64_t n = 4;
  Batch good = make_batch(64, n, 1e3, 13);
  Batch mixed = good;
  std::vector<int64_t> bad_at = {3, 17, 40, 63};
  // dup rows / zero matrix / NaN in A / Inf in b
  auto sysA = [&](int64_t s) {
    return &mixed.A[static_cast<size_t>(s * n * n)];
  };
  std::copy(sysA(3), sysA(3) + n, sysA(3) + n); // row1 = row0
  std::fill(sysA(17), sysA(17) + n * n, 0.0);
  sysA(40)[5] = std::numeric_limits<double>::quiet_NaN();
  mixed.b[static_cast<size_t>(63 * n + 2)] =
      std::numeric_limits<double>::infinity();

  Out g = solve(good), m = solve(mixed);
  for (int64_t s = 0; s < good.batch; ++s) {
    const bool bad = std::find(bad_at.begin(), bad_at.end(), s) != bad_at.end();
    if (bad) {
      CHECK(m.pivmin[static_cast<size_t>(s)] == 0.0f);
      continue;
    }
    CHECK(m.pivmin[static_cast<size_t>(s)] == g.pivmin[static_cast<size_t>(s)]);
    CHECK(m.corr[static_cast<size_t>(s)] == g.corr[static_cast<size_t>(s)]);
    for (int64_t i = 0; i < n; ++i) {
      const size_t o = static_cast<size_t>(s * n + i);
      CHECK(std::isfinite(m.x[o]));
      CHECK(same_bits(m.x[o], g.x[o]));
    }
  }
}

// One thread per system: a system's bits do not depend on the batch around it.
TEST(RefineBatchedBatchInvariant) {
  testutil::ctx();
  Batch B = make_batch(5000, 7, 1e4, 15);
  Out all = solve(B);
  for (int64_t s : {0LL, 1LL, 2500LL, 4999LL}) {
    Batch one;
    one.batch = 1;
    one.n = B.n;
    one.A.assign(B.A.begin() + s * 49, B.A.begin() + (s + 1) * 49);
    one.b.assign(B.b.begin() + s * 7, B.b.begin() + (s + 1) * 7);
    Out o = solve(one);
    for (int64_t i = 0; i < 7; ++i)
      CHECK(same_bits(o.x[static_cast<size_t>(i)],
                      all.x[static_cast<size_t>(s * 7 + i)]));
    CHECK(o.corr[0] == all.corr[static_cast<size_t>(s)]);
  }
}

// Power-of-two pre-scaling: inputs far outside f32's exponent range give
// exactly the scaled answer (the GPU sees identical limbs).
TEST(RefineBatchedExponentRange) {
  testutil::ctx();
  Batch B = make_batch(256, 5, 1e3, 17);
  Out ref = solve(B);
  for (int ea : {200, -200}) {
    for (int eb : {300, -300, 0}) {
      Batch S = B;
      for (auto &v : S.A)
        v = std::ldexp(v, ea);
      for (auto &v : S.b)
        v = std::ldexp(v, eb);
      Out o = solve(S);
      for (size_t i = 0; i < o.x.size(); ++i)
        CHECK(same_bits(o.x[i], std::ldexp(ref.x[i], eb - ea)));
    }
  }
}

TEST(RefineBatchedRejectsBadArgs) {
  testutil::ctx();
  std::vector<double> A(81, 1.0), b(9, 1.0), x(9);
  CHECK_THROWS(refine_batch_solve_f64(A.data(), b.data(), x.data(), nullptr,
                                      nullptr, 1, 1, 3, 3));
  CHECK_THROWS(refine_batch_solve_f64(A.data(), b.data(), x.data(), nullptr,
                                      nullptr, 1, 9, 3, 3));
  CHECK_THROWS(refine_batch_solve_f64(A.data(), b.data(), x.data(), nullptr,
                                      nullptr, 1, 2, 3, 4));
  CHECK_THROWS(refine_batch_solve_f64(A.data(), b.data(), x.data(), nullptr,
                                      nullptr, 1, 2, -1, 3));
  // batch 0 is a no-op, not an error.
  refine_batch_solve_f64(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 4, 3,
                         3);
}
