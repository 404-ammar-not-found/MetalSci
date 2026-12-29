// Mixed-precision iterative refinement.
//
//   RefineTrsv*      correction solve (L Lᵀ x = r) via cblas_strsv on
//   MTLBuffer.contents RefineResidual*  df64 residual r = b - (A_hi + A_lo) x
//   on the GPU RefineSolve*     the refinement driver; reproducible-residual
//   integration
//
// References are computed in double-double on the CPU: every limb product here
// is f32 x f32, which is exact in double, so a double-double accumulation of
// those exact products is accurate to ~2^-100 -- far below anything the GPU is
// being held to.

#include "gpu_test_util.h"
#include "test_framework.h"

#include "metalsci/metal/dtype.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/cholesky.h"
#include "metalsci/ops/refine.h"
#include "metalsci/runtime/dispatcher.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace metalsci;

namespace {

KernelLibrary &refine_lib() {
  KernelLibrary &l = testutil::lib();
  static int once = (register_refine_kernels(l), 0);
  (void)once;
  return l;
}

std::shared_ptr<MetalBuffer> upload(const std::vector<float> &v) {
  return testutil::ctx().from_host(v.data(), {static_cast<int64_t>(v.size())},
                                   DType::F32);
}

const float *fp(MetalBuffer &b) {
  return static_cast<const float *>(b.contents());
}

// Symmetric positive definite, f32: B Bᵀ / n + I.
std::vector<float> spd_f32(int64_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> d(-1.0, 1.0);
  std::vector<double> B(static_cast<size_t>(n * n));
  for (auto &v : B)
    v = d(rng);
  std::vector<float> A(static_cast<size_t>(n * n));
  for (int64_t i = 0; i < n; ++i)
    for (int64_t j = 0; j <= i; ++j) {
      double s = 0.0;
      for (int64_t k = 0; k < n; ++k)
        s += B[static_cast<size_t>(i * n + k)] *
             B[static_cast<size_t>(j * n + k)];
      s = s / static_cast<double>(n) + (i == j ? 1.0 : 0.0);
      A[static_cast<size_t>(i * n + j)] = A[static_cast<size_t>(j * n + i)] =
          static_cast<float>(s);
    }
  return A;
}

// ---- double-double accumulation (reference only)
// --------------------------------
struct DD {
  double hi = 0.0, lo = 0.0;
};
inline void dd_add(DD &a, double b) {
  const double s = a.hi + b;
  const double bb = s - a.hi;
  const double e = (a.hi - (s - bb)) + (b - bb);
  const double lo = a.lo + e;
  const double h = s + lo;
  a.lo = lo - (h - s);
  a.hi = h;
}

// The residual problem: A (f64, split into f32 limbs), x and b as df64.
struct ResidualCase {
  int64_t n;
  std::vector<float> ahi, alo, x, b; // x, b interleaved (hi, lo)
};

void split(double v, float &hi, float &lo) {
  hi = static_cast<float>(v);
  lo = static_cast<float>(v - static_cast<double>(hi));
}

// x is the true solution perturbed by ~1e-7 relative, as an f32 solve would
// leave it, so r = b - A x is ~1e-7 of b: the cancellation-heavy case
// refinement lives in.
ResidualCase make_case(int64_t n, uint32_t seed, double perturb = 1e-7) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> d(-1.0, 1.0);
  std::vector<double> B(static_cast<size_t>(n * n)),
      A(static_cast<size_t>(n * n));
  for (auto &v : B)
    v = d(rng);
  for (int64_t i = 0; i < n; ++i)
    for (int64_t j = 0; j <= i; ++j) {
      double s = 0.0;
      for (int64_t k = 0; k < n; ++k)
        s += B[static_cast<size_t>(i * n + k)] *
             B[static_cast<size_t>(j * n + k)];
      s = s / static_cast<double>(n) + (i == j ? 1.0 : 0.0);
      A[static_cast<size_t>(i * n + j)] = A[static_cast<size_t>(j * n + i)] = s;
    }
  ResidualCase c;
  c.n = n;
  c.ahi.resize(static_cast<size_t>(n * n));
  c.alo.resize(static_cast<size_t>(n * n));
  for (size_t i = 0; i < A.size(); ++i)
    split(A[i], c.ahi[i], c.alo[i]);
  std::vector<double> xt(static_cast<size_t>(n));
  for (auto &v : xt)
    v = d(rng);
  c.b.resize(static_cast<size_t>(2 * n));
  c.x.resize(static_cast<size_t>(2 * n));
  for (int64_t i = 0; i < n; ++i) {
    DD s;
    for (int64_t j = 0; j < n; ++j)
      dd_add(s, A[static_cast<size_t>(i * n + j)] * xt[static_cast<size_t>(j)]);
    split(s.hi + s.lo, c.b[static_cast<size_t>(2 * i)],
          c.b[static_cast<size_t>(2 * i + 1)]);
    split(xt[static_cast<size_t>(i)] * (1.0 + perturb * d(rng)),
          c.x[static_cast<size_t>(2 * i)], c.x[static_cast<size_t>(2 * i + 1)]);
  }
  return c;
}

// Reference residual from the exact limbs, plus the normwise scale ‖|A||x|‖∞ +
// ‖b‖∞.
std::vector<double> ref_residual(const ResidualCase &c, double *scale) {
  const int64_t n = c.n;
  std::vector<double> r(static_cast<size_t>(n));
  double sc = 0.0, bmax = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    DD s;
    dd_add(s, static_cast<double>(c.b[static_cast<size_t>(2 * i)]));
    dd_add(s, static_cast<double>(c.b[static_cast<size_t>(2 * i + 1)]));
    double ax = 0.0;
    for (int64_t j = 0; j < n; ++j) {
      const double ah = c.ahi[static_cast<size_t>(i * n + j)],
                   al = c.alo[static_cast<size_t>(i * n + j)];
      const double xh = c.x[static_cast<size_t>(2 * j)],
                   xl = c.x[static_cast<size_t>(2 * j + 1)];
      const double p0 = ah * xh, p1 = ah * xl, p2 = al * xh,
                   p3 = al * xl; // exact
      dd_add(s, -p0);
      dd_add(s, -p1);
      dd_add(s, -p2);
      dd_add(s, -p3);
      ax += std::fabs((ah + al) * (xh + xl));
    }
    r[static_cast<size_t>(i)] = s.hi + s.lo;
    sc = std::max(sc, ax);
    bmax = std::max(
        bmax, std::fabs(static_cast<double>(c.b[static_cast<size_t>(2 * i)])));
  }
  *scale = sc + bmax;
  return r;
}

struct ResidualErr {
  double rel, normwise, rnorm_over_b;
};

ResidualErr run_residual(const ResidualCase &c, bool use_df64) {
  KernelLibrary &lib = refine_lib();
  Dispatcher disp(testutil::ctx());
  auto ah = upload(c.ahi), al = upload(c.alo), x = upload(c.x), b = upload(c.b);
  auto r = testutil::ctx().alloc({2 * c.n}, DType::F32);
  refine_residual(lib, disp, *ah, *al, *x, *b, *r, c.n, use_df64);
  disp.wait();
  double scale = 0.0;
  auto ref = ref_residual(c, &scale);
  double err = 0.0, rmax = 0.0, bmax = 0.0;
  const float *g = fp(*r);
  for (int64_t i = 0; i < c.n; ++i) {
    const double got =
        static_cast<double>(g[2 * i]) + static_cast<double>(g[2 * i + 1]);
    CHECK(std::isfinite(got));
    err = std::max(err, std::fabs(got - ref[static_cast<size_t>(i)]));
    rmax = std::max(rmax, std::fabs(ref[static_cast<size_t>(i)]));
    bmax = std::max(
        bmax, std::fabs(static_cast<double>(c.b[static_cast<size_t>(2 * i)])));
  }
  return {err / rmax, err / scale, rmax / bmax};
}

} // namespace

// ============================================================================
// correction solve
// ============================================================================

TEST(RefineTrsvRejectsShortFactor) {
  auto l = upload({1, 0, 1}), x = upload({1, 2});
  try {
    trsv_solve_f32(*l, *x, 2);
  } catch (const std::invalid_argument &) {
    return;
  }
  CHECK(false);
}

TEST(RefineTrsvRejectsOverlappingBuffers) {
  auto l = upload({1, 0, 0, 1});
  try {
    trsv_solve_f32(*l, *l, 2);
  } catch (const std::invalid_argument &) {
    return;
  }
  CHECK(false);
}

TEST(RefineTrsvIgnoresUpperTriangle) {
  auto l = upload({2, NAN, 1, 1}), x = upload({6, 4});
  trsv_solve_f32(*l, *x, 2);
  CHECK(fp(*x)[0] == 1 && fp(*x)[1] == 1);
}

TEST(RefineTrsvSolves) {
  for (int64_t n : {1, 7, 64, 65, 200, 1024}) {
    auto Af = spd_f32(n, static_cast<uint32_t>(100 + n));
    auto L = upload(Af);
    CHECK(cholesky_f32(testutil::ctx(), refine_lib(), *L, n) == 0);

    std::mt19937 rng(static_cast<uint32_t>(n));
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> r(static_cast<size_t>(n));
    for (auto &v : r)
      v = d(rng);
    auto x = upload(r);
    trsv_solve_f32(*L, *x, n);

    // ‖L Lᵀ x − r‖∞ / (‖L‖∞² ‖x‖∞), in double.
    const float *l = fp(*L);
    const float *xv = fp(*x);
    std::vector<double> y(static_cast<size_t>(n), 0.0); // y = Lᵀ x
    for (int64_t k = 0; k < n; ++k)
      for (int64_t i = k; i < n; ++i)
        y[static_cast<size_t>(k)] += static_cast<double>(l[i * n + k]) * xv[i];
    double num = 0.0, lnorm = 0.0, xnorm = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      double s = 0.0, row = 0.0;
      for (int64_t k = 0; k <= i; ++k) {
        s += static_cast<double>(l[i * n + k]) * y[static_cast<size_t>(k)];
        row += std::fabs(static_cast<double>(l[i * n + k]));
      }
      num = std::max(
          num, std::fabs(s - static_cast<double>(r[static_cast<size_t>(i)])));
      lnorm = std::max(lnorm, row);
      xnorm = std::max(xnorm, std::fabs(static_cast<double>(xv[i])));
    }
    const double rel = num / (lnorm * lnorm * xnorm);
    std::printf("  N=%-5lld  ||LL^T x - r|| / (||L||^2 ||x||) = %.3e\n",
                static_cast<long long>(n), rel);
    CHECK(rel <= 1e-6);
  }
}

TEST(RefineTrsvNoCopy) {
  const int64_t n = 64;
  auto L = upload(spd_f32(n, 7));
  CHECK(cholesky_f32(testutil::ctx(), refine_lib(), *L, n) == 0);
  auto x = upload(std::vector<float>(static_cast<size_t>(n), 1.0f));
  trsv_solve_f32(*L, *x, n);
  const void *pl = nullptr, *px = nullptr;
  trsv_last_blas_ptrs(&pl, &px);
  CHECK(pl == L->contents());
  CHECK(px == x->contents());
}

// ============================================================================
// df64 residual
// ============================================================================
//
// Require relative accuracy against the small residual, not just the input
// scale.
TEST(RefineResidualRejectsMissingLowLimb) {
  Dispatcher disp(testutil::ctx());
  auto a = upload({1}), lo = upload({0}), x = upload({1, 0}),
       b = upload({1, 0});
  auto r = upload({0});
  try {
    refine_residual(refine_lib(), disp, *a, *lo, *x, *b, *r, 1);
  } catch (const std::invalid_argument &) {
    return;
  }
  CHECK(false);
}

TEST(RefineResidualLowTimesLow) {
  // (1 + u)(1 - u) = 1 - u². Dropping the low-low product gives zero.
  const float u = 0x1p-25f;
  ResidualCase c{1, {1}, {u}, {1, -u}, {1, 0}};
  CHECK(run_residual(c, true).rel == 0);
  CHECK(run_residual(c, false).rel == 1);
}

TEST(RefineResidualCancelsHighProducts) {
  // The two high products nearly cancel; the low limb carries the whole answer.
  const float u = 0x1p-25f;
  ResidualCase c{2, {1, -1, -1, 1}, {u, 0, 0, -u}, {1, 0, 1, 0}, {0, 0, 0, 0}};
  c.b = {u, u * u, -u, -u * u};
  CHECK(run_residual(c, true).rel == 0);
  CHECK(run_residual(c, false).rel > 1);
}

TEST(RefineResidualRejectsAliasedInput) {
  Dispatcher disp(testutil::ctx());
  auto a = upload({1}), lo = upload({0}), x = upload({1, 0}),
       b = upload({1, 0});
  try {
    refine_residual(refine_lib(), disp, *a, *lo, *x, *b, *x, 1);
  } catch (const std::invalid_argument &) {
    return;
  }
  CHECK(false);
}

TEST(RefineResidualAccuracy) {
  for (int64_t n : {64, 257, 1024}) {
    auto c = make_case(n, static_cast<uint32_t>(11 + n));
    auto e = run_residual(c, true);
    std::printf("  N=%-5lld  ||r||/||b||=%.2e  normwise=%.3e (2^-44=%.3e)  "
                "rel-to-r=%.3e\n",
                static_cast<long long>(n), e.rnorm_over_b, e.normwise,
                std::ldexp(1.0, -44), e.rel);
    CHECK(e.rel <= std::ldexp(1.0, -44));
    CHECK(e.rnorm_over_b < 1e-5); // really is the cancellation case
    CHECK(e.normwise <= std::ldexp(1.0, -44));
  }
}

TEST(RefineResidualBeatsF32) {
  // Same input, plain f32. Must FAIL the df64 bound -- by a wide margin -- or
  // the accuracy test above proves nothing (and fast math would pass it
  // unnoticed).
  for (int64_t n : {64, 1024}) {
    auto c = make_case(n, static_cast<uint32_t>(11 + n));
    auto f = run_residual(c, false);
    auto g = run_residual(c, true);
    std::printf(
        "  N=%-5lld  f32 normwise=%.3e rel-to-r=%.3e | df64 normwise=%.3e\n",
        static_cast<long long>(n), f.normwise, f.rel, g.normwise);
    CHECK(f.rel > 1e-6);
    CHECK(f.normwise > 1e3 * std::ldexp(1.0, -44));
    CHECK(f.normwise > 1e3 * g.normwise);
  }
}

TEST(RefineResidualRagged) {
  // n not a multiple of the 256-thread row group: partial strides and n < 256.
  for (int64_t n : {1, 3, 255, 257, 511, 1000}) {
    auto c = make_case(n, static_cast<uint32_t>(900 + n));
    auto e = run_residual(c, true);
    CHECK(e.normwise <= std::ldexp(1.0, -44));
  }
}

// ============================================================================
// refinement driver (and the reproducible-residual integration)
// ============================================================================
//
// Problems are A = Q diag(σ) Qᵀ with σ log-spaced from 1 to 1/cond and Q from a
// modified Gram-Schmidt QR of a Gaussian matrix (the T2 oracle's construction),
// made exactly symmetric. b = A x_true rounded once from a double-double
// product. The f64 reference is a plain double-precision Cholesky solve (LAPACK
// dposv's algorithm), so "within a small factor of f64" is measured on the same
// b.

namespace {

struct SpdProblem {
  int64_t n;
  std::vector<double> A, b, xt;
};

SpdProblem spd_with_cond(int64_t n, double cond, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> g(0.0, 1.0);
  const size_t un = static_cast<size_t>(n);
  std::vector<double> Q(un *
                        un); // columns orthonormalised in place (column-major)
  for (auto &v : Q)
    v = g(rng);
  for (int64_t j = 0; j < n; ++j) {
    double *qj = &Q[static_cast<size_t>(j) * un];
    for (int pass = 0; pass < 2; ++pass) // re-orthogonalise once
      for (int64_t k = 0; k < j; ++k) {
        const double *qk = &Q[static_cast<size_t>(k) * un];
        double dot = 0.0;
        for (int64_t i = 0; i < n; ++i)
          dot += qk[i] * qj[i];
        for (int64_t i = 0; i < n; ++i)
          qj[i] -= dot * qk[i];
      }
    double nrm = 0.0;
    for (int64_t i = 0; i < n; ++i)
      nrm += qj[i] * qj[i];
    nrm = std::sqrt(nrm);
    for (int64_t i = 0; i < n; ++i)
      qj[i] /= nrm;
  }
  std::vector<double> sig(un);
  for (int64_t k = 0; k < n; ++k)
    sig[static_cast<size_t>(k)] =
        n == 1 ? 1.0
               : std::pow(cond,
                          -static_cast<double>(k) / static_cast<double>(n - 1));
  SpdProblem p;
  p.n = n;
  p.A.assign(un * un, 0.0);
  for (int64_t i = 0; i < n; ++i)
    for (int64_t j = 0; j <= i; ++j) {
      double s = 0.0;
      for (int64_t k = 0; k < n; ++k)
        s += Q[static_cast<size_t>(k) * un + static_cast<size_t>(i)] *
             sig[static_cast<size_t>(k)] *
             Q[static_cast<size_t>(k) * un + static_cast<size_t>(j)];
      p.A[static_cast<size_t>(i * n + j)] =
          p.A[static_cast<size_t>(j * n + i)] = s;
    }
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  p.xt.resize(un);
  for (auto &v : p.xt)
    v = u(rng);
  p.b.resize(un);
  for (int64_t i = 0; i < n; ++i) {
    DD s;
    for (int64_t j = 0; j < n; ++j) {
      const double a = p.A[static_cast<size_t>(i * n + j)],
                   x = p.xt[static_cast<size_t>(j)];
      const double pr = a * x;
      dd_add(s, pr);
      dd_add(s, std::fma(a, x, -pr));
    }
    p.b[static_cast<size_t>(i)] = s.hi + s.lo;
  }
  return p;
}

// Plain f64 Cholesky solve: the LAPACK-f64 reference. Returns false if not SPD.
bool chol_solve_f64(const std::vector<double> &A, const std::vector<double> &b,
                    std::vector<double> &x, int64_t n) {
  std::vector<double> L(A);
  for (int64_t j = 0; j < n; ++j) {
    double d = L[static_cast<size_t>(j * n + j)];
    for (int64_t k = 0; k < j; ++k)
      d -=
          L[static_cast<size_t>(j * n + k)] * L[static_cast<size_t>(j * n + k)];
    if (!(d > 0.0))
      return false;
    d = std::sqrt(d);
    L[static_cast<size_t>(j * n + j)] = d;
    for (int64_t i = j + 1; i < n; ++i) {
      double s = L[static_cast<size_t>(i * n + j)];
      for (int64_t k = 0; k < j; ++k)
        s -= L[static_cast<size_t>(i * n + k)] *
             L[static_cast<size_t>(j * n + k)];
      L[static_cast<size_t>(i * n + j)] = s / d;
    }
  }
  x = b;
  for (int64_t i = 0; i < n; ++i) {
    double s = x[static_cast<size_t>(i)];
    for (int64_t k = 0; k < i; ++k)
      s -= L[static_cast<size_t>(i * n + k)] * x[static_cast<size_t>(k)];
    x[static_cast<size_t>(i)] = s / L[static_cast<size_t>(i * n + i)];
  }
  for (int64_t i = n - 1; i >= 0; --i) {
    double s = x[static_cast<size_t>(i)];
    for (int64_t k = i + 1; k < n; ++k)
      s -= L[static_cast<size_t>(k * n + i)] * x[static_cast<size_t>(k)];
    x[static_cast<size_t>(i)] = s / L[static_cast<size_t>(i * n + i)];
  }
  return true;
}

double fwd_err(const std::vector<double> &x, const std::vector<double> &xt) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < x.size(); ++i) {
    num = std::max(num, std::fabs(x[i] - xt[i]));
    den = std::max(den, std::fabs(xt[i]));
  }
  return std::isfinite(num) ? num / den : INFINITY;
}

// Independent of the driver's own check: plain long accumulation in
// double-double.
double bwd_err(const SpdProblem &p, const std::vector<double> &x) {
  const int64_t n = p.n;
  double rn = 0.0, an = 0.0, xn = 0.0, bn = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    DD s;
    s.hi = p.b[static_cast<size_t>(i)];
    double row = 0.0;
    for (int64_t j = 0; j < n; ++j) {
      const double a = p.A[static_cast<size_t>(i * n + j)],
                   v = x[static_cast<size_t>(j)];
      const double pr = a * v;
      dd_add(s, -pr);
      dd_add(s, -std::fma(a, v, -pr));
      row += std::fabs(a);
    }
    rn = std::max(rn, std::fabs(s.hi + s.lo));
    an = std::max(an, row);
    xn = std::max(xn, std::fabs(x[static_cast<size_t>(i)]));
    bn = std::max(bn, std::fabs(p.b[static_cast<size_t>(i)]));
  }
  return rn / (an * xn + bn);
}

struct SolveOut {
  int rc;
  RefineInfo info;
  std::vector<double> x;
};

SolveOut solve(const SpdProblem &p, RefineOptions opt = RefineOptions()) {
  SolveOut o;
  o.x.assign(static_cast<size_t>(p.n), 0.0);
  o.rc =
      refine_solve_spd(p.A.data(), p.b.data(), o.x.data(), p.n, &o.info, opt);
  return o;
}

RefineOptions repro_opts(int groups = 0, int tg = 0) {
  RefineOptions o;
  o.reproducible = true;
  o.groups = groups;
  o.tg = tg;
  return o;
}

template <class F> bool throws_invalid(F &&f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return true;
  }
  return false;
}

} // namespace

TEST(RefineSolveConvergesWellConditioned) {
  auto p = spd_with_cond(256, 1e2, 42);
  for (bool repro : {false, true}) {
    RefineOptions opt;
    opt.reproducible = repro;
    auto o = solve(p, opt);
    const double fe = fwd_err(o.x, p.xt), be = bwd_err(p, o.x);
    std::printf("  repro=%d iters=%d stop=%d fwd=%.3e bwd=%.3e (driver %.3e) "
                "factor=%.2f ms\n",
                static_cast<int>(repro), o.info.iters,
                static_cast<int>(o.info.stop), fe, be, o.info.bwd_err,
                o.info.factor_ms);
    CHECK(o.rc == 0);
    CHECK(o.info.converged);
    CHECK(o.info.iters >= 1 && o.info.iters <= 4);
    CHECK(fe <= 1e-12);
    CHECK(be <= 1e-13);
    CHECK(o.info.bwd_err <= 1e-13);
    CHECK(std::fabs(o.info.bwd_err - be) <=
          1e-16); // driver check agrees with ours
    CHECK(o.info.factor_ms > 0.0);
  }
}

TEST(RefineSolveCondSweep) {
  // cond up to 1e6 must converge with bwd <= 1e-13 and fwd within the specified
  // bound max(10 * f64 Cholesky, 64 * cond * 2^-48), for both residual kernels.
  for (int64_t n : {32, 256, 1024}) {
    for (double cond : {1e1, 1e2, 1e3, 1e4, 1e5, 1e6}) {
      if (n == 1024 && cond != 1e2 && cond != 1e6)
        continue; // keep the O(n^3) setup cheap
      for (uint32_t seed : {1u, 2u}) {
        auto p =
            spd_with_cond(n, cond, seed * 1000u + static_cast<uint32_t>(n));
        std::vector<double> xr;
        CHECK(chol_solve_f64(p.A, p.b, xr, n));
        const double fe_ref = fwd_err(xr, p.xt);
        const double bound =
            std::max(10.0 * fe_ref, 64.0 * cond * std::ldexp(1.0, -48));
        for (bool repro : {false, true}) {
          RefineOptions opt;
          opt.reproducible = repro;
          auto o = solve(p, opt);
          const double fe = fwd_err(o.x, p.xt), be = bwd_err(p, o.x);
          std::printf("  n=%-4lld cond=%.0e seed=%u repro=%d rc=%d conv=%d "
                      "iters=%d stop=%d "
                      "fwd=%.2e (f64 %.2e, bound %.2e) bwd=%.2e\n",
                      static_cast<long long>(n), cond, seed,
                      static_cast<int>(repro), o.rc,
                      static_cast<int>(o.info.converged), o.info.iters,
                      static_cast<int>(o.info.stop), fe, fe_ref, bound, be);
          CHECK(o.rc == 0);
          CHECK(o.info.converged);
          CHECK(be <= 1e-13);
          CHECK(fe <= bound);
          CHECK(o.info.iters <= 10);
        }
      }
    }
  }
}

TEST(RefineSolveBeatsPlainF32) {
  // max_iter = 0 is the plain f32 factor-and-solve. It must be FAR worse, or
  // the refinement tests above would pass on a solver that never refines.
  auto p = spd_with_cond(256, 1e4, 77);
  RefineOptions plain;
  plain.max_iter = 0;
  auto f = solve(p, plain);
  auto r = solve(p);
  const double fe_f = fwd_err(f.x, p.xt), fe_r = fwd_err(r.x, p.xt);
  std::printf(
      "  plain f32: fwd=%.3e bwd=%.3e | refined: fwd=%.3e bwd=%.3e iters=%d\n",
      fe_f, f.info.bwd_err, fe_r, r.info.bwd_err, r.info.iters);
  CHECK(f.rc == 0 && r.rc == 0);
  CHECK(f.info.iters == 0 && !f.info.converged &&
        f.info.stop == RefineStop::kPlainF32);
  CHECK(f.info.bwd_err > 1e-9); // plain f32 really is f32-accurate only
  CHECK(fe_r <= 1e-6 * fe_f);
  CHECK(r.info.converged);
}

TEST(RefineSolveReportsNonSPD) {
  // Indefinite: eigenvalues of [[1,2],[2,1]] are 3 and -1, padded with
  // identity.
  const int64_t n = 8;
  SpdProblem p;
  p.n = n;
  p.A.assign(static_cast<size_t>(n * n), 0.0);
  for (int64_t i = 0; i < n; ++i)
    p.A[static_cast<size_t>(i * n + i)] = 1.0;
  p.A[1] = p.A[static_cast<size_t>(n)] = 2.0;
  p.b.assign(static_cast<size_t>(n), 1.0);
  auto o = solve(p);
  CHECK(o.rc == 4);
  CHECK(o.info.chol_info > 0);
  CHECK(!o.info.converged);
  CHECK(o.info.iters == 0);
  for (double v : o.x)
    CHECK(std::isnan(v));
}

TEST(RefineSolveReportsNonConvergence) {
  // cond 1e10 is far beyond f32 refinement's reach (cond * u_f32 >> 1).
  // Whatever happens -- Cholesky failure or a non-contracting iteration -- the
  // driver must never report converged. max_iter must still bound the work.
  for (double cond : {1e8, 1e10, 1e12}) {
    for (uint32_t seed : {5u, 6u}) {
      auto p = spd_with_cond(128, cond, seed);
      for (bool repro : {false, true}) {
        RefineOptions opt;
        opt.reproducible = repro;
        auto o = solve(p, opt);
        std::vector<double> xr;
        chol_solve_f64(p.A, p.b, xr, p.n);
        const double fe = fwd_err(o.x, p.xt), fe_ref = fwd_err(xr, p.xt);
        std::printf("  cond=%.0e seed=%u repro=%d rc=%d chol=%d conv=%d "
                    "iters=%d stop=%d "
                    "fwd=%.2e (f64 %.2e) bwd=%.2e\n",
                    cond, seed, static_cast<int>(repro), o.rc, o.info.chol_info,
                    static_cast<int>(o.info.converged), o.info.iters,
                    static_cast<int>(o.info.stop), fe, fe_ref, o.info.bwd_err);
        CHECK(o.rc == 0 || o.rc == 4);
        CHECK(o.info.iters <= opt.max_iter);
        if (cond >= 1e10)
          CHECK(!o.info.converged);
        // Never silently wrong: a converged claim must meet the accuracy bound.
        if (o.info.converged)
          CHECK(fe <= std::max(10.0 * fe_ref,
                               64.0 * cond * std::ldexp(1.0, -48)) &&
                o.info.bwd_err <= 1e-13);
      }
    }
  }
}

TEST(RefineSolveRespectsMaxIter) {
  auto p = spd_with_cond(128, 1e5, 9);
  RefineOptions one;
  one.max_iter = 1;
  auto o = solve(p, one);
  std::printf("  max_iter=1: iters=%d conv=%d bwd=%.3e\n", o.info.iters,
              static_cast<int>(o.info.converged), o.info.bwd_err);
  CHECK(o.rc == 0);
  CHECK(o.info.iters <= 1);
  CHECK(!o.info.converged); // one correction cannot reach 2^-44 at cond 1e5
  CHECK(o.info.bwd_err > kRefineBwdTol);
}

TEST(RefineSolveNaN) {
  auto p = spd_with_cond(16, 10.0, 3);
  std::vector<double> x(16, 0.0);
  auto A = p.A, b = p.b;
  A[5] = NAN;
  CHECK(throws_invalid(
      [&] { refine_solve_spd(A.data(), p.b.data(), x.data(), 16, nullptr); }));
  b[3] = INFINITY;
  CHECK(throws_invalid(
      [&] { refine_solve_spd(p.A.data(), b.data(), x.data(), 16, nullptr); }));
}

TEST(RefineSolveRejectsInvalid) {
  auto p = spd_with_cond(4, 10.0, 3);
  std::vector<double> x(4, 0.0);
  RefineOptions o;
  CHECK(throws_invalid([&] {
    refine_solve_spd(p.A.data(), p.b.data(), x.data(), -1, nullptr);
  }));
  CHECK(throws_invalid(
      [&] { refine_solve_spd(nullptr, p.b.data(), x.data(), 4, nullptr); }));
  CHECK(throws_invalid(
      [&] { refine_solve_spd(p.A.data(), p.b.data(), nullptr, 4, nullptr); }));
  o.max_iter = -1;
  CHECK(throws_invalid([&] {
    refine_solve_spd(p.A.data(), p.b.data(), x.data(), 4, nullptr, o);
  }));
  o.max_iter = kRefineMaxIterLimit + 1;
  CHECK(throws_invalid([&] {
    refine_solve_spd(p.A.data(), p.b.data(), x.data(), 4, nullptr, o);
  }));
  o = repro_opts(0, 2048);
  CHECK(throws_invalid([&] {
    refine_solve_spd(p.A.data(), p.b.data(), x.data(), 4, nullptr, o);
  }));
  // Outside f32's exponent range: the caller must pre-scale.
  auto A = p.A;
  A[0] = 1e39;
  CHECK(throws_invalid(
      [&] { refine_solve_spd(A.data(), p.b.data(), x.data(), 4, nullptr); }));
  auto b = p.b;
  b[0] = -1e300;
  CHECK(throws_invalid(
      [&] { refine_solve_spd(p.A.data(), b.data(), x.data(), 4, nullptr); }));
}

TEST(RefineSolveTrivialSizes) {
  RefineInfo info;
  CHECK(refine_solve_spd(nullptr, nullptr, nullptr, 0, &info) == 0);
  CHECK(info.iters == 0);
  const double A = 3.0, b = 1.0;
  double x = 0.0;
  CHECK(refine_solve_spd(&A, &b, &x, 1, &info) == 0);
  CHECK(info.converged);
  CHECK(std::fabs(x - 1.0 / 3.0) <= 1e-15);
  // Identity: x = b to the bit after one correction.
  SpdProblem p;
  p.n = 33;
  p.A.assign(33 * 33, 0.0);
  for (int i = 0; i < 33; ++i)
    p.A[static_cast<size_t>(i * 33 + i)] = 1.0;
  std::mt19937 rng(4);
  std::uniform_real_distribution<double> u(-1, 1);
  p.b.resize(33);
  for (auto &v : p.b)
    v = u(rng);
  auto o = solve(p);
  CHECK(o.rc == 0 && o.info.converged &&
        o.info.bwd_err <= std::ldexp(1.0, -48));
}

TEST(RefineSolvePowerOfTwoScaled) {
  // A, b scaled by 2^±60 (inside f32 range): the residual is ~1e-33 at 2^-60,
  // below f32's normal range, so the correction solve must rescale it exactly.
  auto p = spd_with_cond(128, 1e4, 21);
  for (int e : {-60, 60}) {
    SpdProblem q = p;
    for (auto &v : q.A)
      v = std::ldexp(v, e);
    for (auto &v : q.b)
      v = std::ldexp(v, e);
    for (bool repro : {false, true}) {
      RefineOptions opt;
      opt.reproducible = repro;
      auto o = solve(q, opt);
      const double fe = fwd_err(o.x, p.xt);
      std::printf("  2^%d repro=%d conv=%d iters=%d fwd=%.2e bwd=%.2e\n", e,
                  static_cast<int>(repro), static_cast<int>(o.info.converged),
                  o.info.iters, fe, o.info.bwd_err);
      CHECK(o.rc == 0 && o.info.converged);
      CHECK(bwd_err(q, o.x) <= 1e-13);
      CHECK(fe <= 64.0 * 1e4 * std::ldexp(1.0, -48));
    }
  }
}

TEST(RefineSolveReproducibleLaunchInvariant) {
  // with the reproducible residual every iteration is bitwise independent of
  // the residual's launch shape, so the whole solve is.
  for (int64_t n : {65, 300}) {
    auto p = spd_with_cond(n, 1e5, static_cast<uint32_t>(31 + n));
    auto ref = solve(p, repro_opts());
    CHECK(ref.rc == 0 && ref.info.converged);
    const std::pair<int, int> shapes[] = {{1, 32},   {7, 64},     {64, 256},
                                          {1, 1024}, {4096, 128}, {3, 1}};
    for (auto [g, t] : shapes) {
      auto o = solve(p, repro_opts(g, t));
      CHECK(o.rc == 0);
      CHECK(o.info.iters == ref.info.iters);
      CHECK(o.info.converged == ref.info.converged);
      CHECK(std::memcmp(o.x.data(), ref.x.data(),
                        o.x.size() * sizeof(double)) == 0);
    }
    // Run-to-run as well.
    auto again = solve(p, repro_opts());
    CHECK(std::memcmp(again.x.data(), ref.x.data(),
                      ref.x.size() * sizeof(double)) == 0);
    std::printf(
        "  n=%lld iters=%d bwd=%.3e: bitwise identical over 6 launch shapes\n",
        static_cast<long long>(n), ref.info.iters, ref.info.bwd_err);
  }
}

TEST(RefineSolveFactorOkButNoConvergence) {
  // The Cholesky succeeds, but the iteration cannot converge: the lower
  // triangle (what the factor sees) is SPD, while the upper triangle (what the
  // residual sees) carries a large extra term. I - (L Lᵀ)⁻¹ A then has norm >>
  // 1, so the steps grow and the driver must stop and report converged = false
  // -- not return a "solution".
  auto p = spd_with_cond(64, 10.0, 8);
  std::mt19937 rng(8);
  std::uniform_real_distribution<double> u(0.5, 1.5);
  for (int64_t i = 0; i < 64; ++i)
    for (int64_t j = i + 1; j < 64; ++j)
      p.A[static_cast<size_t>(i * 64 + j)] += 5.0 * u(rng);
  for (bool repro : {false, true}) {
    RefineOptions opt;
    opt.reproducible = repro;
    auto o = solve(p, opt);
    std::printf("  repro=%d rc=%d chol=%d conv=%d iters=%d stop=%d bwd=%.2e\n",
                static_cast<int>(repro), o.rc, o.info.chol_info,
                static_cast<int>(o.info.converged), o.info.iters,
                static_cast<int>(o.info.stop), o.info.bwd_err);
    CHECK(o.rc == 0);
    CHECK(o.info.chol_info == 0);
    CHECK(!o.info.converged);
    CHECK(o.info.stop == RefineStop::kStagnated ||
          o.info.stop == RefineStop::kNonFinite);
    CHECK(o.info.bwd_err > kRefineBwdTol);
    for (double v : o.x)
      CHECK(std::isfinite(v)); // best iterate, not garbage
  }
}

TEST(RefineSolveBorderlineCondNeverFalse) {
  // Between "converges" (<= 1e6) and "Cholesky fails" (>= 1e8 here) the f32
  // factor exists but the contraction cond * u_f32 approaches 1. Any outcome is
  // allowed except a converged claim that misses the accuracy bound.
  int factored = 0;
  for (double cond : {3e6, 1e7, 3e7}) {
    for (uint32_t seed : {11u, 12u}) {
      auto p = spd_with_cond(128, cond, seed);
      std::vector<double> xr;
      CHECK(chol_solve_f64(p.A, p.b, xr, p.n));
      const double fe_ref = fwd_err(xr, p.xt);
      for (bool repro : {false, true}) {
        RefineOptions opt;
        opt.reproducible = repro;
        auto o = solve(p, opt);
        const double fe = fwd_err(o.x, p.xt);
        std::printf("  cond=%.0e seed=%u repro=%d rc=%d conv=%d iters=%d "
                    "stop=%d fwd=%.2e "
                    "(f64 %.2e) bwd=%.2e\n",
                    cond, seed, static_cast<int>(repro), o.rc,
                    static_cast<int>(o.info.converged), o.info.iters,
                    static_cast<int>(o.info.stop), fe, fe_ref, o.info.bwd_err);
        CHECK(o.rc == 0 || o.rc == 4);
        if (o.rc == 0)
          ++factored;
        if (o.info.converged) {
          CHECK(o.info.bwd_err <= 1e-13);
          CHECK(fe <=
                std::max(10.0 * fe_ref, 64.0 * cond * std::ldexp(1.0, -48)));
        }
      }
    }
  }
  CHECK(factored > 0); // the iteration path was actually exercised
}
