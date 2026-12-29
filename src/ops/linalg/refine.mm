#include "metalsci/ops/refine.h"

#include "metalsci/cpu/repro_cpu.h"
#include "metalsci/metal/dtype.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/cholesky.h"
#include "metalsci/ops/repro.h"
#include "metalsci/runtime/dispatcher.h"

#include "kernels_df64.h"   // generated: metalsci::kernels::df64_msl
#include "kernels_refine.h" // generated: metalsci::kernels::refine_msl

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace metalsci {
namespace {
struct RefDims {
  uint32_t n;
};
constexpr int64_t kRefineTG =
    256; // must match REFINE_TG in kernels/linalg/refine.metal

thread_local const void *g_last_L = nullptr;
thread_local const void *g_last_x = nullptr;
} // namespace

void register_refine_kernels(KernelLibrary &lib) {
  // One module: refine.metal calls two_sum/two_prod from df64.metal.
  lib.add_source("refine",
                 std::string(kernels::df64_msl) + "\n" + kernels::refine_msl);
  register_cholesky_kernels(lib);
}

// ============================================================================
// triangular solves for the correction step
// ============================================================================

void trsv_solve_f32(MetalBuffer &L, MetalBuffer &x, int64_t n) {
  if (n <= 0)
    return;
  if (n > INT32_MAX || L.dtype() != DType::F32 || x.dtype() != DType::F32 ||
      L.num_elements() < n * n || x.num_elements() < n || &L == &x)
    throw std::invalid_argument(
        "trsv_solve_f32: invalid dimension or factor/vector buffer");
  const float *l = static_cast<const float *>(L.contents());
  float *v = static_cast<float *>(x.contents());
  g_last_L = l;
  g_last_x = v;
  // L y = r, then Lᵀ x = y. Row-major lower; the transposed solve reads the
  // same triangle, so the strict upper triangle (zeroed by cholesky_f32) is
  // never touched.
  cblas_strsv(CblasRowMajor, CblasLower, CblasNoTrans, CblasNonUnit,
              static_cast<int>(n), l, static_cast<int>(n), v, 1);
  cblas_strsv(CblasRowMajor, CblasLower, CblasTrans, CblasNonUnit,
              static_cast<int>(n), l, static_cast<int>(n), v, 1);
}

void trsv_last_blas_ptrs(const void **L, const void **x) {
  if (L)
    *L = g_last_L;
  if (x)
    *x = g_last_x;
}

// ============================================================================
// df64 residual
// ============================================================================

void refine_residual(KernelLibrary &lib, Dispatcher &disp, MetalBuffer &A_hi,
                     MetalBuffer &A_lo, MetalBuffer &x, MetalBuffer &b,
                     MetalBuffer &r, int64_t n, bool use_df64) {
  if (n <= 0)
    return;
  if (n > INT32_MAX || A_hi.num_elements() < n * n ||
      A_lo.num_elements() < n * n || x.num_elements() < 2 * n ||
      b.num_elements() < 2 * n || r.num_elements() < 2 * n || &r == &x ||
      &r == &A_hi || &r == &A_lo)
    throw std::invalid_argument("refine_residual: invalid dimension or buffer");
  for (auto *buf : {&A_hi, &A_lo, &x, &b, &r})
    if (buf->dtype() != DType::F32)
      throw std::invalid_argument("refine_residual: expected f32 limbs");
  RefDims d{static_cast<uint32_t>(n)};
  std::vector<MetalBuffer *> bufs = {&A_hi, &A_lo, &x, &b, &r};
  disp.dispatch_threadgroups(
      lib.pipeline(use_df64 ? "refine_residual_df64" : "refine_residual_f32"),
      bufs, n, 1, 1, kRefineTG, 1, 1, &d, sizeof(d));
}

// ============================================================================
// refinement driver (+ reproducible residual)
// ============================================================================

namespace {

double inf_norm(const std::vector<double> &v) {
  double m = 0.0;
  for (double e : v) {
    const double a = std::fabs(e);
    if (!(a <= m))
      m = a; // propagates NaN
  }
  return m;
}

// Host backward error ‖b - A x‖∞ / (‖A‖∞‖x‖∞ + ‖b‖∞) on the f64 inputs. Each
// row uses Dot2 (Ogita-Rump-Oishi: exact products via explicit fma, TwoSum
// accumulation), so the check is as accurate as twice-f64 working precision and
// independent of every GPU kernel. Rows run in parallel; the result is a max,
// so it does not depend on scheduling.
double host_bwd_err(const double *A, const double *b, const double *x,
                    int64_t n, double a_norm) {
  std::vector<double> row_res(static_cast<size_t>(n));
  double *out = row_res.data();
  const int64_t kChunk = 32;
  const size_t chunks = static_cast<size_t>((n + kChunk - 1) / kChunk);
  dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                 ^(size_t c) {
                   const int64_t r0 = static_cast<int64_t>(c) * kChunk,
                                 r1 = std::min<int64_t>(n, r0 + kChunk);
                   for (int64_t i = r0; i < r1; ++i) {
                     const double *a = A + i * n;
                     double s = b[i], c_lo = 0.0;
                     for (int64_t j = 0; j < n; ++j) {
                       const double p = -a[j] * x[j];
                       const double pe = std::fma(
                           -a[j], x[j], -p); // exact remainder of the product
                       const double t = s + p;
                       const double z = t - s;
                       c_lo += ((s - (t - z)) + (p - z)) + pe;
                       s = t;
                     }
                     out[i] = std::fabs(s + c_lo);
                   }
                 });
  double xn = 0.0, bn = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    xn = std::max(xn, std::fabs(x[i]));
    bn = std::max(bn, std::fabs(b[i]));
  }
  const double rn = inf_norm(row_res);
  const double den = a_norm * xn + bn;
  if (!std::isfinite(rn) || !std::isfinite(den))
    return std::numeric_limits<double>::infinity();
  return den > 0.0
             ? rn / den
             : (rn == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
}

// Resident state for one solve: the df64 limbs of A, the factor, b, x, r and
// the correction vector all live in shared MTLBuffers for the whole iteration.
class Solver {
public:
  Solver(const double *A, const double *b, int64_t n, const RefineOptions &opt)
      : n_(n), reproducible_(opt.reproducible), ctx_(MetalContext::instance()) {
    const int64_t nn = n * n;
    a_hi_ = ctx_.alloc({nn}, DType::F32);
    a_lo_ = ctx_.alloc({nn}, DType::F32);
    L_ = ctx_.alloc({nn}, DType::F32);
    r_ = ctx_.alloc({2 * n}, DType::F32);
    corr_ = ctx_.alloc({n}, DType::F32);
    float *ah = static_cast<float *>(a_hi_->contents());
    float *al = static_cast<float *>(a_lo_->contents());
    for (int64_t i = 0; i < nn; ++i)
      repro_split_df64(A[i], &ah[i], &al[i]); // validated
    std::memcpy(L_->contents(), ah, static_cast<size_t>(nn) * sizeof(float));
    if (opt.reproducible) {
      x_hi_ = ctx_.alloc({n}, DType::F32);
      x_lo_ = ctx_.alloc({n}, DType::F32);
      b_hi_ = ctx_.alloc({n}, DType::F32);
      b_lo_ = ctx_.alloc({n}, DType::F32);
      float *bh = static_cast<float *>(b_hi_->contents());
      float *bl = static_cast<float *>(b_lo_->contents());
      for (int64_t i = 0; i < n; ++i)
        repro_split_df64(b[i], &bh[i], &bl[i]);
      launch_.groups = opt.groups > 0 ? opt.groups : 0;
      launch_.tg = opt.tg > 0 ? opt.tg : 256;
    } else {
      x2_ = ctx_.alloc({2 * n}, DType::F32);
      b2_ = ctx_.alloc({2 * n}, DType::F32);
      float *bp = static_cast<float *>(b2_->contents());
      for (int64_t i = 0; i < n; ++i)
        repro_split_df64(b[i], &bp[2 * i], &bp[2 * i + 1]);
    }
    for (int64_t i = 0; i < n; ++i) {
      double s = 0.0;
      for (int64_t j = 0; j < n; ++j)
        s += std::fabs(A[i * n + j]);
      a_norm_ = std::max(a_norm_, s);
      b_norm_ = std::max(b_norm_, std::fabs(b[i]));
    }
  }

  double a_norm() const { return a_norm_; }

  int factor(double *ms) {
    const auto t0 = std::chrono::steady_clock::now();
    const int info = cholesky_f32(ctx_, refine_library(), *L_, n_);
    *ms = std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - t0)
              .count();
    return info;
  }

  // d = (L Lᵀ)⁻¹ r in f32 on the resident factor. r is scaled by 2^-e (exact)
  // so its largest entry is in [1, 2): f32 never sees a residual below its
  // exponent range. Returns false if the correction is not finite.
  bool correct(const std::vector<double> &r, std::vector<double> &d) {
    const double rmax = inf_norm(r);
    if (!std::isfinite(rmax))
      return false;
    if (rmax == 0.0) {
      std::fill(d.begin(), d.end(), 0.0);
      return true;
    }
    const int e = std::ilogb(rmax);
    float *c = static_cast<float *>(corr_->contents());
    for (int64_t i = 0; i < n_; ++i)
      c[i] = static_cast<float>(std::ldexp(r[static_cast<size_t>(i)], -e));
    trsv_solve_f32(*L_, *corr_, n_);
    for (int64_t i = 0; i < n_; ++i) {
      d[static_cast<size_t>(i)] = std::ldexp(static_cast<double>(c[i]), e);
      if (!std::isfinite(d[static_cast<size_t>(i)]))
        return false;
    }
    return true;
  }

  // r = b - A x on the GPU in df64 (standard or reproducible kernel). Returns
  // the normwise backward error of the df64-represented x it measured, or +inf
  // if x does not fit f32's range or the residual is not finite.
  double residual(const std::vector<double> &x, std::vector<double> &r) {
    double xn = 0.0;
    if (reproducible_) {
      float *xh = static_cast<float *>(x_hi_->contents());
      float *xl = static_cast<float *>(x_lo_->contents());
      for (int64_t i = 0; i < n_; ++i) {
        if (!std::isfinite(x[static_cast<size_t>(i)]) ||
            !repro_split_df64(x[static_cast<size_t>(i)], &xh[i], &xl[i]))
          return std::numeric_limits<double>::infinity();
        xn = std::max(xn, std::fabs(x[static_cast<size_t>(i)]));
      }
      repro_residual_df64(repro_library(), *a_hi_, a_lo_.get(), *x_hi_, *x_lo_,
                          *b_hi_, *b_lo_, *r_, n_, launch_); // blocks
    } else {
      float *xp = static_cast<float *>(x2_->contents());
      for (int64_t i = 0; i < n_; ++i) {
        if (!std::isfinite(x[static_cast<size_t>(i)]) ||
            !repro_split_df64(x[static_cast<size_t>(i)], &xp[2 * i],
                              &xp[2 * i + 1]))
          return std::numeric_limits<double>::infinity();
        xn = std::max(xn, std::fabs(x[static_cast<size_t>(i)]));
      }
      Dispatcher disp(ctx_);
      refine_residual(refine_library(), disp, *a_hi_, *a_lo_, *x2_, *b2_, *r_,
                      n_, true);
      disp.wait();
    }
    const float *rp = static_cast<const float *>(r_->contents());
    for (int64_t i = 0; i < n_; ++i)
      r[static_cast<size_t>(i)] =
          static_cast<double>(rp[2 * i]) + static_cast<double>(rp[2 * i + 1]);
    const double rn = inf_norm(r);
    const double den = a_norm_ * xn + b_norm_;
    if (!std::isfinite(rn) || !std::isfinite(den))
      return std::numeric_limits<double>::infinity();
    return den > 0.0 ? rn / den : 0.0;
  }

private:
  int64_t n_;
  bool reproducible_;
  MetalContext &ctx_;
  ReproLaunch launch_;
  double a_norm_ = 0.0, b_norm_ = 0.0;
  std::shared_ptr<MetalBuffer> a_hi_, a_lo_, L_, r_, corr_;
  std::shared_ptr<MetalBuffer> x2_, b2_;                   // interleaved df64
  std::shared_ptr<MetalBuffer> x_hi_, x_lo_, b_hi_, b_lo_; // split limbs
};

} // namespace

KernelLibrary &refine_library() {
  static KernelLibrary lib(MetalContext::instance(), register_refine_kernels);
  return lib;
}

int refine_solve_spd(const double *A, const double *b, double *x, int64_t n,
                     RefineInfo *info, const RefineOptions &opt) {
  RefineInfo local;
  RefineInfo &inf = info ? *info : local;
  inf = RefineInfo();

  // ---- validation: everything before the GPU is touched
  // ---------------------------
  if (n < 0 || n > kRefineMaxN)
    throw std::invalid_argument("refine_solve_spd: n out of range");
  if (opt.max_iter < 0 || opt.max_iter > kRefineMaxIterLimit)
    throw std::invalid_argument(
        "refine_solve_spd: max_iter out of range [0, 1000]");
  if (opt.reproducible && opt.tg > 1024)
    throw std::invalid_argument("refine_solve_spd: tg must be <= 1024");
  if (n == 0) {
    inf.converged = opt.max_iter > 0;
    inf.stop =
        opt.max_iter > 0 ? RefineStop::kSmallStep : RefineStop::kPlainF32;
    return 0;
  }
  if (!A || !b || !x)
    throw std::invalid_argument("refine_solve_spd: null pointer");
  {
    float h, l;
    for (int64_t i = 0; i < n * n; ++i)
      if (!std::isfinite(A[i]) || !repro_split_df64(A[i], &h, &l))
        throw std::invalid_argument("refine_solve_spd: A has NaN/Inf or "
                                    "exceeds f32 exponent range (pre-scale)");
    for (int64_t i = 0; i < n; ++i)
      if (!std::isfinite(b[i]) || !repro_split_df64(b[i], &h, &l))
        throw std::invalid_argument("refine_solve_spd: b has NaN/Inf or "
                                    "exceeds f32 exponent range (pre-scale)");
  }

  Solver s(A, b, n, opt);
  inf.chol_info = s.factor(&inf.factor_ms);
  if (inf.chol_info != 0) {
    std::fill(x, x + n, std::numeric_limits<double>::quiet_NaN());
    inf.bwd_err = std::numeric_limits<double>::infinity();
    return 4;
  }

  const size_t un = static_cast<size_t>(n);
  std::vector<double> xv(un), best, r(b, b + n), d(un);
  const bool finite = s.correct(r, xv); // x0: plain f32 solve
  double best_bwd = std::numeric_limits<double>::infinity();
  bool contracted = false;
  double last_rel_step = std::numeric_limits<double>::infinity();

  if (!finite) {
    inf.stop = RefineStop::kNonFinite;
  } else if (opt.max_iter == 0) {
    inf.stop = RefineStop::kPlainF32;
  } else {
    // The x0 "step" is x0 itself, so the first correction is ratio-tested
    // against it.
    double dprev = inf_norm(xv);
    bool evaluated = false; // has the CURRENT xv's residual been measured?
    inf.stop = RefineStop::kMaxIter;
    for (int k = 0; k < opt.max_iter; ++k) {
      const double bwd = s.residual(xv, r);
      evaluated = true;
      if (!std::isfinite(bwd)) {
        inf.stop = RefineStop::kNonFinite;
        break;
      }
      if (bwd < best_bwd) {
        best_bwd = bwd;
        best = xv;
      }
      if (!s.correct(r, d)) {
        inf.stop = RefineStop::kNonFinite;
        break;
      }
      const double dn = inf_norm(d), xn = inf_norm(xv);
      if (dn > kRefineRatio * dprev) {
        inf.stop = RefineStop::kStagnated;
        break;
      }
      contracted = true;
      for (size_t i = 0; i < un; ++i)
        xv[i] += d[i];
      evaluated = false;
      ++inf.iters;
      dprev = dn;
      last_rel_step = xn > 0.0 ? dn / xn : (dn == 0.0 ? 0.0 : last_rel_step);
      if (dn <= kRefineStepTol * xn) {
        inf.stop = RefineStop::kSmallStep;
        break;
      }
    }
    if (!evaluated) { // the last applied step has not been measured yet
      const double bwd = s.residual(xv, r);
      if (std::isfinite(bwd) && bwd <= best_bwd) {
        best = xv;
      } else if (!std::isfinite(bwd))
        inf.stop = RefineStop::kNonFinite;
    }
  }
  const auto &result = best.empty() ? xv : best;
  std::copy(result.begin(), result.end(), x);
  bool x_finite = true;
  for (int64_t i = 0; i < n; ++i)
    x_finite = x_finite && std::isfinite(x[i]);
  inf.bwd_err = x_finite ? host_bwd_err(A, b, x, n, s.a_norm())
                         : std::numeric_limits<double>::infinity();
  inf.converged = opt.max_iter > 0 && x_finite && contracted &&
                  inf.stop != RefineStop::kNonFinite &&
                  last_rel_step <= kRefineSettledTol &&
                  inf.bwd_err <= kRefineBwdTol;
  return 0;
}

} // namespace metalsci
