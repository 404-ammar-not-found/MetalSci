#include "metalsci/ops/refine_batch.h"

#include "metalsci/metal/dtype.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/runtime/dispatcher.h"

#include "kernels_df64.h"         // generated: metalsci::kernels::df64_msl
#include "kernels_refine.h"       // generated: metalsci::kernels::refine_msl
#include "kernels_refine_batch.h" // generated: metalsci::kernels::refine_batch_msl

#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace metalsci {
namespace {
struct RBDims {
  uint32_t batch;
  uint32_t iters;
};

void check_shape(int64_t batch, int64_t n, int iters) {
  if (n < 2 || n > kRefineBatchMaxN)
    throw std::invalid_argument("refine_batch: n must be in [2, " +
                                std::to_string(kRefineBatchMaxN) + "]");
  if (batch < 0 || batch > UINT32_MAX / (3 * n * n) || iters < 0 || iters > 64)
    throw std::invalid_argument("refine_batch: invalid batch or iters");
}

// Power-of-two exponent e with max|v| = m * 2^e, m in [0.5, 1); 0 for
// zero/non-finite so that NaN/Inf pass through unscaled and are flagged by the
// kernel.
int scale_exp(const double *v, int64_t k) {
  double m = 0.0;
  for (int64_t i = 0; i < k; ++i)
    m = std::max(m, std::fabs(v[i]));
  if (!(m > 0.0) || !std::isfinite(m))
    return 0;
  int e = 0;
  std::frexp(m, &e);
  return e;
}

// Split v into f32 limbs. Each subtraction is exact in double (the remainder of
// a rounding fits), so with three limbs v == l1 + l2 + l3 exactly while the
// limbs stay in f32's normal range.
inline void split(double v, int limbs, float *l1, float *l2, float *l3) {
  const float a = static_cast<float>(v);
  const double r1 = v - static_cast<double>(a);
  const float b = static_cast<float>(r1);
  *l1 = a;
  *l2 = b;
  *l3 = limbs >= 3 ? static_cast<float>(r1 - static_cast<double>(b)) : 0.0f;
}
} // namespace

void register_refine_batch_kernels(KernelLibrary &lib) {
  // One module: refine_batch.metal calls two_sum/two_prod (df64.metal) and
  // refine_add/refine_product (refine.metal).
  lib.add_source("refine_batch", std::string(kernels::df64_msl) + "\n" +
                                     kernels::refine_msl + "\n" +
                                     kernels::refine_batch_msl);
}

KernelLibrary &refine_batch_library() {
  static KernelLibrary lib(MetalContext::instance(),
                           register_refine_batch_kernels);
  return lib;
}

void refine_batch_f32_limbs(KernelLibrary &lib, Dispatcher &disp,
                            MetalBuffer &A, MetalBuffer &b, MetalBuffer &x,
                            MetalBuffer &pivmin, MetalBuffer &corr,
                            int64_t batch, int64_t n, int iters) {
  check_shape(batch, n, iters);
  if (batch == 0)
    return;
  for (auto *buf : {&A, &b, &x, &pivmin, &corr})
    if (buf->dtype() != DType::F32)
      throw std::invalid_argument("refine_batch: expected f32");
  if (A.num_elements() < 3 * batch * n * n ||
      b.num_elements() < 3 * batch * n || x.num_elements() < 3 * batch * n ||
      pivmin.num_elements() < batch || corr.num_elements() < batch)
    throw std::invalid_argument("refine_batch: buffer too small");
  if (&x == &A || &x == &b || &pivmin == &corr || &pivmin == &x ||
      &corr == &x || &pivmin == &A || &pivmin == &b || &corr == &A ||
      &corr == &b)
    throw std::invalid_argument("refine_batch: outputs must not alias");

  // One kernel per size so every register index is a compile-time constant.
  void *pso = lib.pipeline("refine_batch_lu_" + std::to_string(n));
  RBDims d{static_cast<uint32_t>(batch), static_cast<uint32_t>(iters)};
  std::vector<MetalBuffer *> bufs = {&A, &b, &x, &pivmin, &corr};
  disp.dispatch_1d(pso, bufs, batch, &d, sizeof(d));
}

void refine_batch_solve_f64(const double *A, const double *b, double *x,
                            float *pivmin, float *corr, int64_t batch,
                            int64_t n, int iters, int limbs) {
  check_shape(batch, n, iters);
  if (limbs != 2 && limbs != 3)
    throw std::invalid_argument("refine_batch: limbs must be 2 or 3");
  if (batch == 0)
    return;
  if (!A || !b || !x)
    throw std::invalid_argument("refine_batch: null pointer");

  MetalContext &ctx = MetalContext::instance();
  const int64_t nn = n * n;
  // Grow-only per-thread buffers. Allocating fresh ones cost more than the
  // solve: at batch 100k, n = 8 the A limbs alone are 77 MB of new pages to
  // fault in. Safe to reuse because this function waits for the GPU before
  // returning.
  thread_local std::shared_ptr<MetalBuffer> cA, cB, cX, cP, cC;
  auto fit = [&](std::shared_ptr<MetalBuffer> &buf, int64_t count) {
    if (!buf || buf->num_elements() < count)
      buf = ctx.alloc({count}, DType::F32);
    return buf;
  };
  auto dA = fit(cA, 3 * batch * n * n);
  auto dB = fit(cB, 3 * batch * n);
  auto dX = fit(cX, 3 * batch * n);
  auto dP = fit(cP, batch);
  auto dC = fit(cC, batch);

  // Shared (unified) memory: split straight into the buffers, no staging copy.
  float *a = static_cast<float *>(dA->contents());
  float *v = static_cast<float *>(dB->contents());
  const int64_t ap = batch * nn, vp = batch * n;
  std::vector<int> shift(static_cast<size_t>(batch)); // x = x' * 2^shift
  // Per-system work is independent; split it across cores (GCD). Multiplying by
  // an exact power of two equals ldexp while the result stays normal, which
  // scaling max|.| into [0.5, 1) guarantees for everything but negligible tiny
  // entries.
  const int64_t chunk = 1024;
  int *sh =
      shift.data(); // blocks copy captured C++ objects; capture the pointer
  dispatch_apply(static_cast<size_t>((batch + chunk - 1) / chunk),
                 dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                 ^(size_t c) {
                   const int64_t s0 = static_cast<int64_t>(c) * chunk,
                                 s1 = std::min(batch, s0 + chunk);
                   for (int64_t s = s0; s < s1; ++s) {
                     const double *As = A + s * nn;
                     const double *bs = b + s * n;
                     const int ea = scale_exp(As, nn), eb = scale_exp(bs, n);
                     sh[s] = eb - ea;
                     // If the maximum is subnormal, 2^-e can itself overflow
                     // binary64. Apply the exponent directly in that rare case,
                     // including to zeros.
                     const double sa = ea < -1023 ? 0.0 : std::ldexp(1.0, -ea);
                     const double sb = eb < -1023 ? 0.0 : std::ldexp(1.0, -eb);
                     for (int64_t i = 0; i < nn; ++i) {
                       const int64_t o = s * nn + i;
                       split(sa ? As[i] * sa : std::ldexp(As[i], -ea), limbs,
                             a + o, a + ap + o, a + 2 * ap + o);
                     }
                     for (int64_t i = 0; i < n; ++i) {
                       const int64_t o = s * n + i;
                       split(sb ? bs[i] * sb : std::ldexp(bs[i], -eb), limbs,
                             v + o, v + vp + o, v + 2 * vp + o);
                     }
                   }
                 });

  Dispatcher disp(ctx);
  refine_batch_f32_limbs(refine_batch_library(), disp, *dA, *dB, *dX, *dP, *dC,
                         batch, n, iters);
  disp.wait();

  const float *xo = static_cast<const float *>(dX->contents());
  dispatch_apply(static_cast<size_t>((batch + chunk - 1) / chunk),
                 dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                 ^(size_t c) {
                   const int64_t s0 = static_cast<int64_t>(c) * chunk,
                                 s1 = std::min(batch, s0 + chunk);
                   for (int64_t s = s0; s < s1; ++s) {
                     const int e = sh[s];
                     // 2^e is a normal double for |e| <= 1000, and then x * 2^e
                     // rounds exactly like ldexp(x, e); larger shifts (extreme
                     // input scalings) take the ldexp path.
                     const bool mul = e >= -1000 && e <= 1000;
                     const double f = mul ? std::ldexp(1.0, e) : 1.0;
                     for (int64_t i = 0; i < n; ++i) {
                       const int64_t o = s * n + i;
                       // x1 + x2 is exact in double (<= 48 significant bits);
                       // one rounding for x3.
                       const double v2 = (static_cast<double>(xo[o]) +
                                          static_cast<double>(xo[vp + o])) +
                                         static_cast<double>(xo[2 * vp + o]);
                       x[o] = mul ? v2 * f : std::ldexp(v2, e);
                     }
                   }
                 });
  if (pivmin)
    std::copy_n(static_cast<const float *>(dP->contents()), batch, pivmin);
  if (corr)
    std::copy_n(static_cast<const float *>(dC->contents()), batch, corr);
}

} // namespace metalsci
