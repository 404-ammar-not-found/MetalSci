#include "metalsci/ops/resident_solve.h"
#include "../../graph/encoder.h"
#include "kernels_pivoted.h"
#include "kernels_rectangular.h"
#include "kernels_schur.h"
#include "kernels_small_factors.h"
#include "metalsci/core/contracts.h"
#include "metalsci/core/workspace.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/elementwise.h"
#include "metalsci/ops/refine.h"
#include <cmath>
#include <stdexcept>

namespace metalsci {
using namespace graph;
// Every factorisation checks its numerical status only after the GPU completes.
static void run_factor(void *pipeline, std::vector<MetalBuffer *> buffers,
                       int64_t batch, const void *args, size_t bytes) {
  Dispatcher disp(MetalContext::instance());
  if (disp.status_1d(pipeline, std::move(buffers), batch, args, bytes))
    throw std::domain_error("nonfinite or unconverged factorisation");
}

void pivoted_lu(int n, const Storage &input, const Storage &packed,
                const Storage &permutation, const Storage &inverse, int panel) {
  const auto size = buffer(input).num_elements();
  if (n < 1 || n > 512 || size < 1 || size > UINT32_MAX ||
      size % (int64_t(n) * n) || panel < 1 || panel > 32 ||
      buffer(packed).num_elements() != size || input == packed ||
      !permutation || permutation->dtype() != DType::I32 ||
      permutation->num_elements() != size / n ||
      (inverse && (buffer(inverse).num_elements() != size ||
                   inverse == packed || inverse == input)))
    throw std::invalid_argument("LU operands");
  const auto batch = size / (int64_t(n) * n);
  auto &ctx = MetalContext::instance();
  static KernelLibrary lib(ctx, "pivoted", kernels::pivoted_msl);
  uint32_t zero = 0;
  auto bad = ctx.from_host(&zero, {1}, DType::I32);
  Dispatcher d(ctx);
  d.batch([&] {
    for (int start = 0; start < n; start += panel) {
      int end = std::min(n, start + panel), width = n - end;
      uint32_t args[] = {uint32_t(n), uint32_t(start), uint32_t(end), 0};
      d.dispatch_1d(lib.pipeline("lu_panel"),
                    {input.get(), packed.get(), permutation.get(), bad.get()},
                    batch, args, sizeof(args));
      if (width) {
        d.dispatch_1d(lib.pipeline("lu_upper"), {packed.get()}, batch * width,
                      args, sizeof(args));
        d.dispatch_1d(lib.pipeline("lu_update"), {packed.get()},
                      batch * width * width, args, sizeof(args));
      }
    }
    d.dispatch_1d(lib.pipeline("lu_check"), {packed.get(), bad.get()}, size);
    if (inverse)
      d.dispatch_1d(lib.pipeline("lu_inverse"),
                    {packed.get(), permutation.get(), inverse.get(), bad.get()},
                    batch * n, &n, sizeof(n));
  });
  if (*static_cast<uint32_t *>(bad->contents()))
    throw std::domain_error("singular or nonfinite LU");
}

void factor_dense(FactorKind kind, int m, int n, float cutoff, const Storage &a,
                  const Storage &rhs, const Storage &x, const Storage &y,
                  const Storage &z) {
  auto size = buffer(a).num_elements();
  if (n < 1 || m < n || m > 32 || n > 16 || size < 1 || size > UINT32_MAX ||
      size % (int64_t(m) * n) || !std::isfinite(cutoff) || cutoff < 0 ||
      cutoff > 1)
    throw std::invalid_argument("factor dimensions");
  auto batch = size / (int64_t(m) * n);
  const bool wide =
      kind == FactorKind::WideSVD || kind == FactorKind::WideLeastSquares;
  const bool solve =
      kind == FactorKind::LeastSquares || kind == FactorKind::WideLeastSquares;
  const bool svd = kind == FactorKind::SVD || kind == FactorKind::WideSVD;
  const bool schur = kind == FactorKind::Schur;
  const bool eig = kind == FactorKind::EigenPair || schur;
  const int64_t rows = wide ? n : m, cols = wide ? m : n;
  auto nrhs = solve ? buffer(rhs).num_elements() / (batch * rows) : 1;
  if ((!eig && !solve && !svd && kind != FactorKind::QR) ||
      (eig && (n != m || (schur ? n > 16 : n != 2) || size > UINT32_MAX / 2)) ||
      (solve ? (nrhs < 1 || nrhs > UINT32_MAX / batch / m ||
                buffer(rhs).num_elements() != batch * rows * nrhs)
             : bool(rhs)) ||
      buffer(x).num_elements() != (solve ? batch * cols * nrhs
                                   : eig ? 2 * batch * n
                                         : size) ||
      (solve ? bool(y)
             : buffer(y).num_elements() != (eig   ? 2 * size
                                            : svd ? batch * n
                                                  : batch * n * n)) ||
      (svd ? buffer(z).num_elements() != batch * n * n : bool(z)) || x == a ||
      x == rhs || (y && (y == a || y == x || y == rhs)) ||
      (z && (z == a || z == x || z == y || z == rhs)))
    throw std::invalid_argument("factor operands");
  if (schur) {
    static KernelLibrary qr(MetalContext::instance(), "schur",
                            kernels::schur_msl);
    return run_factor(qr.pipeline("general_schur"), {a.get(), x.get(), y.get()},
                      batch, &n, sizeof(n));
  }
  static KernelLibrary lib(MetalContext::instance(), "rectangular",
                           kernels::rectangular_msl);
  if (eig)
    return run_factor(lib.pipeline("general_pair"), {a.get(), x.get(), y.get()},
                      batch, nullptr, 0);
  struct {
    uint32_t m, n, mode;
    float cutoff;
    uint32_t nrhs, wide;
  } args{uint32_t(m), uint32_t(n),    solve ? 2u : uint32_t(svd),
         cutoff,      uint32_t(nrhs), uint32_t(wide)};
  run_factor(lib.pipeline(m > 16 ? "tall_factor" : "rectangular"),
             {a.get(), rhs ? rhs.get() : a.get(), x.get(),
              y ? y.get() : x.get(), z ? z.get() : x.get()},
             batch, &args, sizeof(args));
}

void small_factors(bool symmetric, int n, const Storage &a,
                   const Storage &first, const Storage &second) {
  auto size = buffer(a).num_elements();
  if (n < 2 || n > 8 || size < 1 || size > UINT32_MAX ||
      size % (int64_t(n) * n) || a == first || a == second || first == second ||
      buffer(first).num_elements() != (symmetric ? size / n : size) ||
      buffer(second).num_elements() != size)
    throw std::invalid_argument("small factor dimensions");
  auto &ctx = MetalContext::instance();
  static KernelLibrary lib(ctx, "small_factors", kernels::small_factors_msl);
  run_factor(lib.pipeline(symmetric ? "tiny_eigh" : "tiny_qr"),
             {a.get(), first.get(), second.get()}, size / (int64_t(n) * n), &n,
             sizeof(n));
}

static void encode_residual(Dispatcher &disp, bool parallel, const Storage &a,
                            const Storage &x, const Storage &b,
                            const Storage &out) {
  auto n = buffer(x).num_elements();
  if (n < 1 || n > 65535 || n * n != buffer(a).num_elements() ||
      n != buffer(b).num_elements() || n != buffer(out).num_elements())
    throw std::invalid_argument("residual capacity");
  uint32_t width = n;
  if (parallel)
    disp.dispatch_threadgroups(
        refine_library().pipeline("parallel_residual"),
        {&buffer(a), &buffer(x), &buffer(b), &buffer(out)}, n, 1, 1, 256, 1, 1,
        &width, sizeof(width));
  else
    disp.dispatch_1d(refine_library().pipeline("resident_residual"),
                     {&buffer(a), &buffer(x), &buffer(b), &buffer(out)}, n,
                     &width, sizeof(width));
}

void resident_residual(bool parallel, const Storage &a, const Storage &x,
                       const Storage &b, const Storage &out) {
  if (out == a || out == x || out == b)
    throw std::invalid_argument("residual alias");
  Dispatcher disp(MetalContext::instance());
  encode_residual(disp, parallel, a, x, b, out);
  disp.wait();
}

void spd_corrections(const Storage &a, const Storage &lower, const Storage &b,
                     const Storage &out, int steps, bool parallel) {
  if (steps < 0 || steps > 32 || out == a || out == lower || out == b)
    throw std::invalid_argument("SPD arguments");
  Dispatcher disp(MetalContext::instance());
  auto &lib = arithmetic();
  Storage work, delta, alternate;
  const auto n = buffer(b).num_elements();
  if (n < 1 || n > 65535 || buffer(a).num_elements() != n * n ||
      buffer(lower).num_elements() != n * n || buffer(out).num_elements() != n)
    throw std::invalid_argument("SPD capacity");
  auto allocate = [=] { return workspace().acquire(n); };
  work = allocate();
  delta = steps ? allocate() : nullptr;
  alternate = steps ? allocate() : nullptr;
  auto tri = [&](const Storage &rhs, const Storage &dest, bool transpose) {
    Node v{};
    v.step = {lower, rhs, dest, ops::linalg_solve_triangular.code, 0.f};
    v.left[0] = n;
    v.left[1] = 1;
    v.flags = (transpose ? 2 : 0) | (parallel ? 4 : 0);
    encode_node(lib, disp, v);
  };
  disp.batch([&] {
    Storage x = steps % 2 ? alternate : out;
    tri(b, work, false);
    tri(work, x, true);
    for (int i = 0; i < steps; ++i) {
      auto next = x == out ? alternate : out;
      encode_residual(disp, parallel, a, x, b, delta);
      tri(delta, work, false);
      tri(work, delta, true);
      encode_step(lib, disp, 0, x, delta, next, 0.f, false);
      x = next;
    }
  });
}

} // namespace metalsci
