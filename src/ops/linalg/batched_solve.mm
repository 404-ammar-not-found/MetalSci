#include "metalsci/ops/batched_solve.h"

#include "metalsci/metal/dtype.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_buffer.h"
#include "metalsci/runtime/dispatcher.h"

#include "kernels_batched_solve.h" // generated: metalsci::kernels::batched_solve_msl

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "metalsci/core/validation.h"

namespace metalsci {
namespace {
struct BSolveDims {
  uint32_t batch;
};
} // namespace

void register_batched_solve_kernels(KernelLibrary &lib) {
  lib.add_source("batched_solve", kernels::batched_solve_msl);
}

void batched_solve_f32(KernelLibrary &lib, Dispatcher &disp, MetalBuffer &A,
                       MetalBuffer &rhs, MetalBuffer &x, MetalBuffer &pivmin,
                       int64_t batch, int64_t n, bool spd) {
  if (n < 2 || n > kBatchedSolveMaxN)
    throw std::runtime_error("batched_solve: n must be in [2, " +
                             std::to_string(kBatchedSolveMaxN) + "]");
  require_f32(A, checked_extent(batch, n * n));
  require_f32(rhs, checked_extent(batch, n));
  require_f32(x, checked_extent(batch, n));
  require_f32(pivmin, checked_extent(batch));
  if (&x == &A || &x == &rhs || &pivmin == &x || &pivmin == &A ||
      &pivmin == &rhs)
    throw std::invalid_argument("batched solve output alias");
  if (!batch)
    return;

  // One kernel per size so every index into the register-resident matrix is a
  // compile-time constant; see the header comment in
  // kernels/linalg/batched_solve.metal.
  void *pso = lib.pipeline(
      ((spd ? "batched_chol_" : "batched_solve_") + std::to_string(n)).c_str());
  BSolveDims d{static_cast<uint32_t>(batch)};
  std::vector<MetalBuffer *> bufs = {&A, &rhs, &x, &pivmin};
  disp.dispatch_1d(pso, bufs, batch, &d, sizeof(d));
}

void batched_solve_cpu_f32(const float *A, const float *rhs, float *x,
                           int64_t batch, int64_t n) {
  batched_solve_cpu_ex(A, rhs, x, nullptr, batch, n, false);
}

void batched_solve_cpu_ex(const float *A, const float *rhs, float *x,
                          float *pivmin, int64_t batch, int64_t n, bool spd) {
  if (!A || !rhs || !x || n <= 0 || n > INT32_MAX || batch < 0 ||
      batch > INT64_MAX / (n * n))
    throw std::invalid_argument("invalid CPU solve dimensions");
  std::vector<float> a(static_cast<size_t>(n * n)), b(static_cast<size_t>(n));
  for (int64_t s = 0; s < batch; ++s) {
    float low = INFINITY, high = 0;
    bool bad = false;
    for (int64_t i = 0; i < n; ++i) {
      b[i] = rhs[s * n + i];
      bad |= !std::isfinite(b[i]);
      for (int64_t j = 0; j < (spd ? i + 1 : n); ++j) {
        a[i * n + j] = A[s * n * n + i * n + j];
        bad |= !std::isfinite(a[i * n + j]);
      }
    }
    auto record = [&](float pivot) {
      bad |= !(pivot > 0) || !std::isfinite(pivot);
      low = std::min(low, pivot);
      high = std::max(high, pivot);
    };
    for (int64_t k = 0; k < n; ++k) {
      if (spd) {
        // Factor the lower triangle only. Report pivots before square root,
        // as in chol_solve_impl. Forward substitution can follow each column.
        for (int64_t i = k; i < n; ++i) {
          float v = a[i * n + k];
          for (int64_t j = 0; j < k; ++j)
            v -= a[i * n + j] * a[k * n + j];
          if (i == k) {
            record(v);
            a[k * n + k] = std::sqrt(bad ? 1.f : v);
            b[k] /= a[k * n + k];
          } else {
            a[i * n + k] = v / a[k * n + k];
            b[i] -= a[i * n + k] * b[k];
          }
        }
        continue;
      }
      int64_t piv = k;
      float best = std::fabs(a[static_cast<size_t>(k * n + k)]);
      for (int64_t i = k + 1; i < n; ++i) {
        const float v = std::fabs(a[static_cast<size_t>(i * n + k)]);
        if (v > best) {
          best = v;
          piv = i;
        }
      }
      if (piv != k) {
        for (int64_t j = 0; j < n; ++j)
          std::swap(a[static_cast<size_t>(k * n + j)],
                    a[static_cast<size_t>(piv * n + j)]);
        std::swap(b[static_cast<size_t>(k)], b[static_cast<size_t>(piv)]);
      }
      const float akk = a[static_cast<size_t>(k * n + k)];
      record(std::fabs(akk));
      for (int64_t i = k + 1; i < n; ++i) {
        const float f = a[static_cast<size_t>(i * n + k)] / akk;
        for (int64_t j = k + 1; j < n; ++j)
          a[static_cast<size_t>(i * n + j)] -=
              f * a[static_cast<size_t>(k * n + j)];
        b[static_cast<size_t>(i)] -= f * b[static_cast<size_t>(k)];
      }
    }
    for (int64_t i = n - 1; i >= 0; --i) {
      float s2 = b[static_cast<size_t>(i)];
      for (int64_t j = i + 1; j < n; ++j)
        s2 -= a[spd ? j * n + i : i * n + j] * b[j];
      b[static_cast<size_t>(i)] = s2 / a[static_cast<size_t>(i * n + i)];
    }
    if (pivmin)
      pivmin[s] = bad ? 0.f : low / high;
    for (int64_t i = 0; i < n; ++i)
      x[s * n + i] = b[static_cast<size_t>(i)];
  }
}

} // namespace metalsci
