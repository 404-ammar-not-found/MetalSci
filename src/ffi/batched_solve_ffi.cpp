// XLA FFI custom-call handler for the batched tiny-system solve.
//
// Makes `metal_batched_solve_f32` callable from inside a jitted JAX program via
// jax.ffi.ffi_call, so the solve composes with jnp code, jax.grad (through the
// custom_vjp in python/metalsci/bsolve.py) and jax.vmap. Like metal_ffi.cpp it
// is registered on the CPU platform: XLA hands us host pointers and we
// round-trip through the GPU (unified memory, so the "copy" is a memcpy into an
// MTLBuffer).
//
// Operands / results (all f32, row-major, any number of leading batch dims):
//   A      [..., n, n]   system matrices
//   b      [..., n]      right-hand sides
//   x      [..., n]      solutions                (result 0)
//   pivmin [...]         singularity flag per system (result 1):
//   min|U_kk|/max|U_kk|,
//                        exactly 0 for singular / non-SPD / NaN / Inf input.
// Attributes:
//   spd       (bool)  Cholesky instead of LU; reads only the LOWER triangle of
//   A. transpose (bool)  solve A^T x = b. For LU, A is transposed on the host
//   into a
//                     scratch buffer; for SPD it is a no-op (A is symmetric by
//                     contract, and only its lower triangle is read anyway).
//
// The leading dims are rank-agnostic on purpose: jax.vmap with
// vmap_method="broadcast_all" prepends a batch axis to every operand and
// result, and that simply folds into `batch` here.
//
// n == 1 is handled on the host (a single division); the GPU kernels exist for
// n in [2, 8]. n > 8 is rejected: above that Apple's batched MPS LU is faster
// (see docs/features/linalg/BATCHED_SOLVE.md), so there is no kernel for it.

#include "xla/ffi/api/ffi.h"

#include "metalsci/capi/metal_capi.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace ffi = xla::ffi;

static ffi::Error BatchedSolveImpl(ffi::Buffer<ffi::F32> A,
                                   ffi::Buffer<ffi::F32> b,
                                   ffi::ResultBuffer<ffi::F32> x,
                                   ffi::ResultBuffer<ffi::F32> pivmin, bool spd,
                                   bool transpose) {
  const auto ad = A.dimensions();
  const auto bd = b.dimensions();
  if (ad.size() < 2)
    return ffi::Error::InvalidArgument("A must have rank >= 2 ([..., n, n])");
  const int64_t n = ad[ad.size() - 1];
  if (ad[ad.size() - 2] != n)
    return ffi::Error::InvalidArgument("A must be square in its last two dims");
  if (bd.size() < 1 || bd[bd.size() - 1] != n)
    return ffi::Error::InvalidArgument("b must be [..., n] with n matching A");
  if (n < 1 || n > 8)
    return ffi::Error::InvalidArgument(
        "metalsci batched solve supports 1 <= n <= 8, got n=" +
        std::to_string(n));

  const auto batch =
      static_cast<int64_t>(A.element_count() / static_cast<size_t>(n * n));
  if (static_cast<int64_t>(b.element_count()) != batch * n)
    return ffi::Error::InvalidArgument("A and b disagree on the batch size");
  if (static_cast<int64_t>(x->element_count()) != batch * n ||
      static_cast<int64_t>(pivmin->element_count()) != batch)
    return ffi::Error::InvalidArgument(
        "result shapes do not match [..., n] and [...]");
  if (batch == 0)
    return ffi::Error::Success();

  const float *a = A.typed_data();
  const float *r = b.typed_data();
  float *xo = x->typed_data();
  float *po = pivmin->typed_data();

  if (n == 1) {
    // 1x1: transpose is the identity. pivmin follows the kernels' contract:
    // 0 for zero / NaN / Inf, and for spd also for a non-positive "matrix".
    for (int64_t i = 0; i < batch; ++i) {
      const float d = a[i];
      xo[i] = r[i] / d;
      const bool ok = std::isfinite(d) && std::isfinite(r[i]) &&
                      (spd ? d > 0.0f : d != 0.0f);
      po[i] = ok ? 1.0f : 0.0f;
    }
    return ffi::Error::Success();
  }

  std::vector<float> scratch;
  if (transpose && !spd) {
    scratch.resize(A.element_count());
    for (int64_t s = 0; s < batch; ++s) {
      const float *src = a + s * n * n;
      float *dst = scratch.data() + s * n * n;
      for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < n; ++j)
          dst[j * n + i] = src[i * n + j];
    }
    a = scratch.data();
  }

  const int rc = metal_batched_solve_f32(a, r, xo, po, batch, n, spd ? 1 : 0);
  if (rc != 0)
    return ffi::Error::Internal("metal_batched_solve_f32 failed, rc=" +
                                std::to_string(rc));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(MetalBatchedSolve, BatchedSolveImpl,
                              ffi::Ffi::Bind()
                                  .Arg<ffi::Buffer<ffi::F32>>() // A [..., n, n]
                                  .Arg<ffi::Buffer<ffi::F32>>() // b [..., n]
                                  .Ret<ffi::Buffer<ffi::F32>>() // x [..., n]
                                  .Ret<ffi::Buffer<ffi::F32>>() // pivmin [...]
                                  .Attr<bool>("spd")
                                  .Attr<bool>("transpose"));

// Handler address for jax.ffi.pycapsule / register_ffi_target (see bsolve.py).
extern "C" void *metal_ffi_batched_solve_handler() {
  return reinterpret_cast<void *>(&MetalBatchedSolve);
}
