"""metalsci.bsolve — differentiable, jittable batched tiny-system solve (n <= 8).

    from metalsci import bsolve
    x = bsolve.solve(A, b)                  # A [..., n, n], b [..., n]  ->  x [..., n]
    X = bsolve.solve(A, B)                  # A [..., n, n], B [..., n, k] -> X [..., n, k]
    x = bsolve.solve(S, b, spd=True)        # Cholesky; reads only the lower triangle
    x, pivmin = bsolve.solve_with_pivmin(A, b)

Each system is solved by one GPU thread (LU with partial pivoting, or Cholesky with
``spd=True``) through an XLA FFI custom call, so ``solve`` composes with ``jax.jit``,
``jax.vmap`` and reverse-mode ``jax.grad``:

* Forward: one FFI call, ``x = A^{-1} b``.
* Backward (``jax.custom_vjp``): ``b_bar = A^{-T} x_bar`` is a **second batched GPU
  solve** (the same FFI target with ``transpose=True``), and ``A_bar = -b_bar x^T``
  is a batched outer product. The factorisation is not cached between the two calls:
  at n <= 8 refactoring in registers is cheaper than storing and reloading LU factors.
* ``jax.vmap``: the FFI handler treats every leading axis as batch, and the call is
  declared ``vmap_method="broadcast_all"``, so a vmapped axis simply folds into the
  batch. No Python loop.

Numerics are f32 (Apple GPUs have no f64). Inputs of other dtypes are cast to f32.
Every system is computed by a single thread with no cross-thread reduction, so the
result for system *i* is bitwise independent of the batch size and of *i*'s
position in the batch (tested in ``tests/python/linalg/test_bsolve_grad.py::test_bitwise_*``).

Lazy loading (load-bearing): importing this module imports neither JAX nor the
native library. Both are loaded on the first call to ``solve``; a missing JAX or an
FFI-less ``libmetalsci`` raises a clear error at that point instead of breaking
``import metalsci.bsolve``.

Limits: n in [1, 8] (n = 1 is a host-side division; n > 8 raises ``ValueError``,
because Apple's batched MPS LU beats a thread-per-system kernel from n ~ 12).
``spd=True`` assumes A symmetric: only the lower triangle is read, and the gradient
returned for A is the general-matrix gradient ``-b_bar x^T`` (the same thing
``jax.grad`` through ``jnp.linalg.solve`` returns), not a symmetrised one. Only
reverse mode is defined (``custom_vjp``); ``jax.jvp``/``jacfwd`` are not supported.
"""

from __future__ import annotations

from functools import cache, partial

__all__ = ("solve", "solve_with_pivmin", "available", "MAX_N", "FFI_TARGET")

MAX_N = 8
FFI_TARGET = "metalsci_batched_solve"


def _import_jax():
    try:
        import jax  # noqa: F401
        import jax.numpy  # noqa: F401
    except (
        ImportError
    ) as e:  # pragma: no cover - exercised in a subprocess test
        raise ImportError(
            "metalsci.bsolve needs JAX at call time (it is not needed to import the "
            "module). Install it with: uv pip install 'jax[cpu]'"
        ) from e
    return jax


def _register() -> None:
    """Load libmetalsci and register the FFI target, once."""
    _import_jax()
    from .ffi import _register_target

    _register_target(FFI_TARGET, "metal_ffi_batched_solve_handler")


def available() -> bool:
    """True if JAX is importable and the native FFI handler can be registered."""
    try:
        _register()
        return True
    except (ImportError, OSError, RuntimeError):
        return False


def _ffi_solve(A, b, *, spd: bool, transpose: bool):
    """Raw FFI call. A [..., n, n] f32, b [..., n] f32 (same leading dims).

    Returns (x [..., n], pivmin [...]). Not differentiable on its own; `solve` wraps
    it in a custom_vjp. Kept as a module-level function (looked up at call time) so
    tests can observe which calls the backward pass makes.
    """
    _register()
    import numpy as np
    import jax
    import jax.numpy as jnp

    out_types = (
        jax.ShapeDtypeStruct(b.shape, jnp.float32),
        jax.ShapeDtypeStruct(b.shape[:-1], jnp.float32),
    )
    call = jax.ffi.ffi_call(FFI_TARGET, out_types, vmap_method="broadcast_all")
    return call(A, b, spd=np.bool_(spd), transpose=np.bool_(transpose))


@cache
def _core():
    """Build the custom VJP lazily so importing this module doesn't require JAX."""
    jax = _import_jax()

    @partial(jax.custom_vjp, nondiff_argnums=(2,))
    def core(A, b, spd):
        return _ffi_solve(A, b, spd=spd, transpose=False)

    def fwd(A, b, spd):
        x, piv = _ffi_solve(A, b, spd=spd, transpose=False)
        return (x, piv), (A, x)

    def bwd(spd, res, cts):
        A, x = res
        x_bar, _piv_bar = cts  # pivmin is a flag: no gradient flows through it
        b_bar, _ = _ffi_solve(
            A, x_bar, spd=spd, transpose=True
        )  # A^-T x_bar on the GPU
        A_bar = -b_bar[..., :, None] * x[..., None, :]
        return A_bar, b_bar

    core.defvjp(fwd, bwd)
    return core


def _prepare(A, b):
    """Validate shapes, cast to f32, broadcast leading dims. Returns (A, b, matrix_rhs)."""
    _import_jax()
    import jax.numpy as jnp

    A = jnp.asarray(A, dtype=jnp.float32)
    b = jnp.asarray(b, dtype=jnp.float32)
    if A.ndim < 2 or A.shape[-1] != A.shape[-2]:
        raise ValueError(f"A must be [..., n, n], got shape {A.shape}")
    n = A.shape[-1]
    if not 1 <= n <= MAX_N:
        raise ValueError(
            f"metalsci.bsolve supports 1 <= n <= {MAX_N}, got n={n}. Above n=8 Apple's "
            "batched MPS LU is faster than a thread-per-system kernel; use "
            "jnp.linalg.solve (CPU) or metalsci.refine for larger systems."
        )

    if b.ndim == A.ndim:  # matrix RHS [..., n, k]
        if b.shape[-2] != n:
            raise ValueError(f"B must be [..., {n}, k], got {b.shape}")
        lead = jnp.broadcast_shapes(A.shape[:-2], b.shape[:-2])
        k = b.shape[-1]
        bv = jnp.swapaxes(
            jnp.broadcast_to(b, lead + (n, k)), -1, -2
        )  # [..., k, n]
        Av = jnp.broadcast_to(
            A[..., None, :, :], lead + (k, n, n)
        )  # [..., k, n, n]
        return Av, bv, True
    if b.ndim == A.ndim - 1:  # vector RHS [..., n]
        if b.shape[-1] != n:
            raise ValueError(f"b must be [..., {n}], got {b.shape}")
        lead = jnp.broadcast_shapes(A.shape[:-2], b.shape[:-1])
        return (
            jnp.broadcast_to(A, lead + (n, n)),
            jnp.broadcast_to(b, lead + (n,)),
            False,
        )
    raise ValueError(
        f"b must have rank A.ndim-1 (vector) or A.ndim (matrix); got A {A.shape}, b {b.shape}"
    )


def solve_with_pivmin(A, b, *, spd: bool = False):
    """Like `solve`, but also returns the per-system singularity flag `pivmin`.

    pivmin has shape A's leading (broadcast) dims: min|U_kk|/max|U_kk| (LU) or the
    Cholesky equivalent, and **exactly 0.0** for a singular, non-SPD (spd=True), NaN
    or Inf system. It flags failure, not ill-conditioning. It carries no gradient.
    """
    Av, bv, matrix = _prepare(A, b)  # imports JAX (lazily) or raises
    import jax.numpy as jnp

    x, piv = _core()(Av, bv, bool(spd))
    if matrix:
        x = jnp.swapaxes(x, -1, -2)
        piv = (
            piv[..., 0]
            if piv.shape[-1] > 0
            else jnp.ones(piv.shape[:-1], jnp.float32)
        )
    return x, piv


def solve(A, b, *, spd: bool = False):
    """Solve A x = b for every system in the batch on the GPU. Differentiable.

    A: [..., n, n]; b: [..., n] (vector RHS) or [..., n, k] (k right-hand sides,
    each solved as its own system). Leading dims broadcast. n in [1, 8].
    spd=True uses Cholesky and reads only the lower triangle of A (A must be
    symmetric positive definite). Returns f32. Jittable, vmappable, reverse-mode
    differentiable; the backward pass is a second batched GPU solve with A^T.
    """
    return solve_with_pivmin(A, b, spd=spd)[0]
