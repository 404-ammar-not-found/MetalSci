"""Refined batched tiny solves on the Apple GPU, f64 in and f64 out.

    x = batched_solve(A, b)                       # A [..., n, n], b [..., n], 2 <= n <= 8
    x, info = batched_solve(A, b, return_info=True)

One GPU thread per system: an f32 LU with partial pivoting in registers, then up to
``iters`` steps of iterative refinement whose residual ``b - A x`` is evaluated with
A, b and x each carried as THREE f32 limbs (~72 bits, so an f64 input is represented
exactly) and products made exact with ``two_prod``. No host round trip between steps.
Each system is pre-scaled by powers of two (exact), so any finite f64 magnitude works.

``info`` (with ``return_info=True``) is a dict of arrays shaped like the batch:

* ``pivmin``: min|U_kk| / max|U_kk| of the f32 LU, or exactly 0 when the system is
  singular or contains NaN/Inf. A singularity flag, NOT a condition estimate.
* ``corr``: ||d||inf / ||x||inf of the last correction computed (the rejected one when
  refinement stagnated). ``inf`` when ``iters == 0``.
* ``converged``: ``pivmin > 0``, finite x and ``corr <= CONVERGED_CORR``. A system
  whose condition number is too large for f32 LU (cond * 2^-24 >~ 1) cannot satisfy
  this, so it is reported rather than silently returned as accurate.

``limbs=2`` drops the third limb (a df64 representation) and exists only to measure
what the third limb buys; see docs/features/linalg/REFINED_BATCH.md. Only general (LU)
systems; there is no SPD variant and no gradient here (use ``metalsci.bsolve``).

The native library is loaded on first use, not at import.
"""

from __future__ import annotations

from ctypes import POINTER, c_double, c_float, c_int, c_int64
from functools import cache

import numpy as np

from ._capi._runtime import native_error

__all__ = ("batched_solve", "MAX_N", "DEFAULT_ITERS", "CONVERGED_CORR")

MAX_N = 8
DEFAULT_ITERS = 5
# A correction below ~4 f64 ulps of ||x|| leaves the answer at f64 resolution given the
# per-step contraction (cond * 2^-24 << 1) that convergence requires.
CONVERGED_CORR = 2.0**-50


@cache
def _lib():
    from ._capi._runtime import _bind, _f32

    f64p = POINTER(c_double)
    return _bind(
        "metal_refine_batch_f64",
        c_int,
        f64p,
        f64p,
        f64p,
        _f32,
        _f32,
        c_int64,
        c_int64,
        c_int,
        c_int,
    )


def batched_solve(
    A,
    b,
    *,
    iters: int = DEFAULT_ITERS,
    limbs: int = 3,
    return_info: bool = False,
):
    """Solve ``A[i] x[i] = b[i]`` for every leading index ``i``, to f64 accuracy.

    A: ``[..., n, n]``, b: ``[..., n]``, any real dtype (computed from its f64 value).
    Returns f64 x shaped like b, plus ``info`` (see module docstring) when requested.
    Raises ``ValueError`` for n outside [2, 8], mismatched shapes, iters outside
    [0, 64] or limbs not in {2, 3}.
    """
    A = np.asarray(A)
    b = np.asarray(b)
    if A.ndim < 2 or A.shape[-1] != A.shape[-2]:
        raise ValueError(f"A must be [..., n, n], got shape {A.shape}")
    n = A.shape[-1]
    if not 2 <= n <= MAX_N:
        raise ValueError(f"n must be in [2, {MAX_N}], got {n}")
    if b.shape != A.shape[:-1]:
        raise ValueError(f"b must have shape {A.shape[:-1]}, got {b.shape}")
    if not 0 <= int(iters) <= 64:
        raise ValueError(f"iters must be in [0, 64], got {iters}")
    if limbs not in (2, 3):
        raise ValueError(f"limbs must be 2 or 3, got {limbs}")
    if np.iscomplexobj(A) or np.iscomplexobj(b):
        raise TypeError("complex systems are not supported")

    batch_shape = b.shape[:-1]
    Ab = np.ascontiguousarray(A, dtype=np.float64).reshape(-1, n, n)
    bb = np.ascontiguousarray(b, dtype=np.float64).reshape(-1, n)
    B = Ab.shape[0]
    x = np.empty((B, n), np.float64)
    pivmin = np.empty(B, np.float32)
    corr = np.empty(B, np.float32)
    if B:
        f64p, f32p = POINTER(c_double), POINTER(c_float)
        rc = _lib()(
            Ab.ctypes.data_as(f64p),
            bb.ctypes.data_as(f64p),
            x.ctypes.data_as(f64p),
            pivmin.ctypes.data_as(f32p),
            corr.ctypes.data_as(f32p),
            B,
            n,
            int(iters),
            int(limbs),
        )
        if rc == 2:
            raise ValueError(
                native_error("refine.batched_solve: invalid argument (rc=2)")
            )
        if rc == 3:
            raise RuntimeError(
                native_error(
                    "refine.batched_solve: no Metal GPU available (rc=3)"
                )
            )
        if rc != 0:
            raise RuntimeError(
                native_error(f"refine.batched_solve: failed (rc={rc})")
            )

    x = x.reshape(b.shape)
    if not return_info:
        return x
    pivmin = pivmin.reshape(batch_shape)
    corr = corr.reshape(batch_shape)
    converged = (
        (pivmin > 0) & np.isfinite(x).all(axis=-1) & (corr <= CONVERGED_CORR)
    )
    return x, {"pivmin": pivmin, "corr": corr, "converged": converged}
