"""Linear algebra on host arrays and resident Metal buffers.

Tensor inputs stay resident. The eager host bridge returns a JAX array. For traced code, use
metalsci.ffi.matmul. The solve and Cholesky interfaces do not require JAX.
"""

from __future__ import annotations

import math

import numpy as np

from ._validation import check_device

from ._capi import (
    batched_solve as _host_batched_solve,
    batched_solve_cpu,
    batched_solve_resident,
    cholesky as _host_cholesky,
    cholesky_resident,
    matmul_cpu,
    matmul_resident,
    matmul_resident_mps,
)
from ._capi.async_mps import matmul_resident_mps_async
from ._dispatch.matmul import HOST_MATMUL as _BACKENDS, RESIDENT_MATMUL, MatmulPlan, matmul_plan, plan_for
from ._core.tensor import Tensor, prepare_output
from ._core.views import StridedView
from ._capi import tensor as _native
from .errors import BackendError, ExecutionError, ShapeError
from .refine import solve
from ._dispatch.dense import norm, solve_triangular, residual, refine as _refine

__all__ = [
    "matmul",
    "MatmulPlan",
    "matmul_plan",
    "explain_matmul",
    "matmul_cpu",
    "devices",
    "matmul_resident",
    "matmul_resident_mps",
    "matmul_resident_mps_async",
    "solve",
    "norm",
    "solve_triangular",
    "residual",
    "solve_spd",
    "cholesky",
    "cholesky_resident",
    "batched_solve",
    "batched_solve_cpu",
    "batched_solve_resident",
]

DEVICES = tuple(_BACKENDS)


def solve_spd(a: Tensor, b: Tensor, *, steps: int = 2, parallel: bool = False) -> Tensor:
    """Resident float32 SPD solve with fixed corrections, not a float64 convergence guarantee."""
    if not isinstance(a, Tensor) or not isinstance(b, Tensor):
        raise TypeError('expected two resident tensors')
    return _refine(a, b, steps, cholesky, parallel)


def _resident_device(device: str) -> None:
    if device not in ('auto', 'gpu', 'metal'):
        raise BackendError("resident solver requires 'auto', 'gpu' or 'metal'")


def cholesky(a, device: str = 'auto', *, out: Tensor | None = None):
    """Return a lower Cholesky factor, preserving the input. Tensor results stay resident."""
    if not isinstance(a, Tensor):
        if out is not None:
            raise TypeError('out requires a Tensor input')
        return _host_cholesky(a, device)
    _resident_device(device)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.size >= 2**32:
        raise ShapeError('expected a square matrix with uint32 element count')
    source = a._buffer()
    out, target = prepare_output(a.shape, out, source)
    # The native factorization is destructive. Copy on device, never through NumPy.
    _native.copy(source, target)
    info = cholesky_resident(target, a.shape[0])
    if info < 0:
        raise ExecutionError('resident Cholesky failed')
    if info:
        raise np.linalg.LinAlgError(f'matrix is not positive definite (column {info})')
    return out


def batched_solve(A, rhs, return_pivmin: bool = False, spd: bool = False,
                  device: str = 'auto', *, out: Tensor | None = None):
    """Solve [batch,n,n] systems with [batch,n] RHS. Resident n=2..8; request pivots to flag failures."""
    if not isinstance(A, Tensor) and not isinstance(rhs, Tensor):
        if out is not None:
            raise TypeError('out requires Tensor inputs')
        return _host_batched_solve(A, rhs, return_pivmin, spd, device)
    if not isinstance(A, Tensor) or not isinstance(rhs, Tensor):
        raise TypeError('resident solve requires two Tensor inputs')
    _resident_device(device)
    if (A.ndim != 3 or A.shape[1] != A.shape[2] or not 2 <= A.shape[1] <= 8
            or A.size >= 2**32 or rhs.shape != A.shape[:2]):
        raise ShapeError('expected A[batch,n,n], rhs[batch,n], 2 <= n <= 8 and uint32 counts')
    batch, n = rhs.shape
    left, right = A._buffer(), rhs._buffer()
    out, target = prepare_output(rhs.shape, out, left, right)
    piv = Tensor((batch,)) if return_pivmin else None
    try:
        batched_solve_resident(left, right, target, batch, n,
                               piv._buffer() if piv is not None else None, spd)
    except RuntimeError as exc:
        raise ExecutionError('resident batched solve failed') from exc
    return (out, piv) if piv is not None else out


def devices(*, resident: bool = False) -> tuple[str, ...]:
    """Host dispatch choices, or concrete resident matrix implementations."""
    return RESIDENT_MATMUL if resident else DEVICES


def explain_matmul(a: Tensor | StridedView, b: Tensor | StridedView, *, device: str = "auto") -> dict:
    """Describe resident dispatch from metadata without executing a kernel."""
    plan = plan_for(a, b, device)
    return {
        "operation": "linalg.matmul",
        "shape": plan.shape,
        "dtype": a.dtype.name,
        "backend": plan.backend,
        "available": RESIDENT_MATMUL,
        "reason": "resident GPU default" if device in ("auto", "gpu") else "explicit backend",
    }


def matmul(a, b, device: str = "auto", *, out: Tensor | None = None):
    """Multiply two resident Tensor matrices or use the eager JAX bridge.

    Two resident inputs stay on the GPU; MPS also accepts full transposed views.
    Use out to reuse storage. Auto selects MPS; metal forces the tiled kernel.

    Host inputs follow NumPy/JAX matmul rules: 2-D @ 2-D is a plain matmul; higher ranks are
    stacks of matrices in the last two axes, broadcast over the leading batch
    dims; a 1-D operand is promoted (and its dummy axis removed from the result).

    Host devices: "mps" | "metal" | "cpu" | "auto". Returns a jax.numpy f32 array.
    """
    if isinstance(a, (Tensor, StridedView)) or isinstance(b, (Tensor, StridedView)):
        return plan_for(a, b, device).execute(a, b, out=out)
    if out is not None:
        raise TypeError("out is supported only for resident Tensor products")
    try:
        import jax.numpy as jnp
    except ModuleNotFoundError as exc:
        if exc.name not in ("jax", "jax.numpy"):
            raise
        raise ImportError("matmul requires JAX; install metalsci[jax]") from exc

    check_device(device, DEVICES)
    backend = _BACKENDS[device]

    an, bn = np.asarray(a), np.asarray(b)
    if an.ndim == 0 or bn.ndim == 0:
        raise ValueError("matmul operands must be at least 1-D")
    an = np.ascontiguousarray(an, dtype=np.float32)
    bn = np.ascontiguousarray(bn, dtype=np.float32)

    a_was_1d = an.ndim == 1
    b_was_1d = bn.ndim == 1
    if a_was_1d:
        an = an[np.newaxis, :]
    if b_was_1d:
        bn = bn[:, np.newaxis]

    M, K = an.shape[-2:]
    K2, N = bn.shape[-2:]
    if K != K2:
        raise ValueError(f"inner dims mismatch: {an.shape} @ {bn.shape}")

    batch = np.broadcast_shapes(an.shape[:-2], bn.shape[:-2])
    a_b = np.ascontiguousarray(np.broadcast_to(an, batch + (M, K)))
    b_b = np.ascontiguousarray(np.broadcast_to(bn, batch + (K2, N)))
    nb = math.prod(batch) if batch else 1
    a_f = a_b.reshape(nb, M, K)
    b_f = b_b.reshape(nb, K2, N)

    host_result: np.ndarray = np.empty((nb, M, N), dtype=np.float32)
    for i in range(nb):
        host_result[i] = backend(a_f[i], b_f[i])
    host_result = host_result.reshape(batch + (M, N))

    drop = []
    if a_was_1d:
        drop.append(-2)
    if b_was_1d:
        drop.append(-1)
    if drop:
        host_result = np.squeeze(host_result, axis=tuple(drop))
    return jnp.asarray(host_result)
