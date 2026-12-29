"""Linear algebra on host arrays and resident Metal buffers.

Tensor inputs stay resident. The eager host bridge returns a JAX array. For traced code, use
metalsci.ffi.matmul. The solve and Cholesky interfaces do not require JAX.
"""

from __future__ import annotations

import math

import numpy as np

from ._capi import batched_solve as _host_batched_solve
from ._capi import (
    batched_solve_cpu,
    batched_solve_resident,
    cholesky_resident,
    matmul_cpu,
    matmul_resident,
    matmul_resident_mps,
)
from ._capi import cholesky as _host_cholesky
from ._capi import tensor as _native
from ._capi.async_mps import matmul_resident_mps_async
from ._core.tensor import Tensor, prepare_output
from ._core.views import StridedView
from ._dispatch.dense import (
    norm,
    residual,
    solve_triangular,
)
from ._dispatch.dense import refine as _refine
from ._dispatch.matmul import HOST_MATMUL as _BACKENDS
from ._dispatch.matmul import (
    RESIDENT_MATMUL,
    MatmulPlan,
    matmul_plan,
    plan_for,
)
from ._validation import check_device
from .errors import BackendError, ExecutionError, ShapeError
from .refine import solve

__all__ = (
    "matmul",
    "bmm",
    "qr",
    "tall_qr",
    "batched_qr",
    "batched_eigh",
    "reduced_qr",
    "thin_svd",
    "batched_svd",
    "batched_lstsq",
    "batched_eig",
    "general_eig",
    "svd",
    "eigh",
    "eig",
    "lstsq",
    "batched_lu",
    "batched_inv",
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
)

DEVICES = tuple(_BACKENDS)


def _host_matrix(a):
    if getattr(a, "device", None) == "gpu":
        raise TypeError("host LAPACK requires explicit .numpy()")
    x = np.asarray(a)
    if x.ndim < 2 or x.dtype.kind not in "iufc" or min(x.shape) < 1:
        raise ShapeError("expected nonempty numeric matrices")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite matrix")
    return x.astype(
        np.complex128 if x.dtype.kind == "c" else np.float64, copy=False
    )


def _small_factors(x: Tensor, symmetric: bool) -> tuple[Tensor, Tensor]:
    from ._capi.science import small_factors

    if not isinstance(x, Tensor):
        raise TypeError("expected a resident float32 Tensor")
    if (
        x.ndim not in (2, 3)
        or not 2 <= x.shape[-1] <= 8
        or x.shape[-2] != x.shape[-1]
    ):
        raise ShapeError("expected [B,N,N] or [N,N] with 2 <= N <= 8")
    source = x._buffer()
    first, second = (
        Tensor(x.shape[:-1] if symmetric else x.shape),
        Tensor(x.shape),
    )
    small_factors(
        symmetric, x.shape[-1], source, first._buffer(), second._buffer()
    )
    return first, second


def batched_qr(x: Tensor) -> tuple[Tensor, Tensor]:
    """Resident Givens QR of square float32 matrices of order 2–8. Return Q, R."""
    return _small_factors(x, False)


def batched_eigh(x: Tensor) -> tuple[Tensor, Tensor]:
    """Resident symmetric Jacobi eigenpairs, lower triangle, order 2–8, ascending values."""
    return _small_factors(x, True)


def _dense_factor(x, mode, rhs=None, rcond=None):
    from ._capi.science import factor_dense

    if not isinstance(x, Tensor):
        raise TypeError("expected resident float32 matrices")
    if x.ndim not in (2, 3):
        raise ShapeError("expected [B,M,N] or [M,N]")
    batch = x.shape[:-2]
    m, n = x.shape[-2:]
    if mode in (4, 5) and m < n:
        m, n = n, m
    elif mode in (4, 5):
        mode -= 3
    if not 1 <= n <= min(16, m) or m > 32:
        raise ShapeError(
            "expected a long axis <= 32 and short axis <= 16; use thin_svd for wide inputs"
        )
    source = x._buffer()
    cutoff = m * 2**-23 if rcond is None else float(rcond)
    if not 0 <= cutoff <= 1:
        raise ValueError("expected rcond between zero and one")
    tail = ()
    if mode in (2, 5):
        if (
            not isinstance(rhs, Tensor)
            or rhs.ndim not in (x.ndim - 1, x.ndim)
            or rhs.shape[: x.ndim - 1] != x.shape[:-1]
        ):
            raise ShapeError(
                "expected a matching RHS vector or matrix per system"
            )
        tail = rhs.shape[x.ndim - 1 :]
    if mode == 3 and (m, n) != (2, 2):
        raise ShapeError("general eigenpairs require real 2x2 matrices")
    if mode in (2, 5):
        shapes = ((x.shape[-1],) + tail,)
    elif mode in (1, 4):
        shapes = ((m, n), (n,), (n, n))
    elif mode in (3, 6):
        if m != n:
            raise ShapeError("expected square matrices of order 1 to 16")
        shapes = ((n, 2), (n, n, 2))
    else:
        shapes = ((m, n), (n, n))
    outputs = tuple(Tensor(batch + s) for s in shapes)
    buffers = [t._buffer() for t in outputs]
    factor_dense(
        mode,
        m,
        n,
        cutoff,
        source,
        rhs._buffer() if rhs is not None else None,
        *buffers,
        *([None] * (3 - len(buffers))),
    )
    if mode == 4:

        def transpose(t):
            axes = (0, 2, 1) if batch else (1, 0)
            return t.permute(*axes).contiguous()

        return transpose(outputs[2]), outputs[1], transpose(outputs[0])
    return outputs


def thin_svd(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Thin resident SVD of tall or wide matrices, short axis <=16, long axis <=32."""
    return _dense_factor(x, 4)


def reduced_qr(x: Tensor) -> tuple[Tensor, Tensor]:
    """Resident reduced Householder QR of tall or square matrices, at most 32 rows and 16 columns."""
    return _dense_factor(x, 0)


def batched_svd(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Resident thin one-sided Jacobi SVD (U, s, Vh), up to 32 rows and 16 columns, rows >= columns."""
    return _dense_factor(x, 1)


def batched_lstsq(
    x: Tensor, b: Tensor, *, rcond: float | None = None
) -> Tensor:
    """Resident truncated-SVD least squares for vector or matrix RHS, including wide systems."""
    return _dense_factor(x, 5, b, rcond)[0]


def _pivoted(x, panel, inverse, out):
    from operator import index

    from ._capi.science import pivoted
    from ._core.integer import IntTensor

    if not isinstance(x, Tensor):
        raise TypeError("expected a resident float32 tensor")
    if (
        x.ndim not in (2, 3)
        or x.shape[-2] != x.shape[-1]
        or x.shape[-1] > 512
        or x.size >= 2**32
    ):
        raise ShapeError("expected square matrices of order 1–512")
    panel = index(panel)
    if not 1 <= panel <= 32:
        raise ValueError("panel must be between 1 and 32")
    source = x._buffer()
    result, target = prepare_output(x.shape, out, source)
    packed = Tensor(x.shape) if inverse else result
    perm = IntTensor(x.shape[:-1])
    pivoted(
        x.shape[-1],
        panel,
        source,
        packed._buffer(),
        perm._live(),
        target if inverse else None,
    )
    return result if inverse else (packed, perm)


def batched_lu(x: Tensor, *, panel=16, out=None):
    """Blocked partial-pivot LU. Return packed L/U and row order p such that A[p,:] = L @ U."""
    return _pivoted(x, panel, False, out)


def batched_inv(x: Tensor, *, panel=16, out=None) -> Tensor:
    """Invert resident square matrices by pivoted LU and independent column solves."""
    return _pivoted(x, panel, True, out)


def general_eig(x: Tensor):
    """Complex shifted QR for real dense matrices of order 1–16; return eigenvalues and right eigenvectors."""
    from .fft import ComplexTensor

    w, v = _dense_factor(x, 6)
    return ComplexTensor(w), ComplexTensor(v)


def batched_eig(x: Tensor):
    """Resident complex64 eigenvalues and right eigenvectors of real 2x2 matrices."""
    from .fft import ComplexTensor

    w, v = _dense_factor(x, 3)
    return ComplexTensor(w), ComplexTensor(v)


def qr(a, *, mode="reduced"):
    """Host LAPACK QR for matrices or stacks. Returns reduced or complete Q and R."""
    if mode not in ("reduced", "complete"):
        raise ValueError("expected reduced or complete")
    return np.linalg.qr(_host_matrix(a), mode=mode)


def tall_qr(a, *, block_rows=4096):
    """Reduced tall-skinny QR via host block factorisations and a stacked R reduction."""
    from operator import index

    x = _host_matrix(a)
    block_rows = index(block_rows)
    if x.ndim != 2 or x.shape[0] < x.shape[1] or block_rows < x.shape[1]:
        raise ShapeError("expected a tall matrix and block_rows >= columns")
    q = np.empty_like(x)
    factors = []
    for start in range(0, len(x), block_rows):
        block = x[start : start + block_rows]
        local, r = np.linalg.qr(block)
        q[start : start + len(block), : len(r)] = local
        factors.append(r)
    rotation, r = np.linalg.qr(np.vstack(factors))
    offset = 0
    for i, factor in enumerate(factors):
        start = i * block_rows
        block = q[start : start + block_rows]
        size = len(factor)
        block[:] = block[:, :size] @ rotation[offset : offset + size]
        offset += size
    return q, r


def svd(a, *, full_matrices=False, compute_uv=True):
    """Host LAPACK SVD, with reduced factors by default."""
    return np.linalg.svd(
        _host_matrix(a), full_matrices=full_matrices, compute_uv=compute_uv
    )


def eigh(a, *, lower=True):
    """Host Hermitian eigenpairs in ascending order; use the selected triangle."""
    return np.linalg.eigh(_host_matrix(a), UPLO="L" if lower else "U")


def eig(a):
    """General host eigenvalues and right eigenvectors, including complex pairs."""
    return np.linalg.eig(_host_matrix(a))


def lstsq(a, b, *, rcond=None):
    """Host minimum-norm least squares: solution, residual sums, rank and singular values."""
    matrix = _host_matrix(a)
    if getattr(b, "device", None) == "gpu":
        raise TypeError("host LAPACK requires explicit .numpy()")
    rhs = np.asarray(b)
    if (
        matrix.ndim != 2
        or rhs.ndim not in (1, 2)
        or rhs.shape[0] != matrix.shape[0]
    ):
        raise ShapeError("expected (M,N) and (M,) or (M,K)")
    if rhs.dtype.kind not in "iufc" or not np.isfinite(rhs).all():
        raise ValueError("expected finite numeric right-hand side")
    return np.linalg.lstsq(
        matrix,
        rhs.astype(np.complex128 if rhs.dtype.kind == "c" else np.float64),
        rcond=rcond,
    )


def solve_spd(
    a: Tensor, b: Tensor, *, steps: int = 2, parallel: bool = False
) -> Tensor:
    """Resident float32 SPD solve with fixed corrections, not a float64 convergence guarantee."""
    if not isinstance(a, Tensor) or not isinstance(b, Tensor):
        raise TypeError("expected two resident tensors")
    return _refine(a, b, steps, cholesky, parallel)


def _resident_device(device: str) -> None:
    if device not in ("auto", "gpu", "metal"):
        raise BackendError("resident solver requires 'auto', 'gpu' or 'metal'")


def cholesky(a, device: str = "auto", *, out: Tensor | None = None):
    """Return a lower Cholesky factor, preserving the input. Tensor results stay resident."""
    if not isinstance(a, Tensor):
        if out is not None:
            raise TypeError("out requires a Tensor input")
        return _host_cholesky(a, device)
    _resident_device(device)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.size >= 2**32:
        raise ShapeError("expected a square matrix with uint32 element count")
    source = a._buffer()
    out, target = prepare_output(a.shape, out, source)
    # The native factorization is destructive. Copy on device, never through NumPy.
    _native.copy(source, target)
    info = cholesky_resident(target, a.shape[0])
    if info < 0:
        raise ExecutionError("resident Cholesky failed")
    if info:
        raise np.linalg.LinAlgError(
            f"matrix is not positive definite (column {info})"
        )
    return out


def batched_solve(
    A,
    rhs,
    return_pivmin: bool = False,
    spd: bool = False,
    device: str = "auto",
    *,
    out: Tensor | None = None,
):
    """Solve [batch,n,n] systems with [batch,n] RHS. Resident n=2..8; request pivots to flag failures."""
    if not isinstance(A, Tensor) and not isinstance(rhs, Tensor):
        if out is not None:
            raise TypeError("out requires Tensor inputs")
        return _host_batched_solve(A, rhs, return_pivmin, spd, device)
    if not isinstance(A, Tensor) or not isinstance(rhs, Tensor):
        raise TypeError("resident solve requires two Tensor inputs")
    _resident_device(device)
    if (
        A.ndim != 3
        or A.shape[1] != A.shape[2]
        or not 2 <= A.shape[1] <= 8
        or A.size >= 2**32
        or rhs.shape != A.shape[:2]
    ):
        raise ShapeError(
            "expected A[batch,n,n], rhs[batch,n], 2 <= n <= 8 and uint32 counts"
        )
    batch, n = rhs.shape
    left, right = A._buffer(), rhs._buffer()
    out, target = prepare_output(rhs.shape, out, left, right)
    piv = Tensor((batch,)) if return_pivmin else None
    try:
        batched_solve_resident(
            left,
            right,
            target,
            batch,
            n,
            piv._buffer() if piv is not None else None,
            spd,
        )
    except RuntimeError as exc:
        raise ExecutionError("resident batched solve failed") from exc
    return (out, piv) if piv is not None else out


def devices(*, resident: bool = False) -> tuple[str, ...]:
    """Host dispatch choices, or concrete resident matrix implementations."""
    return RESIDENT_MATMUL if resident else DEVICES


def explain_matmul(
    a: Tensor | StridedView, b: Tensor | StridedView, *, device: str = "auto"
) -> dict:
    """Describe resident dispatch from metadata without executing a kernel."""
    if (
        isinstance(a, Tensor)
        and isinstance(b, Tensor)
        and a.ndim == b.ndim == 3
    ):
        from ._core.specs import batch_product

        check_device(device, ("auto", "gpu", "mps"))
        batch, m, n = batch_product(a.shape, b.shape)
        return dict(
            operation="linalg.bmm",
            shape=(batch, m, a.shape[2], n),
            dtype=a.dtype.name,
            backend="mps",
            available=("mps",),
            reason="equal-batch MPS product",
        )
    plan = plan_for(a, b, device)
    return {
        "operation": "linalg.matmul",
        "shape": plan.shape,
        "dtype": a.dtype.name,
        "backend": plan.backend,
        "available": RESIDENT_MATMUL,
        "reason": "resident GPU default"
        if device in ("auto", "gpu")
        else "explicit backend",
    }


def bmm(a: Tensor, b: Tensor, *, out: Tensor | None = None) -> Tensor:
    """Multiply resident [B,M,K] and [B,K,N] float32 batches without broadcasting."""
    from ._capi.matmul import batched_product
    from ._core.empty import EmptyTensor

    if isinstance(a, EmptyTensor) or isinstance(b, EmptyTensor):
        if a.ndim != 3 or b.ndim != 3:
            raise ShapeError("expected rank-three operands")
        return EmptyTensor._product(a, b, out)
    if not isinstance(a, Tensor) or not isinstance(b, Tensor):
        raise TypeError("bmm requires resident float32 tensors")
    from ._core.specs import batch_product

    batch, m, n = batch_product(a.shape, b.shape)
    k = a.shape[2]
    left, right = a._buffer(), b._buffer()
    result, target = prepare_output((batch, m, n), out, left, right)
    batched_product(left, right, target, batch, m, k, n)
    return result


def matmul(a, b, device: str = "auto", *, out: Tensor | None = None):
    """Multiply two resident Tensor matrices or use the eager JAX bridge.

    Two resident inputs stay on the GPU; MPS also accepts full transposed views.
    Use out to reuse storage. Auto selects MPS; metal forces the tiled 2-D kernel.
    Dense rank-three resident batches require equal batch counts and MPS.

    Host inputs follow NumPy/JAX matmul rules: 2-D @ 2-D is a plain matmul; higher ranks are
    stacks of matrices in the last two axes, broadcast over the leading batch
    dims; a 1-D operand is promoted (and its dummy axis removed from the result).

    Host devices: "mps" | "metal" | "cpu" | "auto". Returns a jax.numpy f32 array.
    """
    from ._core.empty import EmptyTensor
    from .fft import ComplexTensor

    if isinstance(a, EmptyTensor) or isinstance(b, EmptyTensor):
        check_device(device, ("auto", "gpu", "mps", "metal"))
        return EmptyTensor._product(a, b, out)
    if isinstance(a, ComplexTensor) or isinstance(b, ComplexTensor):
        check_device(device, ("auto", "gpu", "mps"))
        return ComplexTensor.product(a, b, out=out)
    if isinstance(a, (Tensor, StridedView)) or isinstance(
        b, (Tensor, StridedView)
    ):
        if (
            isinstance(a, Tensor)
            and isinstance(b, Tensor)
            and a.ndim == b.ndim == 3
        ):
            check_device(device, ("auto", "gpu", "mps"))
            return bmm(a, b, out=out)
        return plan_for(a, b, device).execute(a, b, out=out)
    if out is not None:
        raise TypeError("out is supported only for resident Tensor products")
    try:
        import jax.numpy as jnp
    except ModuleNotFoundError as exc:
        if exc.name not in ("jax", "jax.numpy"):
            raise
        raise ImportError(
            "matmul requires JAX; install metalsci[jax]"
        ) from exc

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
    nb = math.prod(batch)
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
