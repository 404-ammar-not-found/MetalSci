from __future__ import annotations

from ctypes import c_int, c_int64, c_void_p

import numpy as np

from .. import routing as _routing
from ..errors import ExecutionError
from ._runtime import _bind, _c_f32, _f32, _ptr, lib, native_error

_bind(
    "metal_batched_solve_f32",
    c_int,
    _f32,
    _f32,
    _f32,
    _f32,
    c_int64,
    c_int64,
    c_int,
)
_bind(
    "metal_batched_solve_resident",
    c_int,
    c_void_p,
    c_void_p,
    c_void_p,
    c_void_p,
    c_int64,
    c_int64,
    c_int,
)
_bind(
    "metal_batched_solve_cpu_ex",
    c_int,
    _f32,
    _f32,
    _f32,
    _f32,
    c_int64,
    c_int64,
    c_int,
)
_bind("metal_batched_solve_cpu_f32", None, _f32, _f32, _f32, c_int64, c_int64)


def _systems(A, rhs):
    A, rhs = _c_f32(A), _c_f32(rhs)
    if A.ndim != 3 or A.shape[1] != A.shape[2]:
        raise ValueError(f"A must be [batch, n, n], got {A.shape}")
    if rhs.shape != A.shape[:2]:
        raise ValueError(f"rhs must have shape {A.shape[:2]}, got {rhs.shape}")
    if not 2 <= A.shape[1] <= 8 or A.size >= 2**32 or not len(A):
        raise ValueError(
            "expected nonempty systems, n in [2, 8], uint32 element counts"
        )
    return A, rhs


def batched_solve(
    A,
    rhs,
    return_pivmin: bool = False,
    spd: bool = False,
    device: str = "auto",
):
    """Solve `batch` independent tiny systems A[b] @ x[b] = rhs[b] on the selected backend.

    A is [batch, n, n] and rhs is [batch, n], n in [2, 8]. Uses LU with partial
    pivoting or, with spd=True, Cholesky of the lower-defined matrix. Above n=8 use numpy or MPS -- Apple's
    batched MPSMatrixDecompositionLU is faster there.

    With return_pivmin=True also returns min|U_kk|/max|U_kk| per system, which is
    exactly 0 for a singular system or one whose input held NaN/Inf. It flags
    SINGULARITY, not ill-conditioning. SPD uses pre-square-root pivots.
    """
    A, rhs = _systems(A, rhs)
    batch, n = rhs.shape

    # These are HOST operands, so the crossover is the host one (~5,000 systems):
    # copying A and rhs in and out costs about as much as solving them.
    chosen = _routing.resolve(
        device,
        lambda: _routing.prefer_gpu_batched_solve(batch, n, resident=False),
    )
    x = np.empty((batch, n), np.float32)
    piv = np.empty(batch, np.float32) if return_pivmin else None
    solve = (
        lib.metal_batched_solve_cpu_ex
        if chosen == "cpu"
        else lib.metal_batched_solve_f32
    )
    rc = solve(
        _ptr(A),
        _ptr(rhs),
        _ptr(x),
        _ptr(piv) if piv is not None else None,
        c_int64(batch),
        c_int64(n),
        c_int(bool(spd)),
    )
    if rc:
        raise ExecutionError(
            native_error(f"{chosen} batched solve failed (rc={rc})")
        )
    return (x, piv) if return_pivmin else x


def batched_solve_resident(
    bufA, bufR, bufX, batch: int, n: int, bufP=None, spd: bool = False
):
    """Batched solve on already-resident DeviceBuffers: no host copies.

    These kernels do well under one FLOP per byte moved, so the copies in
    `batched_solve` cost about as much as the solve. Use this when the data is
    already on the GPU or is reused across calls.
    """
    rc = lib.metal_batched_solve_resident(
        bufA.handle,
        bufR.handle,
        bufX.handle,
        bufP.handle if bufP is not None else None,
        c_int64(batch),
        c_int64(n),
        c_int(1 if spd else 0),
    )
    if rc:
        raise ExecutionError(
            native_error(f"metal_batched_solve_resident rc={rc}")
        )


def batched_solve_cpu(A, rhs):
    """Single-threaded scalar CPU reference for the same problem."""
    return _solve_cpu(*_systems(A, rhs))


def _solve_cpu(A, rhs):
    batch, n = rhs.shape
    x = np.empty((batch, n), np.float32)
    lib.metal_batched_solve_cpu_f32(
        _ptr(A), _ptr(rhs), _ptr(x), c_int64(batch), c_int64(n)
    )
    return x
