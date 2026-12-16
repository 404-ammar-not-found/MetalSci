from __future__ import annotations

from ctypes import c_void_p, c_int, c_int64

import numpy as np

from .. import routing as _routing
from ._runtime import lib, _f32, _c_f32, _ptr

lib.metal_batched_solve_f32.argtypes = [_f32, _f32, _f32, _f32, c_int64, c_int64, c_int]
lib.metal_batched_solve_f32.restype = c_int
lib.metal_batched_solve_resident.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p,
                                             c_int64, c_int64, c_int]
lib.metal_batched_solve_resident.restype = c_int
lib.metal_batched_solve_cpu_f32.argtypes = [_f32, _f32, _f32, c_int64, c_int64]
lib.metal_batched_solve_cpu_f32.restype = None


def batched_solve(A, rhs, return_pivmin: bool = False, spd: bool = False,
                  device: str = "auto"):
    """Solve `batch` independent tiny systems A[b] @ x[b] = rhs[b] on the GPU.

    A is [batch, n, n] and rhs is [batch, n], n in [2, 8]. Uses LU with partial
    pivoting, one GPU thread per system. Above n=8 use numpy or MPS -- Apple's
    batched MPSMatrixDecompositionLU is faster there.

    With return_pivmin=True also returns min|U_kk|/max|U_kk| per system, which is
    exactly 0 for a singular system or one whose input held NaN/Inf. It flags
    SINGULARITY, not ill-conditioning.
    """
    A = _c_f32(A); rhs = _c_f32(rhs)
    assert A.ndim == 3 and A.shape[1] == A.shape[2], "A must be [batch, n, n]"
    batch, n = A.shape[0], A.shape[1]
    assert rhs.shape == (batch, n), f"rhs must be [batch, n], got {rhs.shape}"

    # These are HOST operands, so the crossover is the host one (~5,000 systems):
    # copying A and rhs in and out costs about as much as solving them.
    chosen = _routing.resolve(
        device, lambda: _routing.prefer_gpu_batched_solve(batch, n, resident=False))
    if chosen == "cpu":
        x = batched_solve_cpu(A, rhs)
        return (x, np.ones(batch, np.float32)) if return_pivmin else x

    x = np.empty((batch, n), np.float32)
    piv = np.empty(batch, np.float32)
    rc = lib.metal_batched_solve_f32(_ptr(A), _ptr(rhs), _ptr(x), _ptr(piv),
                                     c_int64(batch), c_int64(n), c_int(1 if spd else 0))
    if rc:
        raise RuntimeError(f"metal_batched_solve_f32 rc={rc} (n must be in [2, 8])")
    return (x, piv) if return_pivmin else x


def batched_solve_resident(bufA, bufR, bufX, batch: int, n: int, bufP=None,
                           spd: bool = False):
    """Batched solve on already-resident DeviceBuffers: no host copies.

    These kernels do well under one FLOP per byte moved, so the copies in
    `batched_solve` cost about as much as the solve. Use this when the data is
    already on the GPU or is reused across calls.
    """
    rc = lib.metal_batched_solve_resident(bufA.handle, bufR.handle, bufX.handle,
                                          bufP.handle if bufP is not None else None,
                                          c_int64(batch), c_int64(n),
                                          c_int(1 if spd else 0))
    if rc:
        raise RuntimeError(f"metal_batched_solve_resident rc={rc}")


def batched_solve_cpu(A, rhs):
    """Single-threaded scalar CPU reference for the same problem."""
    A = _c_f32(A); rhs = _c_f32(rhs)
    batch, n = A.shape[0], A.shape[1]
    x = np.empty((batch, n), np.float32)
    lib.metal_batched_solve_cpu_f32(_ptr(A), _ptr(rhs), _ptr(x), c_int64(batch), c_int64(n))
    return x
