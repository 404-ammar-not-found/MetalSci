from __future__ import annotations

from ctypes import c_int, c_int64, c_void_p

import numpy as np

from .. import routing as _routing
from ._runtime import _bind, _c_f32, _f32, _ptr, lib

_bind("metal_cholesky_resident", c_int, c_void_p, c_int64)
_bind("metal_cholesky_f32", c_int, _f32, c_int64)


def cholesky(a, device: str = "auto"):
    """Blocked GPU Cholesky: returns lower-triangular L with A = L @ L.T.

    Raises numpy.linalg.LinAlgError if A is not positive definite (or contains
    NaN), matching numpy.linalg.cholesky's contract.
    """
    a = _c_f32(a)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"cholesky needs a square matrix, got {a.shape}")

    # Routed against np.linalg.cholesky, which is what a Python caller would otherwise
    # invoke. Note numpy is not the fastest CPU option -- direct spotrf on a
    # Fortran-ordered array is ~4x quicker -- so pass device="cpu" if your CPU path is
    # hand-tuned LAPACK. See python/metalsci/routing.py.
    chosen = _routing.resolve(
        device, lambda: _routing.prefer_gpu_cholesky(a.shape[0])
    )
    if chosen == "cpu":
        return np.linalg.cholesky(a)

    out = a.copy()
    info = lib.metal_cholesky_f32(_ptr(out), c_int64(out.shape[0]))
    if info < 0:
        from ..errors import ExecutionError

        raise ExecutionError("GPU Cholesky failed")
    if info != 0:
        raise np.linalg.LinAlgError(
            f"matrix is not positive definite (failed at column {info})"
        )
    return out


def cholesky_resident(buf, n: int) -> int:
    """In-place Cholesky on a resident DeviceBuffer. Returns LAPACK `info`."""
    return int(lib.metal_cholesky_resident(buf.handle, c_int64(n)))
