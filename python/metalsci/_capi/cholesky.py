from __future__ import annotations

from ctypes import c_void_p, c_int, c_int64

import numpy as np

from .. import routing as _routing
from ._runtime import lib, _f32, _c_f32, _ptr

lib.metal_cholesky_resident.argtypes = [c_void_p, c_int64]
lib.metal_cholesky_resident.restype = c_int
lib.metal_cholesky_f32.argtypes = [_f32, c_int64]
lib.metal_cholesky_f32.restype = c_int


def cholesky(a, device: str = "auto"):
    """Blocked GPU Cholesky: returns lower-triangular L with A = L @ L.T.

    Raises numpy.linalg.LinAlgError if A is not positive definite (or contains
    NaN), matching numpy.linalg.cholesky's contract.
    """
    a = _c_f32(a)
    assert a.ndim == 2 and a.shape[0] == a.shape[1], "cholesky needs a square matrix"

    # Routed against np.linalg.cholesky, which is what a Python caller would otherwise
    # invoke. Note numpy is not the fastest CPU option -- direct spotrf on a
    # Fortran-ordered array is ~4x quicker -- so pass device="cpu" if your CPU path is
    # hand-tuned LAPACK. See python/metalsci/routing.py.
    chosen = _routing.resolve(device, lambda: _routing.prefer_gpu_cholesky(a.shape[0]))
    if chosen == "cpu":
        return np.linalg.cholesky(a)

    out = a.copy()
    info = lib.metal_cholesky_f32(_ptr(out), c_int64(out.shape[0]))
    if info != 0:
        raise np.linalg.LinAlgError(
            f"matrix is not positive definite (failed at column {info})")
    return out


def cholesky_resident(buf, n: int) -> int:
    """In-place Cholesky on a resident DeviceBuffer. Returns LAPACK `info`."""
    return int(lib.metal_cholesky_resident(buf.handle, c_int64(n)))
