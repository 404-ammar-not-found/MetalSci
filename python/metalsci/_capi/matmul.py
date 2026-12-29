from __future__ import annotations

import ctypes
import operator
from ctypes import POINTER, c_int, c_int64, c_void_p

import numpy as np

from .._validation import matrix_product
from ._runtime import _bind, _c_f32, _f32, _ptr, lib, native_error
from .buffers import DeviceBuffer

_HOST = (_f32, _f32, _f32, c_int64, c_int64, c_int64)
_RESIDENT = (c_void_p, c_void_p, c_void_p, c_int64, c_int64, c_int64)
_bind("metal_matmul_f32", c_int, *_HOST)
_bind("metal_mps_matmul_f32", c_int, *_HOST)
_bind("metal_cpu_matmul_f32", None, *_HOST)
_bind("metal_matmul_auto_f32", c_int, *_HOST, POINTER(c_int))
_bind("metal_matmul_resident", c_int, *_RESIDENT)
_bind("metal_mps_matmul_resident", c_int, *_RESIDENT)


_bmm = _bind("metal_bmm_f32", c_int, *_RESIDENT, c_int64)


def batched_product(a, b, out, batch, m, k, n):
    if _bmm(a.handle, b.handle, out.handle, batch, m, k, n):
        raise RuntimeError("MPS batched product failed")


def _matmul2d(fn, a, b, *, used=None):
    """Validate host matrices before passing raw pointers to the C ABI."""
    a, b = _c_f32(a), _c_f32(b)
    m, k, n = matrix_product(a.shape, b.shape)
    c = np.empty((m, n), dtype=np.float32)
    extra = () if used is None else (ctypes.byref(used),)
    rc = fn(
        _ptr(a), _ptr(b), _ptr(c), c_int64(m), c_int64(k), c_int64(n), *extra
    )
    if rc:  # The CPU function returns void; Metal and auto return a status.
        raise RuntimeError(native_error(f"{fn.__name__} failed (rc={rc})"))
    return c


def matmul(a, b):
    return _matmul2d(lib.metal_matmul_f32, a, b)


def matmul_mps(a, b):
    return _matmul2d(lib.metal_mps_matmul_f32, a, b)


def matmul_cpu(a, b) -> np.ndarray:
    """Multiply two host matrices with Accelerate, returning a NumPy f32 matrix."""
    return _matmul2d(lib.metal_cpu_matmul_f32, a, b)


def matmul_auto(a, b, return_backend: bool = False):
    used = c_int(0)
    c = _matmul2d(lib.metal_matmul_auto_f32, a, b, used=used)
    if return_backend:
        return c, ("gpu" if used.value else "cpu")
    return c


def _resident_product(fn, A, B, C, M, K, N):
    m, k, n = operator.index(M), operator.index(K), operator.index(N)
    if min(m, k, n) <= 0:
        raise ValueError("matrix dimensions must be positive")
    for name, buf, size in (("A", A, m * k), ("B", B, k * n), ("C", C, m * n)):
        if not isinstance(buf, DeviceBuffer):
            raise TypeError(f"{name} must be a DeviceBuffer")
        if not buf.handle:
            raise RuntimeError(f"{name} has been freed")
        if buf.nelem < size:
            raise ValueError(f"{name} needs {size} elements, got {buf.nelem}")
    if C.handle in (A.handle, B.handle):
        raise ValueError("output must not alias either input")
    rc = fn(A.handle, B.handle, C.handle, c_int64(m), c_int64(k), c_int64(n))
    if rc:
        raise RuntimeError(native_error(f"{fn.__name__} failed (rc={rc})"))


def matmul_resident(A, B, C, M, K, N):
    """C = A @ B on GPU-resident DeviceBuffers (our tiled MSL kernel). No copies."""
    _resident_product(lib.metal_matmul_resident, A, B, C, M, K, N)


def matmul_resident_mps(A, B, C, M, K, N):
    """C = A @ B on GPU-resident DeviceBuffers via MPS (Apple's tuned kernel)."""
    _resident_product(lib.metal_mps_matmul_resident, A, B, C, M, K, N)
