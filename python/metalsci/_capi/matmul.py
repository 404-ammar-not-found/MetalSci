from __future__ import annotations

import ctypes
from ctypes import c_void_p, c_int, c_int64, POINTER

import numpy as np

from ._runtime import lib, _f32, _c_f32, _ptr

for _name in ("metal_matmul_f32", "metal_mps_matmul_f32", "metal_cpu_matmul_f32"):
    _fn = getattr(lib, _name)
    _fn.argtypes = [_f32, _f32, _f32, c_int64, c_int64, c_int64]
    _fn.restype = c_int if _name != "metal_cpu_matmul_f32" else None

lib.metal_matmul_auto_f32.argtypes = [_f32, _f32, _f32, c_int64, c_int64, c_int64,
                                      POINTER(c_int)]
lib.metal_matmul_auto_f32.restype = c_int

# resident matmul on DeviceBuffer handles (all c_void_p -> MUST be typed, else ctypes
# truncates 64-bit handles to int and segfaults).
lib.metal_matmul_resident.argtypes = [c_void_p, c_void_p, c_void_p, c_int64, c_int64, c_int64]
lib.metal_matmul_resident.restype = c_int
lib.metal_mps_matmul_resident.argtypes = [c_void_p, c_void_p, c_void_p, c_int64, c_int64, c_int64]
lib.metal_mps_matmul_resident.restype = c_int


def _matmul2d(fn, a, b):
    a = _c_f32(a); b = _c_f32(b)
    M, K = a.shape; K2, N = b.shape
    assert K == K2, f"inner dim mismatch {a.shape} @ {b.shape}"
    c = np.empty((M, N), dtype=np.float32)
    fn(_ptr(a), _ptr(b), _ptr(c), c_int64(M), c_int64(K), c_int64(N))
    return c


def matmul(a, b):     return _matmul2d(lib.metal_matmul_f32, a, b)
def matmul_mps(a, b): return _matmul2d(lib.metal_mps_matmul_f32, a, b)
def matmul_cpu(a, b): return _matmul2d(lib.metal_cpu_matmul_f32, a, b)


def matmul_auto(a, b, return_backend: bool = False):
    a = _c_f32(a); b = _c_f32(b)
    M, K = a.shape; K2, N = b.shape
    c = np.empty((M, N), dtype=np.float32)
    used = c_int(0)
    lib.metal_matmul_auto_f32(_ptr(a), _ptr(b), _ptr(c),
                              c_int64(M), c_int64(K), c_int64(N), ctypes.byref(used))
    if return_backend:
        return c, ("gpu" if used.value else "cpu")
    return c


def matmul_resident(A, B, C, M, K, N):
    """C = A @ B on GPU-resident DeviceBuffers (our tiled MSL kernel). No copies."""
    rc = lib.metal_matmul_resident(A.handle, B.handle, C.handle,
                                   c_int64(M), c_int64(K), c_int64(N))
    if rc:
        raise RuntimeError(f"metal_matmul_resident rc={rc}")


def matmul_resident_mps(A, B, C, M, K, N):
    """C = A @ B on GPU-resident DeviceBuffers via MPS (Apple's tuned kernel)."""
    rc = lib.metal_mps_matmul_resident(A.handle, B.handle, C.handle,
                                       c_int64(M), c_int64(K), c_int64(N))
    if rc:
        raise RuntimeError(f"metal_mps_matmul_resident rc={rc}")
