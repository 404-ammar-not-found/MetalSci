"""metalsci.repro — bitwise-reproducible f32 reductions on the Apple GPU.

Every function returns the CORRECTLY ROUNDED exact result (one round-to-nearest-
even of an exact integer superaccumulator), so the bits do not depend on thread
count, threadgroup size, input order or batch split, and GPU == CPU bitwise:

    metalsci.repro.sum(x)                 # f32 scalar
    metalsci.repro.dot(x, y)
    metalsci.repro.gemv(A, x)             # y = A @ x, each row a repro dot
    metalsci.repro.sum_axis0(a)           # column sums of a 2-D array
    metalsci.repro.residual(A, x, b)      # f64 r = b - A x, df64-accurate

`device="gpu"` (default) or `"cpu"` (the C++ reference; identical bits).
`groups`/`tg` set the GPU launch shape (0 = default) — they exist so tests can
show they do not matter. Design: docs/features/numerics/REPRODUCIBLE_REDUCTIONS.md.

The native library is loaded on first use, not at import.
"""

from __future__ import annotations

import ctypes
from ctypes import POINTER, c_double, c_float, c_int, c_int64
from functools import cache

import numpy as np

from ._capi._runtime import native_error

__all__ = (
    "sum",
    "dot",
    "gemv",
    "sum_axis0",
    "residual",
    "sum_resident",
    "dot_resident",
)

_DEVICES = ("gpu", "cpu")


@cache
def _lib():
    """Bind the reduction C ABI (include/metalsci/capi/metal_capi_repro.h) lazily."""
    from ._capi._runtime import _bind, lib

    f32p, f64p = POINTER(c_float), POINTER(c_double)
    sigs = {
        "metal_repro_sum_f32": [f32p, c_int64, c_int, c_int, f32p],
        "metal_repro_dot_f32": [f32p, f32p, c_int64, c_int, c_int, f32p],
        "metal_repro_gemv_f32": [
            f32p,
            f32p,
            f32p,
            c_int64,
            c_int64,
            c_int,
            c_int,
        ],
        "metal_repro_sum_axis0_f32": [
            f32p,
            f32p,
            c_int64,
            c_int64,
            c_int,
            c_int,
        ],
        "metal_repro_residual_f64": [
            f64p,
            f64p,
            f64p,
            f64p,
            c_int64,
            c_int,
            c_int,
        ],
        "metal_repro_sum_resident": [
            ctypes.c_void_p,
            c_int64,
            c_int,
            c_int,
            f32p,
        ],
        "metal_repro_dot_resident": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            c_int64,
            c_int,
            c_int,
            f32p,
        ],
        "metal_repro_sum_cpu_f32": [f32p, c_int64, f32p],
        "metal_repro_dot_cpu_f32": [f32p, f32p, c_int64, f32p],
        "metal_repro_gemv_cpu_f32": [f32p, f32p, f32p, c_int64, c_int64],
        "metal_repro_residual_cpu_f64": [f64p, f64p, f64p, f64p, c_int64],
    }
    for name, args in sigs.items():
        _bind(name, c_int, *args)
    return lib


def _check(rc: int, what: str):
    if rc == 0:
        return
    if rc == 2:
        raise ValueError(native_error(f"{what}: invalid argument (rc=2)"))
    if rc == 3:
        raise RuntimeError(
            native_error(f"{what}: no Metal GPU available (rc=3)")
        )
    raise RuntimeError(f"{what}: failed (rc={rc})")


def _f32(x, ndim=None):
    a = np.asarray(x)
    if a.dtype != np.float32:
        if (
            a.dtype.kind == "f"
            and a.size
            and np.any(np.isfinite(a) & (a.astype(np.float32) != a))
        ):
            raise TypeError(
                f"metalsci.repro expects float32 data; {a.dtype} would be rounded "
                "(cast explicitly with x.astype(np.float32))"
            )
        a = a.astype(np.float32)
    a = np.ascontiguousarray(a)
    if ndim is not None and a.ndim != ndim:
        raise ValueError(f"expected a {ndim}-D array, got shape {a.shape}")
    return a


def _p(a, t=c_float):
    return a.ctypes.data_as(POINTER(t))


def _dev(device):
    if device not in _DEVICES:
        raise ValueError(f"device must be one of {_DEVICES}, got {device!r}")
    return device


def sum(x, *, device: str = "gpu", groups: int = 0, tg: int = 0) -> np.float32:
    """Correctly rounded exact sum of all elements of a float32 array."""
    lib = _lib()
    a = _f32(x).ravel()
    out = c_float()
    if _dev(device) == "cpu":
        rc = lib.metal_repro_sum_cpu_f32(_p(a), a.size, ctypes.byref(out))
    else:
        rc = lib.metal_repro_sum_f32(
            _p(a), a.size, int(groups), int(tg), ctypes.byref(out)
        )
    _check(rc, "repro.sum")
    return np.float32(out.value)


def dot(
    x, y, *, device: str = "gpu", groups: int = 0, tg: int = 0
) -> np.float32:
    """Correctly rounded exact dot product of two equal-length float32 vectors."""
    lib = _lib()
    a, b = _f32(x).ravel(), _f32(y).ravel()
    if a.size != b.size:
        raise ValueError(f"length mismatch: {a.size} vs {b.size}")
    out = c_float()
    if _dev(device) == "cpu":
        rc = lib.metal_repro_dot_cpu_f32(
            _p(a), _p(b), a.size, ctypes.byref(out)
        )
    else:
        rc = lib.metal_repro_dot_f32(
            _p(a), _p(b), a.size, int(groups), int(tg), ctypes.byref(out)
        )
    _check(rc, "repro.dot")
    return np.float32(out.value)


def gemv(
    A, x, *, device: str = "gpu", groups: int = 0, tg: int = 0
) -> np.ndarray:
    """y = A @ x (A [M,N] float32), each y[i] a correctly rounded exact dot."""
    lib = _lib()
    A, x = _f32(A, 2), _f32(x, 1)
    M, N = A.shape
    if x.size != N:
        raise ValueError(f"shape mismatch: A {A.shape} @ x {x.shape}")
    y = np.empty(M, np.float32)
    if _dev(device) == "cpu":
        rc = lib.metal_repro_gemv_cpu_f32(_p(A), _p(x), _p(y), M, N)
    else:
        rc = lib.metal_repro_gemv_f32(
            _p(A), _p(x), _p(y), M, N, int(groups), int(tg)
        )
    _check(rc, "repro.gemv")
    return y


def sum_axis0(a, *, groups: int = 0, tg: int = 0) -> np.ndarray:
    """Column sums of a 2-D float32 array, each correctly rounded (GPU)."""
    lib = _lib()
    a = _f32(a, 2)
    M, N = a.shape
    out = np.empty(N, np.float32)
    _check(
        lib.metal_repro_sum_axis0_f32(
            _p(a), _p(out), M, N, int(groups), int(tg)
        ),
        "repro.sum_axis0",
    )
    return out


def residual(
    A, x, b, *, device: str = "gpu", groups: int = 0, tg: int = 0
) -> np.ndarray:
    """r = b - A x for square float64 A, reproducible and df64-accurate.

    A, x and b are split to df64 (hi = f32(v), lo = f32(v - hi)); every product is
    exact and each row is rounded once to df64, so r is within ~2^-48 relative of
    the exact residual of the df64-represented inputs, and its bits are independent
    of the launch shape and of column order. Raises ValueError if a finite input is
    outside f32's exponent range (scale by a power of two first).
    """
    lib = _lib()
    A = np.ascontiguousarray(A, dtype=np.float64)
    x = np.ascontiguousarray(x, dtype=np.float64).ravel()
    b = np.ascontiguousarray(b, dtype=np.float64).ravel()
    if (
        A.ndim != 2
        or A.shape[0] != A.shape[1]
        or x.size != A.shape[0]
        or b.size != A.shape[0]
    ):
        raise ValueError(
            f"expected square A [n,n], x [n], b [n]; got {A.shape}, {x.shape}, {b.shape}"
        )
    n = A.shape[0]
    out = np.empty(n, np.float64)
    if _dev(device) == "cpu":
        rc = lib.metal_repro_residual_cpu_f64(
            _p(A, c_double),
            _p(x, c_double),
            _p(b, c_double),
            _p(out, c_double),
            n,
        )
    else:
        rc = lib.metal_repro_residual_f64(
            _p(A, c_double),
            _p(x, c_double),
            _p(b, c_double),
            _p(out, c_double),
            n,
            int(groups),
            int(tg),
        )
    _check(rc, "repro.residual")
    return out


def sum_resident(buf, n: int, *, groups: int = 0, tg: int = 0) -> np.float32:
    """repro sum of an already-resident metalsci.DeviceBuffer (no host copy)."""
    out = c_float()
    _check(
        _lib().metal_repro_sum_resident(
            buf.handle, int(n), int(groups), int(tg), ctypes.byref(out)
        ),
        "repro.sum_resident",
    )
    return np.float32(out.value)


def dot_resident(
    xbuf, ybuf, n: int, *, groups: int = 0, tg: int = 0
) -> np.float32:
    """repro dot of two resident DeviceBuffers."""
    out = c_float()
    _check(
        _lib().metal_repro_dot_resident(
            xbuf.handle,
            ybuf.handle,
            int(n),
            int(groups),
            int(tg),
            ctypes.byref(out),
        ),
        "repro.dot_resident",
    )
    return np.float32(out.value)
