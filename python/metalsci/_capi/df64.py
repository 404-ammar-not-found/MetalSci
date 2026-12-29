from __future__ import annotations

from ctypes import c_int, c_int64, c_void_p
from operator import index
from types import MappingProxyType

import numpy as np

from .. import routing as _routing
from ._runtime import _bind, _f32, _ptr, lib, native_error

_bind("metal_df64_binop", c_int, _f32, _f32, _f32, c_int64, c_int)
_bind(
    "metal_df64_binop_resident",
    c_int,
    c_void_p,
    c_void_p,
    c_void_p,
    c_int64,
    c_int,
)
_bind("metal_df64_stencil3", c_int, _f32, _f32, _f32, c_int64, c_int)


def to_df64(x):
    """float64 array -> df64 limbs, shape (..., 2) float32. The residual is
    rounded to f32; the pair does not retain the full binary64 range or precision."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    hi = x.astype(np.float32)
    lo = (x - hi.astype(np.float64)).astype(np.float32)
    return np.ascontiguousarray(np.stack([hi, lo], axis=-1))


def from_df64(v):
    """df64 limbs -> float64 array."""
    v = np.asarray(v, dtype=np.float32)
    if not v.ndim or v.shape[-1] != 2:
        raise ValueError("expected trailing (hi, lo) pairs")
    return v[..., 0].astype(np.float64) + v[..., 1].astype(np.float64)


_DF64_OPS = MappingProxyType({"add": 0, "mul": 1, "div": 2})


def df64_binop(a, b, op: str = "add", device: str = "auto"):
    """Elementwise df64 arithmetic on float64 inputs; returns float64.

    ~48 bits of significand, against f32's 24 and f64's 53. This is a PRECISION
    feature: it is slower than doing the same work in float64 on the CPU. It exists
    because Metal has no `double` type at all, so a GPU-resident pipeline otherwise
    has no way to exceed f32 without round-tripping to the host.
    """
    if op not in _DF64_OPS:
        raise ValueError(
            f"unknown op {op!r}; expected one of {sorted(_DF64_OPS)}"
        )

    # HOST operands. The copies are ~41x the kernel, so this path never beats numpy
    # float64 on speed at any size -- `auto` routes it to the CPU, and the GPU is
    # worth asking for only when you specifically want the ~48-bit result computed
    # on-device. Use df64_binop_resident to get the speed.
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("df64 operands must have identical shapes")
    chosen = _routing.resolve(
        device, lambda: _routing.prefer_gpu_df64(a.size, resident=False)
    )
    if chosen == "cpu":
        return {"add": np.add, "mul": np.multiply, "div": np.divide}[op](a, b)

    av, bv = to_df64(a), to_df64(b)
    n = av.size // 2
    out = np.empty_like(av)
    rc = lib.metal_df64_binop(
        _ptr(av), _ptr(bv), _ptr(out), c_int64(n), c_int(_DF64_OPS[op])
    )
    if rc:
        raise RuntimeError(native_error(f"metal_df64_binop rc={rc}"))
    return from_df64(out)


def df64_binop_resident(bufA, bufB, bufOut, n: int, op: str = "add"):
    """Elementwise df64 arithmetic on already-resident DeviceBuffers holding
    interleaved (hi, lo) pairs. df64 moves 2x the bytes of f32 for the same element
    count, so the host copies dominate `df64_binop`; use this when data stays put."""
    if op not in _DF64_OPS:
        raise ValueError(
            f"unknown op {op!r}; expected one of {sorted(_DF64_OPS)}"
        )
    n = index(n)
    buffers = (bufA, bufB, bufOut)
    if not 0 <= n < 2**31 or any(
        not buf.handle or buf.nelem < 2 * n for buf in buffers
    ):
        raise ValueError(
            "expected live buffers with capacity for n limb pairs"
        )
    if bufOut.handle in (bufA.handle, bufB.handle):
        raise ValueError("df64 destination must not alias inputs")
    rc = lib.metal_df64_binop_resident(
        bufA.handle,
        bufB.handle,
        bufOut.handle,
        c_int64(n),
        c_int(_DF64_OPS[op]),
    )
    if rc:
        raise RuntimeError(native_error(f"metal_df64_binop_resident rc={rc}"))


def df64_stencil3(x, coef=(1.0, -2.0, 1.0), use_df64: bool = True):
    """3-point stencil out[i] = c0*x[i-1] + c1*x[i] + c2*x[i+1], zero boundaries."""
    n = int(np.asarray(x).size)
    cd = np.asarray(coef, dtype=np.float64)
    if cd.shape != (3,):
        raise ValueError("expected three stencil coefficients")
    if use_df64:
        # df64 kernel reads 3 (hi, lo) pairs; f32 kernel reads 3 plain floats. Passing
        # the df64 layout to the f32 kernel would silently feed it [hi0, lo0, hi1] --
        # i.e. the wrong coefficients -- and the comparison would flatter df64 by
        # orders of magnitude. Keep the two layouts strictly separate.
        cv = to_df64(cd)
        xv = to_df64(x)
    else:
        cv = np.ascontiguousarray(cd, dtype=np.float32)
        xv = np.ascontiguousarray(x, dtype=np.float32)
    out = np.empty_like(xv)
    rc = lib.metal_df64_stencil3(
        _ptr(xv), _ptr(out), _ptr(cv), c_int64(n), c_int(1 if use_df64 else 0)
    )
    if rc:
        raise RuntimeError(native_error(f"metal_df64_stencil3 rc={rc}"))
    return from_df64(out) if use_df64 else out.astype(np.float64)
