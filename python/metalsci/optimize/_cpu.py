"""Native host-only Gaussian and exponential fitters."""

import math
from contextvars import ContextVar
from ctypes import POINTER, c_double, c_float, c_int, c_int32, c_int64
from functools import cache

import numpy as np

from .._capi._runtime import _bind, _ptr_i32, native_error
from ._result import FitResult

# Only populated inside use_fit_profile; no file access or probes on the fit path.
_profile = ContextVar("fit_profile", default=None)


def prefer_cpu(model, batch, samples, max_iter=40, automatic=False):
    profile = _profile.get()
    if profile is not None:
        choice = profile.get((model, batch, samples, max_iter, automatic))
        if choice is not None:
            return choice == "cpu"
    # Warm public-API timings, not resident GPU timings. See CPU_FIT_ROUTING.md.
    return samples <= 256 or (
        samples <= 512 and (model == "gaussian" or batch <= 32)
    )


@cache
def _native(double):
    ptr = POINTER(c_double if double else c_float)
    name = "metal_cpu_curve_fit_f64" if double else "metal_cpu_curve_fit_f32"
    fn = _bind(
        name,
        c_int,
        *([ptr] * 5),
        POINTER(c_int32),
        POINTER(c_int32),
        c_int64,
        c_int64,
        c_int,
        c_int,
    )
    return fn, ptr


def cpu_fit(x, y, initial, limit, precision):
    shape, samples = y.shape[:-1], y.shape[-1]
    batch = math.prod(shape)
    if batch * samples > 2**31 - 1 or samples > 2**30:
        raise ValueError("oversized batch")
    double = precision == "f64"
    dtype = np.float64 if double else np.float32
    x, y, initial = (
        np.require(a, dtype=dtype, requirements=["C", "A"])
        for a in (x, y, initial)
    )
    params = np.empty_like(initial)
    rss = np.empty(shape, dtype)
    status = np.empty(shape, np.int32)
    iterations = np.empty_like(status)
    fn, ptr = _native(double)
    arrays = (x, y, initial, params, rss)
    rc = fn(
        *(a.ctypes.data_as(ptr) for a in arrays),
        _ptr_i32(status),
        _ptr_i32(iterations),
        batch,
        samples,
        initial.shape[-1],
        limit,
    )
    if rc:
        raise RuntimeError(native_error(f"CPU curve fitting failed (rc={rc})"))
    return FitResult(
        params, rss, status, iterations, backend="cpu", objective=rss
    )
