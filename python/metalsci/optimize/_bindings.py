"""Lazy Metal fit signatures; keep model selection in the Python wrappers."""

from ctypes import c_float, c_int, c_int64
from functools import cache

from .._capi._runtime import _bind, _f32, _i32

# Grid, data, start, parameters, RSS/residuals, status, iterations, batch, samples.
_FIT_PREFIX = (_f32, _f32, _f32, _f32, _f32, _i32, _i32, c_int64, c_int64)
_CURVE_ARGS = (*_FIT_PREFIX, c_int, c_int)  # parameter count, iteration limit


@cache
def curve(peaks: bool):
    name = "metal_fit_peaks_f32" if peaks else "metal_curve_fit_f32"
    return _bind(name, c_int, *_CURVE_ARGS)


@cache
def loss():
    return _bind(
        "metal_fit_loss_f32",
        c_int,
        *_CURVE_ARGS,
        c_int,
        _f32,
        _f32,
        _f32,
        c_int,
        c_int,
        c_float,
        _f32,
    )


@cache
def multi_peak():
    # Private entry in src/capi/optimize/capi_multi_peak.mm: peaks, model, background, limit.
    return _bind(
        "metal_multi_peak_f32", c_int, *_FIT_PREFIX, c_int, c_int, c_int, c_int
    )
