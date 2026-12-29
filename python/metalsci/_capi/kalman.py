"""One synchronous Metal dispatch for a batch of Kalman state histories."""

from ctypes import c_int

import numpy as np

from .._validation import require_finite
from ..errors import ExecutionError, ShapeError
from ._runtime import _bind, _c_f32, _f32, _ptr, native_error

_scan = _bind("metal_kalman", c_int, *([c_int] * 5 + [_f32] * 5))


def scan(a, gain, observations, initial):
    steps, batch, m = observations.shape
    n = initial.shape[-1]
    schedules = a.shape[1] if a.ndim == 4 else 1
    inputs = [_c_f32(x) for x in (a, gain, observations, initial)]
    for x in inputs:
        require_finite(x, "Metal filter inputs")
    states = np.empty((steps, batch, n), np.float32)
    status = _scan(
        steps, batch, n, m, schedules, *map(_ptr, inputs), _ptr(states)
    )
    if status == 2:
        raise ShapeError(native_error("invalid Metal Kalman dimensions"))
    if status:
        raise ExecutionError(native_error("Metal Kalman scan failed"))
    return states
