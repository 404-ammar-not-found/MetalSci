"""Pack float32 fit buffers and call the selected Metal kernel."""

import math

import numpy as np

from .._capi._runtime import _ptr, _ptr_i32
from ._bindings import curve as _native, loss as _native_loss
from ._result import FitResult


def metal_fit(
    model,
    x,
    y,
    initial,
    max_iter,
    weights=None,
    box=None,
    covariance=False,
    absolute=False,
    loss="linear",
    f_scale=1.0,
):
    shape, n, limit = y.shape[:-1], initial.shape[-1], max_iter
    batch, samples = math.prod(shape), y.shape[-1]
    if batch * max(samples, 36 if covariance else 32) > 2**31 - 1:
        raise ValueError("oversized batch")
    x, y, initial = (np.ascontiguousarray(a, dtype=np.float32) for a in (x, y, initial))
    params = np.empty_like(initial)
    rss = np.empty(shape, np.float32)
    status = np.empty(shape, np.int32)
    iterations = np.empty_like(status)
    args = (
        _ptr(x),
        _ptr(y),
        _ptr(initial),
        _ptr(params),
        _ptr(rss),
        _ptr_i32(status),
        _ptr_i32(iterations),
        batch,
        samples,
        n,
        limit,
    )
    cov = None
    objective = rss
    if box is None:
        rc = _native(model in ("lorentzian", "gaussian2d"))(*args)
    else:
        objective = np.empty_like(rss)
        fn = _native_loss()
        if weights is not None:
            weights = np.ascontiguousarray(weights, np.float32)
            if not np.isfinite(weights).all():
                raise ValueError("weights overflow float32")
        if covariance:
            cov = np.empty(shape + (n, n), np.float32)
        rc = fn(
            *args,
            model == "lorentzian",
            None if weights is None else _ptr(weights),
            _ptr(box),
            None if cov is None else _ptr(cov),
            absolute,
            ("linear", "huber", "soft_l1").index(loss),
            1.0 if loss == "linear" else f_scale,
            _ptr(objective),
        )
    if rc:
        raise RuntimeError(f"Metal curve fitting failed (rc={rc})")
    return FitResult(params, rss, status, iterations, covariance=cov, objective=objective)
