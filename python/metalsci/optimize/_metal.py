"""Pack float32 fit buffers and call the selected Metal kernel."""

import math

import numpy as np

from .._capi._runtime import _ptr, _ptr_i32, native_error
from ._bindings import curve as _native
from ._bindings import loss as _native_loss
from ._models import MODELS
from ._policy import _LINEAR, _Loss
from ._result import FitResult


def extended_metal_fit(
    model,
    x,
    y,
    initial,
    max_iter,
    weights,
    loss,
    scale,
    bounds,
    covariance,
    absolute_sigma,
    automatic,
):
    """Convert validated host bounds to the representable Metal search box."""
    _, positive = MODELS[model]
    bounds64 = np.stack(bounds)
    box = bounds64.astype(np.float32)
    box[0, list(positive)] = np.maximum(box[0, list(positive)], 1e-37)
    if np.any(np.isfinite(bounds64) & ~np.isfinite(box)):
        raise ValueError("bounds overflow float32")
    if not np.all(box[0] < box[1]):
        raise ValueError("bounds collapse at float32 precision")
    if automatic:
        initial = np.clip(initial, *box)
    return metal_fit(
        model,
        x,
        y,
        initial,
        max_iter,
        weights,
        box,
        covariance,
        absolute_sigma,
        loss,
        scale,
    )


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
    loss: _Loss = _LINEAR,
    f_scale=1.0,
):
    shape, n = y.shape[:-1], initial.shape[-1]
    batch, samples = math.prod(shape), y.shape[-1]
    if batch * max(samples, 36 if covariance else 32) > 2**31 - 1:
        raise ValueError("oversized batch")
    x, y, initial = (
        np.ascontiguousarray(a, dtype=np.float32) for a in (x, y, initial)
    )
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
        max_iter,
    )
    cov = None
    objective = rss
    if box is None:
        rc = _native(model in ("lorentzian", "gaussian2d"))(*args)
    else:
        objective = np.empty_like(rss)
        if loss.metal_code is None:
            raise ValueError("unsupported Metal loss")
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
            loss.metal_code,
            f_scale if loss.robust else 1.0,
            _ptr(objective),
        )
    if rc:
        raise RuntimeError(
            native_error(f"Metal curve fitting failed (rc={rc})")
        )
    return FitResult(
        params, rss, status, iterations, covariance=cov, objective=objective
    )
