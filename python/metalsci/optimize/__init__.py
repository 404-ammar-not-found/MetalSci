"""Batched nonlinear least squares for shared sample grids."""
from __future__ import annotations

from ctypes import POINTER, c_float, c_int, c_int32, c_int64
from dataclasses import dataclass
from functools import cache
import math
import operator
from typing import Any

import numpy as np

from .._capi._runtime import lib, _ptr, _ptr_i32
from ._models import MODELS, despike, estimate, layout, real

from ._peaks import PeakFitResult, fit_peaks

__all__ = ["curve_fit", "FitResult", "fit_peaks", "PeakFitResult"]


@dataclass(frozen=True)
class FitResult:
    """Per-curve arrays in the input backend. Only use rows with converged=True.

    rss is unweighted. objective is twice SciPy cost (weighted, loss-adjusted).
    iterations counts accepted and rejected
    proposals. status: 0 converged, 1 iteration limit, 2 invalid input/arithmetic,
    3 flat data or rank loss, 4 stalled. Failed rows may retain initial parameters.
    """
    params: Any
    rss: Any
    status: Any
    iterations: Any
    backend: str = 'metal'
    covariance: Any = None
    objective: Any = None

    @property
    def stderr(self):
        if self.covariance is None:
            return None
        return np.sqrt(np.diagonal(self.covariance, axis1=-2, axis2=-1))

    @property
    def converged(self):
        return self.status == 0


def _dimensions(model, x, y, initial, max_iter):
    if model not in ('gaussian', 'exponential'):
        raise ValueError("model must be 'gaussian' or 'exponential'")
    n = 4 if model == 'gaussian' else 3
    limit = operator.index(max_iter)
    if not 1 <= limit <= 256:
        raise ValueError('max_iter must be in [1, 256]')
    if x.ndim != 1 or x.size < n or y.ndim < 1 or y.shape[-1] != x.size:
        raise ValueError(f'x must be [samples] and y [..., samples], with samples >= {n}')
    shape = y.shape[:-1]
    if not initial.ndim or initial.shape[-1] != n:
        raise ValueError(f'initial must have {n} parameters per curve')
    batch = math.prod(shape)
    if batch < 1 or batch*max(x.size, 32) > 2**31-1:
        raise ValueError('empty or oversized batch')
    return shape, batch, n, limit


@cache
def _native(peaks):
    fn = lib.metal_fit_peaks_f32 if peaks else lib.metal_curve_fit_f32
    fn.argtypes = [POINTER(c_float)]*5 + [POINTER(c_int32)]*2 + [c_int64, c_int64, c_int, c_int]
    fn.restype = c_int
    return fn


def curve_fit(model, x, y, initial=None, *, max_iter=40, backend=None, precision=None,
              weights=None, loss='linear', f_scale=1., bounds=None,
              covariance=False, absolute_sigma=False):
    """Fit independent traces. See docs/features/CURVE_FITTING.md for model conventions.

    A single shared grid x and y[..., samples], or (x_axis, y_axis) and
    y[..., height, width] for gaussian2d. Omit initial for built-in estimates.
    Custom model(x, *params) needs initial. Weights are inverse variances.
    By default use Metal for built-in linear-loss fits, SciPy for custom models
    or robust losses, and hybrid for precision='refined'. Explicit 'auto' also
    considers native CPU for plain host fits without a precision override.
    See optimize.calibration.use_fit_profile for opt-in measured routing.
    'cpu' supports Gaussian and exponential fits in f32 (default) or f64.
    Metal also supports Huber and soft_l1 on built-ins when requested via
    backend='metal' or precision='f32'. Explicit solvers never fall back.
    """
    if backend not in (None, 'auto', 'cpu', 'metal', 'scipy', 'hybrid'):
        raise ValueError('unknown backend')
    if precision not in (None, 'f32', 'f64', 'refined'):
        raise ValueError('precision must be f32, f64 or refined')
    max_iter = operator.index(max_iter)
    if not 1 <= max_iter <= 256:
        raise ValueError('max_iter must be in [1, 256]')
    custom = callable(model)
    if not custom and model not in MODELS:
        raise ValueError(f'unknown model: {model}')
    if custom and initial is None:
        raise ValueError('custom models require initial parameters')
    from ._advanced import validate_loss
    f_scale = validate_loss(loss, f_scale, covariance)
    raw_y = real(y)
    x, y = layout(model, x, raw_y)
    automatic = initial is None
    if not automatic:
        initial = real(initial)
        if not initial.ndim or not initial.shape[-1]:
            raise ValueError('expected a parameter vector')
    n, positive = (initial.shape[-1], ()) if custom else MODELS[model]
    if y.size == 0 or x.shape[-1] < n:
        raise ValueError('not enough samples')
    if not np.isfinite(x).all():
        raise ValueError('x must be finite')
    if automatic:
        # Limit temporary sample-sized arrays for large stacks of images/traces.
        rows = y.reshape(-1, y.shape[-1])
        chunk = max(1, 1_000_000 // y.shape[-1])
        initial = np.empty((len(rows), n))
        for i in range(0, len(rows), chunk):
            data = rows[i:i+chunk]
            if loss in ('huber', 'soft_l1'):
                data = despike(model, x, data)
            initial[i:i+chunk] = estimate(model, x, data)
        initial = initial.reshape(y.shape[:-1]+(n,))
    if initial.shape[-1] != n:
        raise ValueError(f'expected {n} parameters')
    initial = np.broadcast_to(initial, y.shape[:-1]+(n,))
    advanced = custom or loss != 'linear'
    options = model == 'voigt' or covariance or weights is not None or bounds is not None
    if absolute_sigma and not covariance:
        raise ValueError('absolute_sigma requires covariance=True')
    requested = {'f32': 'metal', 'f64': 'scipy', 'refined': 'hybrid'}.get(precision)
    plain = not advanced and not options and model in ('gaussian', 'exponential')
    if backend == 'auto' and plain and precision is None:
        from ._cpu import prefer_cpu
        if prefer_cpu(model, math.prod(y.shape[:-1]), y.shape[-1], max_iter, automatic):
            backend = 'cpu'
    if backend in (None, 'auto'):
        backend = requested or ('scipy' if advanced else 'metal')
    if backend == 'cpu':
        if not plain or precision == 'refined':
            raise ValueError('cpu supports only plain gaussian and exponential fits in f32 or f64')
        from ._cpu import cpu_fit
        return cpu_fit(x, y, initial, max_iter, precision)
    if requested and backend != requested:
        raise ValueError('backend and precision disagree')
    if backend == 'metal' and not custom and loss in ('huber', 'soft_l1'):
        if not float(np.finfo(np.float32).tiny) <= f_scale <= float(np.finfo(np.float32).max):
            raise ValueError('f_scale must be a positive normal float32')
        options = True
    elif advanced and backend != 'scipy':
        raise ValueError('this model or option requires backend="scipy"')
    if backend == 'hybrid' and (options or model not in ('gaussian', 'exponential')):
        raise ValueError('hybrid supports plain gaussian and exponential only')
    if backend == 'scipy' or options:
        w = None
        if weights is not None or backend == 'scipy':
            w = np.broadcast_to(real(1. if weights is None else weights).astype(float), raw_y.shape).reshape(y.shape)
        if w is not None and (not np.isfinite(w).all() or np.any(w < 0)):
            raise ValueError('weights must be finite and nonnegative')
        lower, upper = bounds if bounds is not None else (-np.inf, np.inf)
        lo, hi = [np.broadcast_to(real(a), (n,)).astype(float) for a in (lower, upper)]
        if positive:
            lo[list(positive)] = np.maximum(lo[list(positive)], np.finfo(float).tiny)
        if not np.all(lo < hi):
            raise ValueError('each lower bound must be less than its upper bound')
        if backend == 'metal':
            box = np.array([lo, hi], dtype=np.float32)
            box[0, list(positive)] = np.maximum(box[0, list(positive)], 1e-37)
            if np.any(np.isfinite([lo, hi]) & ~np.isfinite(box)):
                raise ValueError('bounds overflow float32')
            if not np.all(box[0] < box[1]):
                raise ValueError('bounds collapse at float32 precision')
            if automatic:
                initial = np.clip(initial, *box)
            return _metal(model, x, y, initial, max_iter, w, box, covariance, absolute_sigma,
                          loss, f_scale)
        from ._advanced import scipy_fit
        return scipy_fit(model, x, y, initial, max_iter, w, loss, f_scale, (lo, hi),
                         covariance, absolute_sigma, automatic)
    result = _metal(model, x, y, initial, max_iter)
    if backend == 'hybrid':
        from ._advanced import polish
        return polish(model, x, y, result)
    return result


def _metal(model, x, y, initial, max_iter, weights=None, box=None, covariance=False,
           absolute=False, loss='linear', f_scale=1.):
    shape, n, limit = y.shape[:-1], initial.shape[-1], max_iter
    batch, samples = math.prod(shape), y.shape[-1]
    if batch*max(samples, 36 if covariance else 32) > 2**31-1:
        raise ValueError('oversized batch')
    x, y, initial = (np.ascontiguousarray(a, dtype=np.float32) for a in (x, y, initial))
    params = np.empty_like(initial)
    rss = np.empty(shape, np.float32)
    status = np.empty(shape, np.int32)
    iterations = np.empty_like(status)
    args = (_ptr(x), _ptr(y), _ptr(initial), _ptr(params), _ptr(rss),
            _ptr_i32(status), _ptr_i32(iterations), batch, samples, n, limit)
    cov = None
    objective = rss
    if box is None:
        rc = _native(model in ('lorentzian', 'gaussian2d'))(*args)
    else:
        objective = np.empty_like(rss)
        fn = lib.metal_fit_loss_f32
        fn.argtypes = (_native(False).argtypes + [c_int] + [POINTER(c_float)]*3 +
                       [c_int, c_int, c_float, POINTER(c_float)])
        fn.restype = c_int
        if weights is not None:
            weights = np.ascontiguousarray(weights, np.float32)
            if not np.isfinite(weights).all():
                raise ValueError('weights overflow float32')
        if covariance:
            cov = np.empty(shape+(n,n), np.float32)
        rc = fn(*args, model == 'lorentzian', None if weights is None else _ptr(weights),
                _ptr(box), None if cov is None else _ptr(cov), absolute,
                ('linear', 'huber', 'soft_l1').index(loss),
                1. if loss == 'linear' else f_scale, _ptr(objective))
    if rc:
        raise RuntimeError(f'Metal curve fitting failed (rc={rc})')
    return FitResult(params, rss, status, iterations, covariance=cov, objective=objective)
