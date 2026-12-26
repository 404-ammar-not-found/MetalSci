"""Host curve fitting: normalize inputs, select a solver, then dispatch."""

from __future__ import annotations

import operator

import numpy as np

from .._validation import require_finite
from ._policy import _select_backend
from ._metal import metal_fit
from ._models import MODELS, despike, estimate, layout, real
from ._result import FitResult


def curve_fit(
    model,
    x,
    y,
    initial=None,
    *,
    max_iter=40,
    backend=None,
    precision=None,
    weights=None,
    loss="linear",
    f_scale=1.0,
    bounds=None,
    covariance=False,
    absolute_sigma=False,
) -> FitResult:
    """Fit independent traces. See docs/features/optimize/CURVE_FITTING.md for model conventions.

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
    if backend not in (None, "auto", "cpu", "metal", "scipy", "hybrid"):
        raise ValueError("unknown backend")
    if precision not in (None, "f32", "f64", "refined"):
        raise ValueError("precision must be f32, f64 or refined")
    max_iter = operator.index(max_iter)
    if not 1 <= max_iter <= 256:
        raise ValueError("max_iter must be in [1, 256]")
    custom = callable(model)
    if not custom and model not in MODELS:
        raise ValueError(f"unknown model: {model}")
    if custom and initial is None:
        raise ValueError("custom models require initial parameters")
    from ._advanced import validate_loss

    f_scale = validate_loss(loss, f_scale, covariance)
    raw_y = real(y)
    x, y = layout(model, x, raw_y)
    automatic = initial is None
    if not automatic:
        initial = real(initial)
        if not initial.ndim or not initial.shape[-1]:
            raise ValueError("expected a parameter vector")
    n, positive = (initial.shape[-1], ()) if custom else MODELS[model]
    if y.size == 0 or x.shape[-1] < n:
        raise ValueError("not enough samples")
    require_finite(x, "x")
    if automatic:
        # Limit temporary sample-sized arrays for large stacks of images/traces.
        rows = y.reshape(-1, y.shape[-1])
        chunk = max(1, 1_000_000 // y.shape[-1])
        initial = np.empty((len(rows), n))
        for i in range(0, len(rows), chunk):
            data = rows[i : i + chunk]
            if loss in ("huber", "soft_l1"):
                data = despike(model, x, data)
            initial[i : i + chunk] = estimate(model, x, data)
        initial = initial.reshape(y.shape[:-1] + (n,))
    if initial.shape[-1] != n:
        raise ValueError(f"expected {n} parameters")
    initial = np.broadcast_to(initial, y.shape[:-1] + (n,))
    options = model == "voigt" or covariance or weights is not None or bounds is not None
    if absolute_sigma and not covariance:
        raise ValueError("absolute_sigma requires covariance=True")
    backend, options = _select_backend(
        model,
        backend,
        precision,
        options=options,
        custom=custom,
        loss=loss,
        f_scale=f_scale,
        shape=y.shape,
        max_iter=max_iter,
        automatic=automatic,
    )
    if backend == "cpu":
        from ._cpu import cpu_fit

        return cpu_fit(x, y, initial, max_iter, precision)
    if backend == "scipy" or options:
        w = None
        if weights is not None or backend == "scipy":
            w = np.broadcast_to(
                real(1.0 if weights is None else weights).astype(float), raw_y.shape
            ).reshape(y.shape)
        if w is not None and (not np.isfinite(w).all() or np.any(w < 0)):
            raise ValueError("weights must be finite and nonnegative")
        lower, upper = bounds if bounds is not None else (-np.inf, np.inf)
        lo, hi = [np.broadcast_to(real(a), (n,)).astype(float) for a in (lower, upper)]
        if positive:
            lo[list(positive)] = np.maximum(lo[list(positive)], np.finfo(float).tiny)
        if not np.all(lo < hi):
            raise ValueError("each lower bound must be less than its upper bound")
        if backend == "metal":
            bounds64 = np.stack((lo, hi))
            box = bounds64.astype(np.float32)
            box[0, list(positive)] = np.maximum(box[0, list(positive)], 1e-37)
            if np.any(np.isfinite(bounds64) & ~np.isfinite(box)):
                raise ValueError("bounds overflow float32")
            if not np.all(box[0] < box[1]):
                raise ValueError("bounds collapse at float32 precision")
            if automatic:
                initial = np.clip(initial, *box)
            return metal_fit(
                model, x, y, initial, max_iter, w, box, covariance, absolute_sigma, loss, f_scale
            )
        from ._advanced import scipy_fit

        return scipy_fit(
            model,
            x,
            y,
            initial,
            max_iter,
            w,
            loss,
            f_scale,
            (lo, hi),
            covariance,
            absolute_sigma,
            automatic,
        )
    result = metal_fit(model, x, y, initial, max_iter)
    if backend == "hybrid":
        from ._advanced import polish

        return polish(model, x, y, result)
    return result
