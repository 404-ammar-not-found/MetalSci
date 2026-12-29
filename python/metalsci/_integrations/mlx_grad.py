"""Differentiable batched curve fitting for MLX (implicit differentiation).

``fit_params(model, x, y, initial, *, max_iter=40)`` runs metalsci.mlx.curve_fit
(the Metal solver launched through MLX buffers) and returns lazy parameters
``[..., n]``; failed rows (status != 0) are NaN. ``mx.custom_function`` supplies
the reverse-mode rule: at the fit, g(p, x, y) = Jᵀ(f − y) = 0, so with the full
Hessian ``H = ∂g/∂p = JᵀJ + Σ rᵢ ∇²fᵢ`` (formed by n jvps of g, so residual
curvature is included), ``(x̄, ȳ) = −(∂g/∂(x, y))ᵀ H⁻¹ p̄`` and ``initial`` gets
zero cotangent. The small H solve runs on MLX's CPU stream (mx.linalg.solve has
no GPU kernel); everything else stays lazy. Forward mode is not defined.
See docs/features/optimize/FIT_GRAD.md.
"""

from functools import cache

import mlx.core as mx

from ..optimize._policy import _dimensions

__all__ = ("fit_params",)


def _stationarity(model, p, x, y):
    """g = Jᵀ(f − y) per curve with analytic first derivatives; p [..., n], x [S]."""
    cols = [p[..., k : k + 1] for k in range(p.shape[-1])]
    if model == "gaussian":
        a, c, s, b = cols
        z = (x - c) / s
        e = mx.exp(-0.5 * z * z)
        r = a * e + b - y
        jac = [e, a * e * z / s, a * e * z * z / s, mx.ones_like(e)]
    else:
        a, tau, b = cols
        e = mx.exp(-x / tau)
        r = a * e + b - y
        jac = [e, a * e * x / (tau * tau), mx.ones_like(e)]
    return mx.stack([mx.sum(j * r, axis=-1) for j in jac], axis=-1)


@cache
def _fit(model, max_iter):
    @mx.custom_function
    def fit(x, y, initial):
        from ..mlx import (
            curve_fit,
        )  # local import: metalsci.mlx re-exports this module

        r = curve_fit(model, x, y, initial, max_iter=max_iter)
        return mx.where(
            r.converged[..., None], r.params, mx.array(float("nan"))
        )

    @fit.vjp
    def fit_vjp(primals, p_bar, p):
        x, y, initial = primals
        n = p.shape[-1]

        def g(q):
            return _stationarity(model, q, x, y)

        eye = mx.eye(n, dtype=mx.float32)
        cols = [
            mx.jvp(g, [p], [mx.broadcast_to(eye[k], p.shape)])[1][0]
            for k in range(n)
        ]
        h = mx.stack(cols, axis=-1)  # h[..., i, k] = dg_i/dp_k
        v = mx.linalg.solve(h, p_bar[..., None], stream=mx.cpu)[..., 0]
        _, (x_bar, y_bar) = mx.vjp(
            lambda xx, yy: [_stationarity(model, p, xx, yy)], [x, y], [-v]
        )
        return x_bar, y_bar, mx.zeros_like(initial)

    return fit


def fit_params(model, x, y, initial, *, max_iter=40):
    """Fitted parameters [..., n] as lazy MLX arrays, differentiable w.r.t. x and y.

    Same models, parameter order and validation as metalsci.optimize.curve_fit.
    Non-converged rows are NaN in the output and in their cotangents.
    """
    x, y, initial = (
        a if isinstance(a, mx.array) else mx.array(a) for a in (x, y, initial)
    )
    shape, _, n, limit = _dimensions(model, x, y, initial, max_iter)
    x, y, initial = (a.astype(mx.float32) for a in (x, y, initial))
    initial = mx.broadcast_to(initial, shape + (n,))
    return _fit(model, limit)(x, y, initial)
