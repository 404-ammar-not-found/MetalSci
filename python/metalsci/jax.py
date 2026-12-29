"""Differentiable batched curve fitting for JAX (implicit differentiation).

``fit_params(model, x, y, initial, *, max_iter=40)`` returns fitted parameters
``[..., n]`` from the Metal Levenberg–Marquardt solver in
``metalsci.optimize.curve_fit``, wrapped in ``jax.pure_callback`` so it works under
``jit``/``vmap``. Failed rows (status != 0) come back as NaN, never as silently
returned initial guesses.

Reverse mode (``jax.custom_vjp``) uses the implicit function theorem at the fitted
solution p*. With g(p, x, y) = d/dp ½‖f(x, p) − y‖² = 0 at p*,
``H = dg/dp = JᵀJ + Σ rᵢ ∇²fᵢ`` (full Hessian, including residual curvature) and
``(x̄, ȳ) = −(∂g/∂(x, y))ᵀ H⁻¹ p̄``; for y this is ``ȳ = J H⁻¹ p̄``. Cotangents for
``initial`` are zero (a local minimum does not depend on the starting point).
The backward pass is pure JAX in the input precision (float32 by default) and does
not call Metal. A singular H or failed row yields NaN cotangents. Forward-mode
(jvp/jacfwd) is not defined. See docs/features/optimize/FIT_GRAD.md.
"""

from __future__ import annotations

from functools import partial
from types import MappingProxyType

import jax
import jax.numpy as jnp
import numpy as np

from .optimize import curve_fit
from .optimize._policy import _dimensions

__all__ = ("fit_params",)

_NPARAMS = MappingProxyType({"gaussian": 4, "exponential": 3})


def _model(model, x, p):
    if model == "gaussian":
        a, c, s, b = p
        return a * jnp.exp(-0.5 * ((x - c) / s) ** 2) + b
    a, tau, b = p
    return a * jnp.exp(-x / tau) + b


def _stationarity(model, p, x, y):
    """g(p, x, y) = grad_p ½‖f(x, p) − y‖² for one curve."""
    return jax.grad(lambda q: 0.5 * jnp.sum((_model(model, x, q) - y) ** 2))(p)


def _host_fit(model, max_iter, x, y, initial):
    x, y, initial = (np.asarray(a, np.float32) for a in (x, y, initial))
    n, s = _NPARAMS[model], x.shape[-1]
    # vmap_method="expand_dims" may add leading batch axes to any operand.
    lead = np.broadcast_shapes(x.shape[:-1], y.shape[:-1], initial.shape[:-1])
    y = np.broadcast_to(y, lead + (s,))
    initial = np.broadcast_to(initial, lead + (n,))
    if x.ndim == 1:
        r = curve_fit(model, x, y, initial, max_iter=max_iter, backend="metal")
        params, ok = r.params, r.converged
    else:  # a vmapped grid: one solver call per distinct grid row
        xs = np.broadcast_to(x, lead + (s,)).reshape(-1, s)
        ys, ins = y.reshape(-1, s), initial.reshape(-1, n)
        params, ok = np.empty_like(ins), np.empty(len(ins), bool)
        for i, start in enumerate(ins):
            r = curve_fit(
                model, xs[i], ys[i], start, max_iter=max_iter, backend="metal"
            )
            params[i], ok[i] = r.params, r.converged
        params, ok = params.reshape(lead + (n,)), ok.reshape(lead)
    return np.where(ok[..., None], params, np.float32(np.nan)).astype(
        np.float32
    )


def _forward(model, x, y, initial, max_iter):
    out = jax.ShapeDtypeStruct(y.shape[:-1] + (_NPARAMS[model],), jnp.float32)
    return jax.pure_callback(
        partial(_host_fit, model, max_iter),
        out,
        x,
        y,
        initial,
        vmap_method="expand_dims",
    )


@partial(jax.custom_vjp, nondiff_argnums=(0, 4))
def _fit(model, x, y, initial, max_iter):
    return _forward(model, x, y, initial, max_iter)


def _fit_fwd(model, x, y, initial, max_iter):
    p = _forward(model, x, y, initial, max_iter)
    return p, (x, y, initial, p)


def _fit_bwd(model, max_iter, res, p_bar):
    x, y, initial, p = res
    n, s = p.shape[-1], x.shape[-1]
    ps, ys, bars = p.reshape(-1, n), y.reshape(-1, s), p_bar.reshape(-1, n)

    def one(pi, yi, bi):
        h = jax.jacfwd(_stationarity, argnums=1)(model, pi, x, yi)
        v = jnp.linalg.solve(h, bi)
        _, pull = jax.vjp(
            lambda xx, yy: _stationarity(model, pi, xx, yy), x, yi
        )
        return pull(-v)

    x_bar, y_bar = jax.vmap(one)(ps, ys, bars)
    return x_bar.sum(0), y_bar.reshape(y.shape), jnp.zeros_like(initial)


_fit.defvjp(_fit_fwd, _fit_bwd)


def fit_params(model, x, y, initial, *, max_iter=40):
    """Fitted parameters [..., n], differentiable (reverse mode) w.r.t. x and y.

    Same models, parameter order and validation as metalsci.optimize.curve_fit.
    Non-converged rows are NaN in the output and in their cotangents.
    """
    x, y, initial = (jnp.asarray(a, jnp.float32) for a in (x, y, initial))
    shape, _, n, limit = _dimensions(model, x, y, initial, max_iter)
    initial = jnp.broadcast_to(initial, shape + (n,))
    return _fit(model, x, y, initial, limit)
