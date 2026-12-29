"""General objectives, distinct from the fixed native curve models."""

from operator import index

import numpy as np

from .._validation import check_device, real_array, require_finite
from ..linalg import batched_solve


def least_squares(
    residual, x0, *, jac="2-point", bounds=(-np.inf, np.inf), **options
):
    """Fit a user residual vector with SciPy least_squares; return its OptimizeResult."""
    from scipy.optimize import least_squares as solve

    return solve(residual, x0, jac=jac, bounds=bounds, **options)


def lbfgs(objective, x0, *, jac=None, bounds=None, args=(), **options):
    """Minimise a scalar objective using SciPy L-BFGS-B with optional box bounds."""
    from scipy.optimize import minimize

    return minimize(
        objective,
        x0,
        method="L-BFGS-B",
        jac=jac,
        bounds=bounds,
        args=args,
        options=options,
    )


def differential_evolution(objective, bounds, *, seed=None, **options):
    """Global minimisation with SciPy differential evolution and optional population batching."""
    from scipy.optimize import differential_evolution as solve

    return solve(objective, bounds, seed=seed, **options)


def batched_least_squares(
    residual,
    jacobian,
    x0,
    *,
    max_iter=100,
    tol=1e-6,
    damping=1e-3,
    device="cpu",
):
    """Damped Gauss-Newton for independent problems; return parameters, half squared costs and convergence flags.

    Pass (batch, parameters) seeds. Callbacks receive that shape and return
    (batch, samples) residuals and (batch, samples, parameters) derivatives.
    """
    x = real_array(x0).astype(float)
    max_iter = index(max_iter)
    if x.ndim != 2 or not all(x.shape) or max_iter < 1:
        raise ValueError(
            "expected nonempty parameter rows and positive max_iter"
        )
    if not 0 < damping < np.inf or not 0 < tol < np.inf:
        raise ValueError("expected positive finite damping and tolerance")
    require_finite(x, "initial parameters")
    batch, n = x.shape
    check_device(device, ("cpu", "metal"))
    if device == "metal" and not 2 <= n <= 8:
        raise ValueError("Metal normal solves require 2 to 8 parameters")
    r = real_array(residual(x)).astype(float)
    if r.ndim != 2 or r.shape[0] != batch or r.shape[1] < n:
        raise ValueError(
            "expected at least as many residuals as parameters per row"
        )
    require_finite(r, "initial residuals")
    cost = 0.5 * np.sum(r**2, axis=1)
    require_finite(cost, "initial costs")
    regularizer = np.full(batch, damping, dtype=float)
    done = np.zeros(batch, dtype=bool)
    for _ in range(max_iter):
        j = real_array(jacobian(x)).astype(float, copy=False)
        if j.shape != (*r.shape, n):
            raise ValueError("wrong Jacobian shape")
        require_finite(j, "Jacobian")
        jt = j.swapaxes(1, 2)
        gradient = jt @ r[..., None]
        require_finite(gradient, "gradient")
        done |= np.max(np.abs(gradient), axis=(1, 2)) <= tol
        if done.all():
            break
        normal = jt @ j + regularizer[:, None, None] * np.eye(n)
        normal[done] = np.eye(n)
        gradient[done] = 0
        if device == "metal":
            step, pivots = batched_solve(
                normal,
                gradient[..., 0],
                spd=True,
                device="gpu",
                return_pivmin=True,
            )
            if np.any(pivots == 0):
                raise np.linalg.LinAlgError(
                    "singular float32 damped normal equations"
                )
        else:
            step = np.linalg.solve(normal, gradient)[..., 0]
        require_finite(step, "Gauss-Newton step")
        trial = x - step
        errors = real_array(residual(trial)).astype(float, copy=False)
        if errors.shape != r.shape:
            raise ValueError("residual shape changed")
        proposed = 0.5 * np.sum(errors**2, axis=1)
        accept = (proposed < cost) & ~done
        x[accept] = trial[accept]
        r[accept] = errors[accept]
        cost[accept] = proposed[accept]
        done |= accept & (
            np.linalg.norm(step, axis=1)
            <= tol * (tol + np.linalg.norm(x, axis=1))
        )
        regularizer = np.clip(
            regularizer * np.where(accept, 0.3, 10.0), 1e-15, 1e15
        )
    return x, cost, done
