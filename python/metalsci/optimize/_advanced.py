"""Float64 reference fitting and batched mixed-precision refinement."""

from dataclasses import replace
from functools import partial
import numpy as np

from ._models import evaluate
from ._result import FitResult


def _soft_l1(z, scale):
    """Loss and first two derivatives in unscaled squared residuals."""
    h = np.hypot(scale, np.sqrt(z))
    slope = scale / h
    # Rationalize 2*scale*(h-scale); neither square scale nor subtract near equals.
    return np.array(
        [z * (2 * slope / (1 + slope)), slope, -0.5 * slope / h / h]
    )


def scipy_fit(
    model,
    x,
    y,
    p0,
    limit,
    weights,
    loss,
    scale,
    bounds,
    covariance,
    absolute_sigma,
    automatic,
):
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:
        raise ImportError(
            "This fitting option requires SciPy; install the metalsci[fit] extra"
        ) from exc
    x = x.astype(float, copy=False)
    shape, n, m = y.shape[:-1], p0.shape[-1], y.shape[-1]
    p = np.array(p0, dtype=float, order="C", copy=True).reshape(-1, n)
    status = np.full(len(p), 2, np.int32)
    rss = np.full(len(p), np.inf)
    objective = np.full_like(rss, np.inf)
    count = np.zeros(len(p), np.int32)
    cov = np.full((len(p), n, n), np.nan) if covariance else None
    lo, hi = bounds
    loss = loss.name
    if loss == "soft_l1":
        # Apply scale inside the callable, including for trial-step costs.
        loss = partial(_soft_l1, scale=scale)
        scale = 1.0
    if automatic:
        np.clip(p, lo, hi, out=p)
    if callable(model):
        # Structural errors in a user model must not masquerade as failed fits.
        if evaluate(model, x, p[0]).shape != (m,):
            raise ValueError("custom model must return one value per sample")

    def residual(q, row, root):
        return (evaluate(model, x, q) - row) * root

    rows = zip(y.reshape(-1, m), weights.reshape(-1, m), strict=True)
    for i, (row, weight) in enumerate(rows):
        if (
            not np.isfinite(row).all()
            or not np.isfinite(p[i]).all()
            or np.any(p[i] < lo)
            or np.any(p[i] > hi)
        ):
            continue
        if np.count_nonzero(weight) < n or (
            not callable(model) and np.ptp(row[weight > 0]) == 0
        ):
            status[i] = 3
            continue
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                fit = least_squares(
                    residual,
                    p[i],
                    args=(row, np.sqrt(weight)),
                    bounds=bounds,
                    loss=loss,
                    f_scale=scale,
                    jac="3-point",
                    x_scale="jac",
                    max_nfev=limit,
                    ftol=1e-12,
                    xtol=1e-12,
                    gtol=1e-13,
                )
            count[i] = fit.nfev
            p[i] = fit.x
            r = evaluate(model, x, fit.x) - row
            rss[i] = r @ r
            objective[i] = 2 * fit.cost
            if not np.isfinite(objective[i]) or not np.isfinite(rss[i]):
                continue
            if not fit.success:
                status[i] = 1 if fit.status == 0 else 4
                continue
            # SVD avoids squaring the condition number during inversion.
            _, s, vt = np.linalg.svd(fit.jac, full_matrices=False)
            if s[-1] <= s[0] * max(m, n) * np.finfo(float).eps:
                status[i] = 3
                continue
            status[i] = 0
            if covariance and not fit.active_mask.any():
                dof = np.count_nonzero(weight) - n
                if absolute_sigma or dof > 0:
                    variance = (
                        1.0 if absolute_sigma else (fit.fun @ fit.fun) / dof
                    )
                    cov[i] = ((vt.T / s**2) @ vt) * variance
        except (FloatingPointError, np.linalg.LinAlgError):
            continue
    return FitResult(
        p.reshape(p0.shape),
        rss.reshape(shape),
        status.reshape(shape),
        count.reshape(shape),
        backend="scipy",
        objective=objective.reshape(shape),
        covariance=None if cov is None else cov.reshape(shape + (n, n)),
    )


def polish(model, x, y, result):
    """Re-evaluate residuals in host f64; solve scaled corrections in three Metal limbs."""
    from .._refine_batch import batched_solve

    x, y = (
        x.astype(float, copy=False),
        y.astype(float, copy=False).reshape(-1, x.size),
    )
    n = result.params.shape[-1]
    p = result.params.astype(float).reshape(-1, n)
    status = result.status.ravel().copy()
    count = result.iterations.ravel().copy()
    rss = result.rss.astype(float).ravel()
    active = np.flatnonzero(status == 0)
    status[active] = 1
    for _ in range(8):
        if not len(active):
            break
        q = p[active]
        a, t = q[:, :1], q[:, 1:2]
        if model == "gaussian":
            w = q[:, 2:3]
            z = (x - t) / w
            v = np.exp(-0.5 * z * z)
            columns = [v, a * v * z / w, a * v * z * z / w]
        else:
            z = x / t
            v = np.exp(-z)
            columns = [v, a * v * z / t]
        j = np.stack([*columns, np.ones_like(v)], axis=-1)
        r = y[active] - evaluate(model, x, q)
        rss[active] = np.sum(r * r, axis=-1)
        norms = np.linalg.norm(j, axis=1)
        j /= norms[:, None, :]
        jt = j.swapaxes(-1, -2)
        d, info = batched_solve(
            jt @ j, (jt @ r[..., None])[..., 0], return_info=True
        )
        d /= norms
        count[active] += 1
        good = info["converged"] & np.isfinite(d).all(axis=1)
        small = np.all(abs(d) <= 5e-13 * (1 + abs(q)), axis=1)
        status[active[~good]] = 3
        status[active[good & small]] = 0
        trial = q + d
        trial_rss = np.sum(
            (y[active] - evaluate(model, x, trial)) ** 2, axis=1
        )
        # At a noisy minimum, rounding the predicted samples can dominate the
        # O(step²) RSS change. Still require convergence of the correction.
        noise = (
            32
            * np.finfo(float).eps
            * np.linalg.norm(y[active], axis=1)
            * np.sqrt(rss[active])
        )
        improve = (trial[:, -2] > 0) & (trial_rss <= rss[active] + noise)
        status[active[good & ~small & ~improve]] = 4
        keep = good & ~small & improve
        active = active[keep]
        p[active] = trial[keep]
    if len(active):
        rss[active] = np.sum(
            (y[active] - evaluate(model, x, p[active])) ** 2, axis=1
        )
    shape = result.status.shape
    return replace(
        result,
        params=p.reshape(result.params.shape),
        backend="hybrid",
        status=status.reshape(shape),
        rss=rss.reshape(shape),
        objective=rss.reshape(shape),
        iterations=count.reshape(shape),
    )
