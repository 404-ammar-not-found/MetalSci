"""Feature statistics, resampling, density estimation and Gaussian model comparison."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._sampling import (
    correlation,
    monte_carlo,
    monte_carlo_metal,
    bootstrap_ci,
    permutation_test,
    gaussian_kde,
)
from ._bootstrap import _bootstrap_options, _required_successes
from ._validation import require_finite
from ._core.reductions import mean
from ._core.scientific import variance, std, covariance
from .optimize import FitResult, curve_fit
from .optimize._models import MODELS, evaluate, layout, real

__all__ = (
    "mean",
    "variance",
    "std",
    "covariance",
    "correlation",
    "monte_carlo",
    "monte_carlo_metal",
    "bootstrap_ci",
    "permutation_test",
    "gaussian_kde",
    "bootstrap",
    "BootstrapResult",
    "compare_models",
    "ModelComparison",
)


@dataclass(frozen=True)
class BootstrapResult:
    """Original fit, percentile bounds [..., p] and refits in input batch order.

    samples[..., replicate, p] is NaN for rejected refits. status[..., replicate]
    uses FitResult codes, or -1 if the original fit could not be resampled.
    """

    fit: FitResult
    lower: np.ndarray
    upper: np.ndarray
    samples: np.ndarray
    status: np.ndarray

    @property
    def n_converged(self):
        return np.count_nonzero(self.status == 0, axis=-1)


@dataclass(frozen=True)
class ModelComparison:
    """Scores [..., model] in models order. Lower is better; invalid scores are NaN."""

    models: tuple[str, ...]
    fits: tuple[FitResult, ...]
    aic: np.ndarray
    bic: np.ndarray


def _data(model, x, y, backend):
    if model not in MODELS:
        raise ValueError("expected a built-in curve_fit model")
    if backend not in ("metal", "auto"):
        raise ValueError("stats requires Metal fits")
    grid, rows = layout(model, x, y)
    if rows.shape[-1] <= MODELS[model][0]:
        raise ValueError("need more samples than model parameters")
    require_finite(rows, "y")
    return grid, rows


def _noise(sigma, shape):
    if sigma is None:
        return None
    scale = np.broadcast_to(real(sigma).astype(float), shape)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("sigma must be finite and positive")
    return scale


def bootstrap(
    model,
    x,
    y,
    initial=None,
    *,
    method="parametric",
    sigma=None,
    n_resamples=1000,
    confidence=0.95,
    min_success=0.8,
    seed=None,
    chunk_size=1024,
    max_iter=40,
    backend="metal",
):
    """Fit and compute equal-tailed percentile intervals for each parameter.

    Parametric draws use independent normal noise with known per-curve sigma
    (broadcast over batch axes), or estimate it from RSS/(n-p). Residual draws
    resample centered residuals independently within each trace. Refits start
    at the original solution. chunk_size caps curves per refit dispatch, not
    the number of replicates per curve. Pass an integer seed for repeatability.
    Bounds are NaN below min_success fraction or with fewer than two successes.
    """
    n_resamples, chunk_size = _bootstrap_options(
        n_resamples, chunk_size, confidence, min_success, method, sigma
    )
    grid, rows = _data(model, x, y, backend)
    batch, n = rows.shape[:-1], rows.shape[-1]
    sample_shape = np.shape(y)[len(batch) :]
    scale = _noise(sigma, batch)
    rng = np.random.default_rng(seed)
    fit = curve_fit(model, x, y, initial, max_iter=max_iter, backend="metal")
    p = fit.params.shape[-1]
    params = fit.params.reshape(-1, p)
    active = np.flatnonzero(fit.converged & np.isfinite(fit.rss))
    samples = np.full((len(params), n_resamples, p), np.nan, np.float32)
    status = np.full(samples.shape[:-1], -1, np.int32)
    if active.size:
        mean = evaluate(
            model, grid.astype(float, copy=False), params[active].astype(float)
        )
        if method == "residual":
            residual = rows.reshape(-1, n)[active] - mean
            residual -= residual.mean(axis=-1, keepdims=True)
        elif scale is None:
            scale = np.sqrt(fit.rss.ravel()[active].astype(float) / (n - p))
        else:
            scale = scale.reshape(-1)[active]

        # Replicate-major RNG stream: changing the dispatch boundary never
        # changes which draws belong to a particular observation.
        total = n_resamples * len(active)
        for start in range(0, total, chunk_size):
            rep, local = np.divmod(
                np.arange(start, min(start + chunk_size, total)), len(active)
            )
            idx = active[local]
            shape = (len(idx), n)
            if method == "residual":
                draw = residual[local[:, None], rng.integers(n, size=shape)]
            else:
                draw = rng.standard_normal(shape)
                draw *= scale[local, None]
            draw += mean[local]
            draw = draw.reshape((len(idx),) + sample_shape)
            refit = curve_fit(
                model, x, draw, params[idx], backend="metal", max_iter=max_iter
            )
            status[idx, rep] = refit.status
            samples[idx, rep] = np.where(
                refit.converged[:, None], refit.params, np.nan
            )

    counts = (status == 0).sum(axis=1)
    enough = counts >= _required_successes(n_resamples, min_success)
    bounds = np.full((2, len(params), p), np.nan)
    if enough.any():
        tail = (1 - confidence) / 2
        # Complete batches need neither a boolean-index copy nor per-slice
        # NaN filtering. Keep failed refits excluded for partial batches.
        if np.all(counts == n_resamples):
            bounds = np.quantile(samples, [tail, 1 - tail], axis=1)
        else:
            bounds[:, enough] = np.nanquantile(
                samples[enough], [tail, 1 - tail], axis=1
            )
    lower, upper = bounds.reshape((2,) + batch + (p,))
    return BootstrapResult(
        fit,
        lower,
        upper,
        samples.reshape(batch + (n_resamples, p)),
        status.reshape(batch + (n_resamples,)),
    )


def compare_models(
    models, x, y, *, initials=None, sigma=None, max_iter=40, backend="metal"
):
    """Fit distinct candidate names on identical observations with iid Gaussian errors.

    initials is an optional mapping from name to starting parameters. Known
    sigma broadcasts over batch axes only; otherwise each candidate estimates
    one variance per curve by maximum likelihood (and pays one extra parameter).
    Failed fits and unbounded likelihoods (unknown variance, zero RSS) get NaN.
    """
    models = tuple(models)
    if (
        len(set(models)) != len(models)
        or len(models) < 2
        or "gaussian2d" in models
    ):
        raise ValueError("need at least two distinct 1D models")
    initials = {} if initials is None else initials
    if set(initials).difference(models):
        raise ValueError("initials contains an unknown candidate")
    if any(m not in MODELS for m in models):
        raise ValueError("expected a built-in curve_fit model")
    # All candidates share a 1D layout; validate the strictest sample count once.
    _, rows = _data(max(models, key=lambda m: MODELS[m][0]), x, y, backend)
    n = rows.shape[-1]
    scale = _noise(sigma, rows.shape[:-1])
    fits = tuple(
        curve_fit(m, x, y, initials.get(m), max_iter=max_iter, backend="metal")
        for m in models
    )
    rss = np.stack([f.rss for f in fits], axis=-1).astype(float)
    ok = np.stack([f.converged for f in fits], axis=-1) & np.isfinite(rss)
    k = np.array([f.params.shape[-1] for f in fits])
    if scale is None:
        k += 1
        variance = np.where(ok & (rss > 0), rss / n, np.nan)
        deviance = n * (np.log(2 * np.pi) + np.log(variance) + 1)
    else:
        scale = scale[..., None]
        with np.errstate(over="ignore"):
            deviance = (
                n * (np.log(2 * np.pi) + 2 * np.log(scale))
                + np.where(ok, rss, np.nan) / scale / scale
            )
    return ModelComparison(
        models, fits, deviance + 2 * k, deviance + np.log(n) * k
    )
