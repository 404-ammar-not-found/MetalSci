"""Seeded resampling of host data and blocked Gaussian density evaluation."""

from operator import index

import numpy as np

from ._core.creation import tensor
from ._core.mask import where
from ._core.pointwise import exp, sqrt
from ._core.scientific import covariance
from ._core.tensor import Tensor
from ._validation import real_array, require_finite
from .spatial import cdist


def correlation(x):
    """Feature correlation from resident covariance. Return NumPy for host input; constants yield NaN."""
    resident = isinstance(x, Tensor)
    cov = covariance(x if resident else tensor(x))
    ids = np.arange(cov.shape[0])
    scales = sqrt(cov[ids, ids])
    result = cov / scales.reshape((cov.shape[0], 1)) / scales
    result = where(result > 1, 1, where(result < -1, -1, result))
    return result if resident else result.numpy()


def _count(n):
    n = index(n)
    if n < 1:
        raise ValueError("expected a positive count")
    return n


def _monte_carlo(simulate, n, batch_size, seed, generator, moments):
    n, batch_size = _count(n), _count(batch_size)
    if n < 2:
        raise ValueError("standard error requires at least two trials")
    rng = generator(seed)
    shape = None
    for start in range(0, n, batch_size):
        count = min(batch_size, n - start)
        block, scatter, shape = moments(simulate(rng, count), count, shape)
        if not start:
            mean, m2 = block, scatter
            continue
        delta = block - mean
        m2 = m2 + scatter + delta * delta * (start * count / (start + count))
        mean = mean + delta * (count / (start + count))
    return mean, m2 / (n * (n - 1))


def _resident_moments(values, count, shape):
    if not isinstance(values, Tensor) or values.shape[0] != count:
        raise ValueError("expected one resident result per trial")
    if shape is not None and values.shape[1:] != shape:
        raise ValueError("trial result shape changed")
    return (
        values.mean(0, parallel=True),
        values.variance(0, parallel=True) * count,
        values.shape[1:],
    )


def monte_carlo_metal(simulate, n, *, seed=None, batch_size=65536):
    """Return resident means and standard errors for simulate(MetalGenerator, count)."""
    from .random import MetalGenerator

    mean, variance = _monte_carlo(
        simulate, n, batch_size, seed, MetalGenerator, _resident_moments
    )
    return mean, sqrt(variance)


def _host_moments(values, count, shape):
    samples = real_array(values).astype(float, copy=False)
    if (
        not samples.ndim
        or len(samples) != count
        or (shape is not None and samples.shape[1:] != shape)
    ):
        raise ValueError("expected one fixed-shape result per trial")
    require_finite(samples, "trials")
    block = samples.mean(axis=0)
    return block, ((samples - block) ** 2).sum(axis=0), block.shape


def monte_carlo(simulate, n, *, seed=None, batch_size=1024):
    """Return sample mean and standard error for simulate(rng, count), without retaining all trials."""
    mean, variance = _monte_carlo(
        simulate, n, batch_size, seed, np.random.default_rng, _host_moments
    )
    return mean, np.sqrt(variance)


def bootstrap_ci(
    data, statistic, *, n_resamples=999, confidence=0.95, seed=None
):
    """Return lower and upper percentile bounds by independently resampling whole rows."""
    x = np.asarray(data)
    if not x.ndim or len(x) < 2 or not 0 < confidence < 1:
        raise ValueError(
            "expected two or more samples and confidence in (0, 1)"
        )
    rng = np.random.default_rng(seed)
    estimates = np.stack(
        [
            statistic(x[rng.integers(len(x), size=len(x))])
            for _ in range(_count(n_resamples))
        ]
    )
    require_finite(estimates, "bootstrap statistics")
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(estimates, [tail, 1 - tail], axis=0)
    return lower, upper


def permutation_test(
    a, b, statistic, *, n_resamples=999, alternative="two-sided", seed=None
):
    """Return observed scalar statistic and plus-one p-value for independent exchangeable rows."""
    x, y = np.asarray(a), np.asarray(b)
    if not x.ndim or not y.ndim or not len(x) or not len(y):
        raise ValueError("expected two nonempty samples")
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError("expected two-sided, less or greater")
    pool = np.concatenate([x, y])
    rng = np.random.default_rng(seed)
    n = _count(n_resamples)
    observed = float(statistic(x, y))
    require_finite(np.asarray(observed), "statistic")
    hits = 0
    for _ in range(n):
        shuffled = rng.permutation(pool)
        value = float(statistic(shuffled[: len(x)], shuffled[len(x) :]))
        if not np.isfinite(value):
            raise ValueError("nonfinite permuted statistic")
        if alternative == "two-sided":
            hits += abs(value) >= abs(observed)
        elif alternative == "less":
            hits += value <= observed
        else:
            hits += value >= observed
    return observed, (hits + 1) / (n + 1)


def gaussian_kde(samples, queries, bandwidth, *, block_size=512):
    """Isotropic Gaussian density at query rows using blocked Metal distances and reductions."""
    x, q = real_array(samples), real_array(queries)
    if x.ndim == 1:
        x = x[:, None]
    if q.ndim == 1:
        q = q[:, None]
    if (
        x.ndim != 2
        or q.ndim != 2
        or not all(q.shape)
        or not all(x.shape)
        or x.shape[1] != q.shape[1]
    ):
        raise ValueError(
            "expected nonempty sample and query matrices with matching widths"
        )
    if not 0 < bandwidth < np.inf:
        raise ValueError("expected positive finite bandwidth")
    block_size = _count(block_size)
    normalizer = (np.sqrt(2 * np.pi) * bandwidth) ** x.shape[1]
    data = tensor(x)
    result = np.empty(len(q))
    for start in range(0, len(q), block_size):
        d = cdist(q[start : start + block_size], data, "sqeuclidean")
        density = exp(d * (-0.5 / bandwidth**2)).mean(1)
        result[start : start + block_size] = (
            density.numpy().ravel() / normalizer
        )
    return result
