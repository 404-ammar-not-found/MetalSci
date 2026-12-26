"""Resident bootstrap inference for the optional MLX backend."""
from dataclasses import dataclass
import math
import operator

import mlx.core as mx

from ..optimize import FitResult


@dataclass(frozen=True)
class BootstrapResult:
    """MLX percentile bounds and refits. Status -1 means unusable source row."""
    fit: FitResult
    lower: mx.array
    upper: mx.array
    samples: mx.array
    status: mx.array

    @property
    def n_converged(self):
        with mx.stream(mx.gpu):
            return mx.sum(self.status == 0, axis=-1)


def _interval(samples, status, confidence, min_success):
    # Put rejected draws after all finite draws; never interpolate into padding.
    valid = status == 0
    counts = mx.sum(valid, axis=-1)
    n = status.shape[-1]
    required = math.floor(min_success * n)
    # Compare the fraction itself: e.g. ceil(.14 * 100) would require 15.
    required += required / n < min_success
    enough = counts >= max(2, required)
    ordered = mx.sort(mx.swapaxes(mx.where(valid[..., None], samples, mx.inf), -1, -2))
    last = mx.maximum(counts - 1, 0)[..., None, None]

    # Measure both ranks from the nearer endpoint to retain f32 precision.
    rank = last * ((1 - confidence) / 2)
    i = rank.astype(mx.int32)
    j = mx.minimum(i + 1, last)
    weight = rank - i

    def interpolate(first, second):
        a = mx.take_along_axis(ordered, first, axis=-1)
        b = mx.take_along_axis(ordered, second, axis=-1)
        value = a * (1 - weight) + b * weight
        return mx.where(enough[..., None], value[..., 0], mx.nan)

    return interpolate(i, j), interpolate(last - i, last - j)


def bootstrap(model, x, y, initial, *, seed, method='parametric', sigma=None,
              n_resamples=1000, confidence=.95, min_success=.8, chunk_size=1024,
              max_iter=40):
    """Bootstrap Gaussian or exponential MLX fits with explicit initial and seed.

    Parametric noise uses positive per-curve sigma or sqrt(RSS/(n-p)); residual
    draws resample centered errors within each curve. Each replicate/curve pair
    has its own MLX key, independent of chunk_size (maximum refits per call).
    Failed samples are NaN; bounds require two successes and min_success fraction.
    Invalid per-row scales or failed originals give status -1 for all their draws.
    """
    from ..mlx import curve_fit

    n_resamples, chunk_size = operator.index(n_resamples), operator.index(chunk_size)
    seed = operator.index(seed)
    if not 0 <= seed < 2**64:
        raise ValueError('expected an unsigned 64-bit seed')
    if n_resamples < 2 or chunk_size < 1:
        raise ValueError('need n_resamples >= 2 and chunk_size >= 1')
    if not 0 < confidence < 1 or not 0 <= min_success <= 1:
        raise ValueError('invalid confidence or min_success')
    if method not in ('parametric', 'residual') or (method == 'residual' and sigma is not None):
        raise ValueError('use parametric (optional sigma) or residual (no sigma)')

    with mx.stream(mx.gpu):
        x, y = (v if isinstance(v, mx.array) else mx.array(v) for v in (x, y))
        fit = curve_fit(model, x, y, initial, max_iter=max_iter)
        shape, p = fit.params.shape[:-1], fit.params.shape[-1]
        batch, n = math.prod(shape), x.size
        total = batch * n_resamples
        if n <= p:
            raise ValueError('need more observations than parameters')
        if total * p > 2**31 - 1 or n_resamples > 2**24:
            raise ValueError('oversized bootstrap output')
        chunk_size = min(chunk_size, (2**31 - 1) // max(n, 32))
        if method == 'residual' and n > 2**24:
            raise ValueError('too many observations for MLX random.randint')

        params = fit.params.reshape(batch, p)
        active = (fit.converged & mx.isfinite(fit.rss)).reshape(batch)
        x = x.astype(mx.float32)
        if model == 'gaussian':
            z = (x - params[:, 1:2]) / params[:, 2:3]
            basis = mx.exp(-.5 * z * z)
        else:
            basis = mx.exp(-x / params[:, 1:2])
        mean = params[:, :1] * basis + params[:, -1:]
        if method == 'residual':
            residual = y.astype(mx.float32).reshape(batch, n) - mean
            residual = residual - mx.mean(residual, axis=-1, keepdims=True)
            random_rows = mx.vmap(lambda key: mx.random.randint(0, n, (n,), key=key))
        else:
            if sigma is None:
                scale = mx.sqrt(fit.rss / (n - p)).reshape(batch, 1)
            else:
                scale = sigma if isinstance(sigma, mx.array) else mx.array(sigma)
                if not (mx.issubdtype(scale.dtype, mx.integer) or mx.issubdtype(scale.dtype, mx.floating)):
                    raise TypeError('expected real sigma')
                scale = mx.broadcast_to(scale.astype(mx.float32), shape).reshape(batch, 1)
                active = active & mx.isfinite(scale[:, 0]) & (scale[:, 0] > 0)
            random_rows = mx.vmap(lambda key: mx.random.normal((n,), key=key))

        # Split once, in replicate-major order, including inactive rows. Keep
        # only keys and small refit outputs across chunks, not synthetic traces.
        keys = mx.random.split(mx.random.key(seed), total)
        chunks, codes = [], []
        for start in range(0, total, chunk_size):
            stop = min(start + chunk_size, total)
            row = mx.arange(start, stop) % batch
            draws = random_rows(keys[start:stop])
            if method == 'residual':
                noise = residual[row[:, None], draws]
            else:
                noise = scale[row] * draws
            refit = curve_fit(model, x, mean[row] + noise, params[row], max_iter=max_iter)
            status = mx.where(active[row], refit.status, -1)
            sample = mx.where(status[:, None] == 0, refit.params, mx.nan)
            mx.eval(sample, status)  # Bound lazy work without reading arrays on the host.
            chunks.append(sample)
            codes.append(status)

        samples = mx.concatenate(chunks).reshape(n_resamples, batch, p).swapaxes(0, 1)
        status = mx.concatenate(codes).reshape(n_resamples, batch).T
        samples = samples.reshape(shape + (n_resamples, p))
        status = status.reshape(shape + (n_resamples,))
        lower, upper = _interval(samples, status, confidence, min_success)
        return BootstrapResult(fit, lower, upper, samples, status)
