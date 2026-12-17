"""Last-axis spectral preprocessing. NumPy on host, lazy MLX on Metal.

``device='auto'`` follows the input arrays. ``'metal'`` requires MLX and a
Metal GPU; NumPy-only calls return NumPy even when explicitly offloaded.
"""
from functools import lru_cache
from operator import index

import numpy as np

__all__ = ['savgol_filter', 'baseline_correct', 'find_peaks']


def _run(op, device, *inputs):
    resident = any(type(a).__module__ == 'mlx.core' for a in inputs)
    if device not in ('auto', 'cpu', 'metal'):
        raise ValueError("device must be 'auto', 'cpu' or 'metal'")
    if resident and device == 'cpu':
        raise ValueError('convert MLX inputs to NumPy explicitly for CPU execution')
    gpu = resident or device == 'metal'
    if gpu:
        import mlx.core as mx
        if not mx.metal.is_available() or not mx.is_available(mx.gpu):
            raise RuntimeError('Metal GPU unavailable')

    def prepare(a):
        if gpu and isinstance(a, mx.array):
            if not (mx.issubdtype(a.dtype, mx.floating) or mx.issubdtype(a.dtype, mx.integer)):
                raise TypeError('expected real numeric data')
            return a.astype(mx.float32)
        a = np.asarray(a)
        if a.dtype.kind not in 'iuf':
            raise TypeError('expected real numeric data')
        return mx.array(a.astype(np.float32, copy=False)) if gpu else a.astype(np.float64, copy=False)

    def apply(xp):
        y, *args = map(prepare, inputs)
        if not y.ndim or not y.size:
            raise ValueError('expected nonempty y[..., samples]')
        return op(xp, y, *args)

    if not gpu:
        return apply(np)
    with mx.stream(mx.gpu):
        result = apply(mx)
        return result if resident else np.asarray(result)


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f'{name} must be an integer')
    return index(value)


@lru_cache(maxsize=32)
def _weights(window, order):
    # Keep the edge projector factored: O(window * (order + 1)) storage.
    t = np.linspace(-1., 1., window)
    q, _ = np.linalg.qr(np.polynomial.legendre.legvander(t, order))
    return q, q @ q[window // 2]


def savgol_filter(y, window_length, polyorder, *, device='auto'):
    """Smooth uniformly sampled spectra with SciPy's mode='interp' edges."""
    w = _integer(window_length, 'window_length')
    p = _integer(polyorder, 'polyorder')

    def smooth(xp, y):
        if not (0 <= p < w <= y.shape[-1] and w % 2):
            raise ValueError('require 0 <= polyorder < odd window_length <= samples')
        if p == w - 1:
            return y
        h = w // 2
        q, kernel = _weights(w, p)
        if xp is np:
            middle = np.lib.stride_tricks.sliding_window_view(y, w, axis=-1) @ kernel
        else:
            q = xp.array(q.astype(np.float32))
            kernel = xp.array(kernel.astype(np.float32))
            rows = y.reshape(-1, y.shape[-1], 1)
            middle = xp.conv1d(rows, kernel.reshape(1, w, 1)).reshape(*y.shape[:-1], -1)
        left = (y[..., :w] @ q) @ q[:h].T
        right = (y[..., -w:] @ q) @ q[-h:].T
        return xp.concatenate([left, middle, right], axis=-1)

    return _run(smooth, device, y)


def baseline_correct(x, y, degree=2, *, device='auto'):
    """Subtract the all-sample least-squares polynomial on shared x[samples].

    Degree 0..8. Use finite coordinates distinct enough at backend precision;
    a numerically rank-deficient design yields NaNs without a device readback.
    """
    degree = _integer(degree, 'degree')

    def correct(xp, y, x):
        n = y.shape[-1]
        if x.shape != (n,) or not 0 <= degree < min(n, 9):
            raise ValueError('require x[samples] and 0 <= degree <= 8 below sample count')
        # Center first to avoid losing small peaks on a large constant offset.
        # Only reuse the private difference array, never the caller's samples.
        centered = y - y[..., :1]
        centered -= xp.mean(centered, axis=-1, keepdims=True)
        if not degree:
            return centered
        lo, hi = xp.min(x), xp.max(x)
        span = hi - lo
        t = (x - lo) / xp.where(span > 0, span, 1.) * 2 - 1
        # Discrete orthogonal polynomials: multiply by t, then reorthogonalize.
        # Only the previous two basis vectors overlap in exact arithmetic.
        q = xp.ones_like(t) * (n ** -0.5)
        basis = [q]
        tol = 32 * np.finfo(np.float64 if xp is np else np.float32).eps.item()
        for _ in range(degree):
            v = t * q
            for b in basis:
                v = v - b * xp.sum(b * v)
            norm = xp.sqrt(xp.sum(v * v))
            q = v / xp.where(norm > tol, norm, float('nan'))
            basis.append(q)
        design = xp.stack(basis[1:], axis=1)
        centered -= (centered @ design) @ design.T
        return centered

    return _run(correct, device, y, x)


def find_peaks(y, *, height, device='auto'):
    """Boolean mask: strict interior local maxima at or above scalar height.

    No plateau peaks, endpoint peaks, prominence test or ragged index arrays.
    """
    height = float(height)
    if not np.isfinite(height) or abs(height) > float(np.finfo(np.float32).max):
        raise ValueError('height must be finite and fit float32')

    def detect(xp, y):
        edge = xp.zeros_like(y[..., :1]) > 0
        if y.shape[-1] < 3:
            return xp.zeros_like(y) > 0
        mid = y[..., 1:-1]
        peaks = (mid >= height) & (mid > y[..., :-2]) & (mid > y[..., 2:])
        return xp.concatenate([edge, peaks, edge], axis=-1)

    return _run(detect, device, y)
