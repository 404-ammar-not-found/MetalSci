"""Last-axis spectral preprocessing. NumPy on host, lazy MLX on Metal.

``device='auto'`` follows the input arrays. ``'metal'`` requires MLX and a
Metal GPU; NumPy-only calls return NumPy even when explicitly offloaded.
"""
from functools import lru_cache
from operator import index

import numpy as np

__all__ = ['savgol_filter', 'baseline_correct', 'find_peaks',
           'BaselinePlan', 'SpectralPlan', 'spectral_preprocess']


def _resident(a):
    return type(a).__module__ == 'mlx.core'


def _run(op, device, *inputs, keep=False):
    resident = any(map(_resident, inputs))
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
        if resident or keep:
            return result
        if isinstance(result, tuple):
            return tuple(map(np.asarray, result))
        return np.asarray(result)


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


def _window(window_length, polyorder, n):
    w = _integer(window_length, 'window_length')
    p = _integer(polyorder, 'polyorder')
    if not (0 <= p < w <= n and w % 2):
        raise ValueError('require 0 <= polyorder < odd window_length <= samples')
    return w, p


def _smooth(xp, y, weights):
    if weights is None:
        return y
    q, kernel = weights
    w = kernel.size
    h = w // 2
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


def savgol_filter(y, window_length, polyorder, *, device='auto'):
    """Smooth uniformly sampled spectra with SciPy's mode='interp' edges."""
    def smooth(xp, y):
        w, p = _window(window_length, polyorder, y.shape[-1])
        return _smooth(xp, y, None if p == w - 1 else _weights(w, p))

    return _run(smooth, device, y)


def baseline_correct(x, y, degree=2, *, device='auto'):
    """Subtract the all-sample least-squares polynomial on shared x[samples].

    Degree 0..8. Use finite coordinates distinct enough at backend precision;
    a numerically rank-deficient design yields NaNs without a device readback.
    """
    degree = _integer(degree, 'degree')

    def correct(xp, y, x):
        return _project(xp, y, _design(xp, x, y.shape[-1], degree))

    return _run(correct, device, y, x)


def _design(xp, x, n, degree):
    if x.shape != (n,) or not 0 <= degree < min(n, 9):
        raise ValueError('require x[samples] and 0 <= degree <= 8 below sample count')
    if not degree:
        return None
    lo, hi = xp.min(x), xp.max(x)
    span = hi - lo
    t = (x - lo) / xp.where(span > 0, span, 1.) * 2 - 1
    # Discrete orthogonal polynomials: multiply by t, then reorthogonalize.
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
    return xp.stack(basis[1:], axis=1)


def _project(xp, y, design):
    # Center before projecting to protect small peaks on a large offset.
    centered = y - y[..., :1]
    centered -= xp.mean(centered, axis=-1, keepdims=True)
    if design is not None:
        centered -= (centered @ design) @ design.T
    return centered


def _height(height):
    height = float(height)
    if not np.isfinite(height) or abs(height) > float(np.finfo(np.float32).max):
        raise ValueError('height must be finite and fit float32')
    return height


def find_peaks(y, *, height, device='auto'):
    """Boolean mask: strict interior local maxima at or above scalar height.

    No plateau peaks, endpoint peaks, prominence test or ragged index arrays.
    """
    height = _height(height)

    def detect(xp, y):
        edge = xp.zeros_like(y[..., :1]) > 0
        if y.shape[-1] < 3:
            return xp.zeros_like(y) > 0
        mid = y[..., 1:-1]
        peaks = (mid >= height) & (mid > y[..., :-2]) & (mid > y[..., 2:])
        return xp.concatenate([edge, peaks, edge], axis=-1)

    return _run(detect, device, y)


class BaselinePlan:
    """Reusable baseline_correct projection for a fixed x and degree.

    Auto selects the backend from x at construction. Pass device='metal' for
    a host grid with resident spectra. Call plan(y) with any batch shape.
    """
    def __init__(self, x, degree=2, *, device='auto'):
        degree = _integer(degree, 'degree')
        self._resident = _resident(x)
        self._device = 'metal' if self._resident or device == 'metal' else 'cpu'

        def setup(xp, grid):
            self._n = grid.size
            return _design(xp, grid, self._n, degree)

        self._basis = _run(setup, device, x, keep=True)

    def _apply(self, op, y):
        def checked(xp, values):
            if values.shape[-1] != self._n:
                raise ValueError('sample count must match the plan grid')
            return op(xp, values)

        return _run(checked, self._device, y, keep=self._resident)

    def __call__(self, y):
        return self._apply(lambda xp, a: _project(xp, a, self._basis), y)


class SpectralPlan:
    """Plan for smoothing, baseline subtraction and strict peak detection.

    plan(y, height=...) returns (corrected, peak_mask). The grid controls
    only baseline fitting; smoothing uses sample indices. Backend selection
    as in BaselinePlan. Fused Metal supports up to 4096 samples and window 63.
    """
    def __init__(self, x, window_length, polyorder, degree=2, *, device='auto'):
        self._baseline = BaselinePlan(x, degree, device=device)
        n = self._baseline._n
        w, p = _window(window_length, polyorder, n)
        if self._baseline._device == 'cpu':
            self._weights = None if p == w - 1 else _weights(w, p)
        else:
            if n > 4096 or w > 63:
                raise ValueError('fused Metal requires samples <= 4096 and window_length <= 63')
            import mlx.core as mx
            # A bounded dense table allows the same dot loop at both edges.
            if p == w - 1:
                table = np.ones((1, 1))
            else:
                q, _ = _weights(w, p)
                table = q @ q.T
            with mx.stream(mx.gpu):
                self._table = mx.array(table.astype(np.float32))

    def __call__(self, y, *, height):
        height = _height(height)

        def process(xp, values):
            if xp is np:
                smooth = _smooth(np, values, self._weights)
                clean = _project(np, smooth, self._baseline._basis)
                return clean, find_peaks(clean, height=height, device='cpu')
            from ._signal_metal import preprocess
            return preprocess(values, self._table, self._baseline._basis, height)

        return self._baseline._apply(process, y)


def spectral_preprocess(x, y, window_length, polyorder, degree=2, *, height, device='auto'):
    """Return (corrected spectra, peak mask); use SpectralPlan for repeated grids."""
    if device == 'auto' and _resident(y):
        device = 'metal'
    plan = SpectralPlan(x, window_length, polyorder, degree, device=device)
    return plan(y, height=height)
