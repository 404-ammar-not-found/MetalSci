"""Small, separable peak mixtures on a shared spectral axis."""
from ctypes import POINTER, c_float, c_int, c_int32, c_int64
from dataclasses import dataclass
from functools import cache
import operator

import numpy as np

from .._capi._runtime import lib, _ptr, _ptr_i32
from ._models import real


@dataclass(frozen=True)
class PeakFitResult:
    """Peak arrays sorted by center. Only interpret rows with status == 0.

    Status: 0 converged, 1 proposal limit, 2 invalid data/start/arithmetic,
    3 flat or ill-conditioned, 4 stalled. Residuals are data minus fit.
    """
    centers: np.ndarray
    amplitudes: np.ndarray
    widths: np.ndarray
    background: np.ndarray
    residuals: np.ndarray
    rss: np.ndarray
    status: np.ndarray
    iterations: np.ndarray
    backend: str = 'metal'

    @property
    def converged(self):
        return self.status == 0


@cache
def _native():
    fn = lib.metal_multi_peak_f32
    fn.argtypes = ([POINTER(c_float)]*5 + [POINTER(c_int32)]*2 +
                   [c_int64, c_int64] + [c_int]*4)
    fn.restype = c_int
    return fn


def _estimate(x, rows, k, model, linear):
    """Smooth, subtract an edge baseline, then suppress adjacent maxima."""
    m = x.size
    edge = max(1, m//20)
    left = rows[:, :edge].mean(axis=1, keepdims=True)
    right = rows[:, -edge:].mean(axis=1, keepdims=True)
    baseline = (left+right)/2 + ((right-left)*x/2 if linear else 0)
    z = np.maximum(rows-baseline, 0)
    z[:, 1:-1] = (z[:, :-2]+2*z[:, 1:-1]+z[:, 2:])/4
    maxima = np.zeros_like(z, dtype=bool)
    maxima[:, 1:-1] = (z[:, 1:-1] >= z[:, :-2]) & (z[:, 1:-1] > z[:, 2:])
    scores = np.where(maxima, z, 0)
    centers = np.empty((len(rows), k))
    for i in range(k):
        centers[:, i] = x[scores.argmax(axis=1)]
        if i < k-1:
            scores[np.abs(x-centers[:, i:i+1]) < max(.05, 4/m)] = 0
    # Unresolved shoulders: split the dominant band by its half-height extent.
    half = z >= .5*z.max(axis=1, keepdims=True)
    lo, hi = x[half.argmax(axis=1)], x[m-1-half[:, ::-1].argmax(axis=1)]
    span = np.maximum(hi-lo, 4*k/m)
    missing = scores.max(axis=1) < .12*z.max(axis=1)
    centers[missing] = ((hi+lo)[missing, None]/2 + span[missing, None]*
                        ((np.arange(k)+.5)/k-.5))
    centers.sort(axis=1)
    width = span/(k*(2.35 if model == 'gaussian' else 2))
    if k > 1:
        width = np.minimum(width, np.diff(centers).min(axis=1)*.45)
    width = np.maximum(width, 2/m)
    shape = np.empty((len(rows), k, 3 if model == 'voigt' else 2))
    shape[..., 0] = centers
    shape[..., 1] = width[:, None]
    if model == 'voigt':
        shape[..., 1] *= .65
        shape[..., 2] = .45*width[:, None]
    return shape


def fit_peaks(x, y, n_peaks=None, *, model='gaussian', background='constant',
              initial=None, max_iter=60, backend='auto'):
    """Fit 1–3 overlapping peaks per y[..., samples] on increasing x[samples].

    Specify n_peaks for automatic positive-peak starts, or supply initial
    broadcastable to [..., peaks, fields]: [amplitude, center, width] for
    gaussian (sigma) / lorentzian (HWHM), [area, center, sigma, gamma] for
    voigt. Amplitudes are signed heights except Voigt areas; they and the
    constant or linear background are re-solved at every trial.

    centers, amplitudes and widths end in the peak axis (Voigt widths append
    a [sigma, gamma] axis). background ends in [intercept] or [intercept,
    slope] for intercept + slope*x. Both auto and metal run the solver on
    Metal in normalized f32 coordinates. No SciPy dependency or fallback.
    """
    models = ('gaussian', 'lorentzian', 'voigt')
    if backend not in ('auto', 'metal'):
        raise ValueError('fit_peaks supports auto or metal')
    if model not in models or background not in ('constant', 'linear'):
        raise ValueError('unknown model or background')
    limit = operator.index(max_iter)
    if not 1 <= limit <= 256:
        raise ValueError('max_iter must be in [1, 256]')
    fields = 4 if model == 'voigt' else 3
    bg = 2 if background == 'linear' else 1
    if initial is not None:
        initial = real(initial).astype(float, copy=False)
        if initial.ndim < 2 or initial.shape[-1] != fields:
            raise ValueError(f'initial must end in [peaks, {fields}]')
        if n_peaks is None:
            n_peaks = initial.shape[-2]
        if n_peaks != initial.shape[-2]:
            raise ValueError('initial and n_peaks disagree')
    if n_peaks is None or not 1 <= operator.index(n_peaks) <= 3:
        raise ValueError('specify 1 to 3 peaks')
    k = operator.index(n_peaks)
    n = fields*k+bg
    x, y = (real(a).astype(float, copy=False) for a in (x, y))
    if x.ndim != 1 or x.size < n or not y.ndim or y.shape[-1] != x.size or not y.size:
        raise ValueError(f'expected x[samples], y[..., samples], samples >= {n}')
    m, batch = x.size, y.size//x.size
    if batch*max(m, 32) > 2**31-1:
        raise ValueError('oversized batch')
    if not np.isfinite(x).all() or not np.all(x[1:] > x[:-1]):
        raise ValueError('x must be finite and strictly increasing')
    origin, radius = x[-1]/2+x[0]/2, x[-1]/2-x[0]/2
    if radius <= 0:
        raise ValueError('grid range underflows')
    grid = np.ascontiguousarray((x-origin)/radius, dtype=np.float32)
    if not np.all(np.diff(grid) > 0):
        raise ValueError('normalized grid collapses at float32 precision')
    axes = y.shape[:-1]
    rows = y.reshape(batch, m)
    valid = np.isfinite(rows).all(axis=1, keepdims=True)
    if not valid.all():
        rows = np.where(valid, rows, 0.)
    lo = rows.min(axis=1, keepdims=True)
    hi = rows.max(axis=1, keepdims=True)
    offset = .5*hi + .5*lo
    # The maximum absolute deviation is at an endpoint, even after rounding.
    scale = np.maximum(hi-offset, offset-lo)
    scale[scale == 0] = 1
    centered = rows - offset
    centered /= scale
    data = np.ascontiguousarray(centered, np.float32)
    del centered
    p = np.zeros((batch, n), np.float32)
    shape = p[:, k+bg:].reshape(batch, k, fields-1)
    with np.errstate(over='ignore', invalid='ignore'):
        if initial is None:
            chunk = max(1, 1_000_000//m)
            for i in range(0, batch, chunk):
                shape[i:i+chunk] = _estimate(grid, data[i:i+chunk], k, model, bg == 2)
        else:
            start = np.broadcast_to(initial, axes+(k, fields)).reshape(batch, k, fields)
            p[:, :k] = start[..., 0]/scale/(radius if fields == 4 else 1)
            shape[..., 0] = (start[..., 1]-origin)/radius
            shape[..., 1:] = start[..., 2:]/radius
    data[~valid[:, 0]] = np.nan
    residuals = np.empty_like(data)
    status = np.empty(axes, np.int32)
    iterations = np.empty_like(status)
    rc = _native()(_ptr(grid), _ptr(data), _ptr(p), _ptr(p), _ptr(residuals),
                   _ptr_i32(status), _ptr_i32(iterations), batch, m, k,
                   models.index(model), bg, limit)
    if rc:
        raise RuntimeError(f'Metal multi-peak fit failed (rc={rc})')
    order = np.argsort(shape[..., 0], axis=1)
    index = np.arange(batch)[:, None], order
    with np.errstate(over='ignore', invalid='ignore'):
        sorted_shape = shape[index].astype(float)*radius
        centers = sorted_shape[..., 0]+origin
        widths = sorted_shape[..., 1:]
        amplitudes = p[index]*scale*(radius if fields == 4 else 1)
        coeff = p[:, k:k+bg]*scale
        coeff[:, :1] += offset
        if bg == 2:
            coeff[:, 1] /= radius
            coeff[:, 0] -= origin*coeff[:, 1]
        residuals = residuals*scale
        rss = np.sum(residuals**2, axis=1)
    for values in (centers, widths, amplitudes, coeff, rss):
        status.reshape(-1)[~np.isfinite(values.reshape(batch, -1)).all(axis=1)] = 2
    return PeakFitResult(centers.reshape(axes+(k,)), amplitudes.reshape(axes+(k,)),
                         widths.reshape(axes+((k, 2) if fields == 4 else (k,))),
                         coeff.reshape(axes+(bg,)), residuals.reshape(y.shape),
                         rss.reshape(axes), status, iterations)
