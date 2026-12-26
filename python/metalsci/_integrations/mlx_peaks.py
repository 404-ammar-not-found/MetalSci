"""Resident f32 spectral fits. No evaluation or host reads of MLX inputs."""
from functools import cache
from importlib.resources import files
import operator

import mlx.core as mx

from ..optimize import PeakFitResult


@cache
def _kernel():
    root = files('metalsci').joinpath('_kernels')
    header = '\n'.join(root.joinpath(name).read_text(encoding='utf8')
                       for name in ('voigt.metal', 'multi_peak.metal'))
    return mx.fast.metal_kernel(
        name='metalsci_multi_peak', input_names=['x', 'y', 'initial'],
        output_names=['params', 'residual', 'status', 'iterations'],
        header='#define METALSCI_MLX 1\n' + header,
        source='''uint tid = thread_position_in_grid.x;
                  Spectrum d = {SAMPLES, PEAKS, MODEL, BG, LIMIT};
                  fit_spectrum(x, y, initial, params, residual, status, iterations,
                               d, tid/32, tid%32);''',
        compile_options={'math_mode': 'safe'})


def _real(a):
    if not isinstance(a, mx.array):
        a = mx.array(a)
    if not (mx.issubdtype(a.dtype, mx.integer) or mx.issubdtype(a.dtype, mx.floating)):
        raise TypeError('expected real numeric arrays')
    return a.astype(mx.float32)


def _estimate(x, rows, k, model, linear):
    """GPU analogue of optimize._peaks._estimate on normalized spectra."""
    m = x.size
    edge = max(1, m//20)
    left = rows[:, :edge].mean(axis=1, keepdims=True)
    right = rows[:, -edge:].mean(axis=1, keepdims=True)
    baseline = (left+right)/2 + ((right-left)*x/2 if linear else 0)
    z = mx.maximum(rows-baseline, 0)
    z = mx.concatenate([z[:, :1], (z[:, :-2]+2*z[:, 1:-1]+z[:, 2:])/4,
                        z[:, -1:]], axis=1)
    interior = z[:, 1:-1]
    scores = mx.where((interior >= z[:, :-2]) & (interior > z[:, 2:]), interior, 0)
    centers = []
    for i in range(k):
        c = mx.take(x[1:-1], mx.argmax(scores, axis=1, keepdims=True))
        centers.append(c)
        if i < k-1:
            scores = mx.where(mx.abs(x[1:-1]-c) < max(.05, 4/m), 0, scores)

    # Split a single unresolved band across its half-height extent.
    height = z.max(axis=1, keepdims=True)
    half = z >= .5*height
    lo = mx.take(x, mx.argmax(half, axis=1, keepdims=True))
    hi = mx.take(x[::-1], mx.argmax(half[:, ::-1], axis=1, keepdims=True))
    span = mx.maximum(hi-lo, 4*k/m)
    missing = scores.max(axis=1, keepdims=True) < .12*height
    split = (hi+lo)/2 + span*((mx.arange(k, dtype=mx.float32)+.5)/k-.5)
    centers = mx.sort(mx.where(missing, split, mx.concatenate(centers, axis=1)), axis=1)
    width = span/(k*(2.35 if model == 'gaussian' else 2))
    if k > 1:
        gap = (centers[:, 1:]-centers[:, :-1]).min(axis=1, keepdims=True)
        width = mx.minimum(width, gap*.45)
    width = mx.broadcast_to(mx.maximum(width, 2/m), centers.shape)
    widths = [.65*width, .45*width] if model == 'voigt' else [width]
    return mx.stack([centers, *widths], axis=2)


def fit_peaks(x, y, n_peaks=None, *, model='gaussian', background='constant',
              initial=None, max_iter=60):
    """Fit 1–3 peaks on increasing x[samples] to y[..., samples] on the GPU.

    As in metalsci.optimize.fit_peaks, specify n_peaks for positive peak
    detection or initial[..., peaks, fields] for explicit seeds. Fields are
    [height, center, sigma] (Gaussian), [height, center, HWHM] (Lorentzian)
    or [area, center, sigma, gamma] (Voigt). Returns a lazy PeakFitResult
    with MLX arrays. Inputs and physical outputs use f32; invalid grids
    (including collapse at f32 precision) set every status to 2.
    """
    models = ('gaussian', 'lorentzian', 'voigt')
    if model not in models or background not in ('constant', 'linear'):
        raise ValueError('unknown model or background')
    limit = operator.index(max_iter)
    if not 1 <= limit <= 256:
        raise ValueError('max_iter must be in [1, 256]')
    fields = 4 if model == 'voigt' else 3
    bg = 2 if background == 'linear' else 1
    with mx.stream(mx.gpu):
        if initial is not None:
            initial = _real(initial)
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
        x, y = _real(x), _real(y)
        if x.ndim != 1 or x.size < n or not y.ndim or y.shape[-1] != x.size or not y.size:
            raise ValueError(f'expected x[samples], y[..., samples], samples >= {n}')
        m, batch = x.size, y.size//x.size
        if batch*max(m, 32) > 2**31-1:
            raise ValueError('oversized batch')
        axes = y.shape[:-1]
        origin, radius = x[-1]/2+x[0]/2, x[-1]/2-x[0]/2
        grid = (x-origin)/radius
        valid_grid = (mx.all(mx.isfinite(grid)) & (radius > 0) &
                      mx.all(grid[1:] > grid[:-1]) & mx.all(x[1:] > x[:-1]))
        rows = y.reshape(batch, m)
        lo = rows.min(axis=1, keepdims=True)
        hi = rows.max(axis=1, keepdims=True)
        offset = .5*hi + .5*lo
        scale = mx.maximum(hi-offset, offset-lo)
        scale = mx.where(scale == 0, 1, scale)
        valid = valid_grid & mx.all(mx.isfinite(rows), axis=1, keepdims=True)
        data = mx.where(valid, (rows-offset)/scale, float('nan'))
        area_factor = radius if fields == 4 else 1
        if initial is None:
            shape = _estimate(grid, data, k, model, bg == 2)
            amps = mx.zeros((batch, k))
        else:
            start = mx.broadcast_to(initial, axes+(k, fields)).reshape(batch, k, fields)
            amps = start[..., 0]/scale/area_factor
            shape = mx.concatenate([(start[..., 1:2]-origin)/radius,
                                    start[..., 2:]/radius], axis=2)
        p = mx.concatenate([amps, mx.zeros((batch, bg)), shape.reshape(batch, -1)], axis=1)
        p, residuals, status, iterations = _kernel()(
            inputs=[grid, data, p],
            template=[('SAMPLES', m), ('PEAKS', k), ('MODEL', models.index(model)),
                      ('BG', bg), ('LIMIT', limit)],
            grid=(batch*32, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[p.shape, data.shape, (batch,), (batch,)],
            output_dtypes=[mx.float32, mx.float32, mx.int32, mx.int32], stream=mx.gpu)

        shape = p[:, k+bg:].reshape(batch, k, fields-1)
        order = mx.argsort(shape[..., 0], axis=1)
        shape = mx.take_along_axis(shape, order[..., None], axis=1)*radius
        centers, widths = shape[..., 0]+origin, shape[..., 1:]
        amplitudes = mx.take_along_axis(p[:, :k], order, axis=1)*scale*area_factor
        coeff = p[:, k:k+1]*scale+offset
        if bg == 2:
            slope = p[:, k+1:k+2]*scale/radius
            coeff = mx.concatenate([coeff-origin*slope, slope], axis=1)
        residuals = residuals*scale
        rss = mx.sum(residuals*residuals, axis=1)
        finite = mx.isfinite(rss)
        for a in (centers, widths, amplitudes, coeff):
            finite = finite & mx.all(mx.isfinite(a.reshape(batch, -1)), axis=1)
        status = mx.where(finite, status, 2)
        return PeakFitResult(centers.reshape(axes+(k,)), amplitudes.reshape(axes+(k,)),
                             widths.reshape(axes+((k, 2) if fields == 4 else (k,))),
                             coeff.reshape(axes+(bg,)), residuals.reshape(y.shape),
                             rss.reshape(axes), status.reshape(axes), iterations.reshape(axes),
                             backend='mlx')
