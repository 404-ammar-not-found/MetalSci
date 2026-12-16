"""Model conventions, sample layout and vectorized initial estimates."""
import numpy as np


# (parameter count, indices constrained to be strictly positive)
MODELS = {'gaussian': (4, (2,)), 'exponential': (3, (1,)),
          'lorentzian': (4, (2,)), 'voigt': (5, (2, 3)),
          'gaussian2d': (6, (3, 4))}


def real(a):
    a = np.asarray(a)
    if a.dtype.kind not in 'iuf':
        raise TypeError('expected real numeric arrays')
    return a


def layout(model, x, y):
    """Normalize a rectangular image or 1D traces to a shared flat grid."""
    y = real(y)
    if model == 'gaussian2d':
        u, v = map(real, x)
        if u.ndim != 1 or v.ndim != 1 or min(u.size, v.size) < 3:
            raise ValueError('gaussian2d requires (x_axis, y_axis), each with at least 3 points')
        if y.shape[-2:] != (v.size, u.size):
            raise ValueError('expected images [..., len(y_axis), len(x_axis)]')
        return np.stack(np.meshgrid(u, v)).reshape(2, -1), y.reshape(*y.shape[:-2], -1)
    x = real(x)
    if x.ndim != 1 or not y.ndim or y.shape[-1] != x.size:
        raise ValueError('expected x[samples] and y[..., samples]')
    return x, y


def evaluate(model, x, p):
    """Evaluate one parameter vector or an entire batch on the same grid."""
    if callable(model):
        return real(model(x, *p))
    a, t, *rest = np.moveaxis(p[..., None], -2, 0)
    if model == 'exponential':
        return a*np.exp(-x/t) + rest[0]
    if model == 'gaussian2d':
        cy, sx, sy, b = rest
        return a*np.exp(-.5*(((x[0]-t)/sx)**2 + ((x[1]-cy)/sy)**2)) + b
    if model == 'voigt':
        from scipy.special import voigt_profile
        sigma, gamma, b = rest
        return a*voigt_profile(x-t, sigma, gamma) + b
    w, b = rest
    z = (x-t)/w
    return (a/(1+z*z) if model == 'lorentzian' else a*np.exp(-.5*z*z)) + b


def estimate(model, x, y):
    """Use extrema and half height; both positive peaks and dips are supported."""
    x = x.astype(float, copy=False)
    y = y.astype(float, copy=False)
    if model == 'exponential':
        first, last = np.argmin(x), np.argmax(x)
        b = y[..., last].astype(float)
        height = y[..., first] - b
        target = b + height/np.e
        i = np.argmin(abs(y-target[..., None]), axis=-1)
        tau = np.maximum(x[i]-x[first], np.ptp(x)/max(1, x.size-1))
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            return np.stack((height*np.exp(x[first]/tau), tau, b), axis=-1)
    # Estimate the baseline from the border, not the tallest sample.
    if model == 'gaussian2d':
        border = np.any((x == x.min(axis=1, keepdims=True)) |
                        (x == x.max(axis=1, keepdims=True)), axis=0)
        axes = x
    else:
        border = np.argsort(x)[[0, -1]]
        axes = x[None]
    b = np.median(y[..., border], axis=-1).astype(float)
    d = y - b[..., None]
    peak = np.argmax(abs(d), axis=-1)
    a = np.take_along_axis(d, peak[..., None], axis=-1)[..., 0]
    half = d*np.sign(a[..., None]) >= .5*abs(a[..., None])
    widths = []
    for axis in axes:
        left = np.min(np.where(half, axis, np.inf), axis=-1)
        right = np.max(np.where(half, axis, -np.inf), axis=-1)
        spacing = np.ptp(axis) / max(1, np.unique(axis).size-1)
        widths.append(np.maximum((right-left+spacing)/2, spacing))
    c, w = axes[0][peak], widths[0]
    if model == 'gaussian2d':
        params = (a, c, axes[1][peak], w/1.17741, widths[1]/1.17741, b)
    elif model == 'voigt':
        from scipy.special import voigt_profile
        sigma, gamma = .6*w, .45*w
        params = (a/voigt_profile(0, sigma, gamma), c, sigma, gamma, b)
    else:
        params = (a, c, w if model == 'lorentzian' else w/1.17741, b)
    return np.stack(params, axis=-1)
