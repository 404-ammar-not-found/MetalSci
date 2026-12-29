"""Model conventions, sample layout and vectorized initial estimates."""

from types import MappingProxyType

import numpy as np

from .._validation import real_array as real

# (parameter count, indices constrained to be strictly positive)
MODELS = MappingProxyType(
    {
        "gaussian": (4, (2,)),
        "exponential": (3, (1,)),
        "lorentzian": (4, (2,)),
        "voigt": (5, (2, 3)),
        "gaussian2d": (6, (3, 4)),
    }
)


def layout(model, x, y):
    """Normalize a rectangular image or 1D traces to a shared flat grid."""
    y = real(y)
    if model == "gaussian2d":
        u, v = map(real, x)
        if u.ndim != 1 or v.ndim != 1 or min(u.size, v.size) < 3:
            raise ValueError(
                "gaussian2d requires (x_axis, y_axis), each with at least 3 points"
            )
        if y.shape[-2:] != (v.size, u.size):
            raise ValueError("expected images [..., len(y_axis), len(x_axis)]")
        return np.stack(np.meshgrid(u, v)).reshape(2, -1), y.reshape(
            *y.shape[:-2], -1
        )
    x = real(x)
    if x.ndim != 1 or not y.ndim or y.shape[-1] != x.size:
        raise ValueError("expected x[samples] and y[..., samples]")
    return x, y


def evaluate(model, x, p):
    """Evaluate one parameter vector or an entire batch on the same grid."""
    if callable(model):
        return real(model(x, *p))
    a, t, *rest = np.moveaxis(p[..., None], -2, 0)
    if model == "exponential":
        return a * np.exp(-x / t) + rest[0]
    if model == "gaussian2d":
        cy, sx, sy, b = rest
        return (
            a
            * np.exp(-0.5 * (((x[0] - t) / sx) ** 2 + ((x[1] - cy) / sy) ** 2))
            + b
        )
    if model == "voigt":
        from scipy.special import voigt_profile

        sigma, gamma, b = rest
        return a * voigt_profile(x - t, sigma, gamma) + b
    w, b = rest
    z = (x - t) / w
    return (
        a / (1 + z * z) if model == "lorentzian" else a * np.exp(-0.5 * z * z)
    ) + b


def despike(model, x, y):
    """Median-filter only the seed data, never the residuals or weights."""
    if model == "gaussian2d":
        h, w = np.unique(x[1]).size, np.unique(x[0]).size
        if h * w != x.shape[-1]:  # repeated coordinates
            return y
        image = y.reshape(-1, h, w)
        padded = np.pad(image, ((0, 0), (1, 1), (1, 1)), mode="edge")
        return np.median(
            [
                image,
                padded[:, :-2, 1:-1],
                padded[:, 2:, 1:-1],
                padded[:, 1:-1, :-2],
                padded[:, 1:-1, 2:],
            ],
            axis=0,
        ).reshape(y.shape)
    if x.size < 5:  # too few independent windows to estimate a peak or decay
        return y
    order = np.argsort(x)
    ordered = y[..., order]
    filtered = np.median(
        np.lib.stride_tricks.sliding_window_view(ordered, 3, axis=-1), axis=-1
    )
    # Extend the first/last window to suppress isolated endpoint spikes too.
    ordered[..., 1:-1] = filtered
    ordered[..., 0], ordered[..., -1] = filtered[..., 0], filtered[..., -1]
    return ordered[..., np.argsort(order)]


def estimate(model, x, y):
    """Use extrema, half height or image moments for positive peaks and dips."""
    x = x.astype(float, copy=False)
    y = y.astype(float, copy=False)
    if model == "exponential":
        first, last = np.argmin(x), np.argmax(x)
        b = y[..., last]
        height = y[..., first] - b
        target = b + height / np.e
        i = np.argmin(abs(y - target[..., None]), axis=-1)
        tau = np.maximum(x[i] - x[first], np.ptp(x) / max(1, x.size - 1))
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return np.stack((height * np.exp(x[first] / tau), tau, b), axis=-1)
    # Estimate the baseline from the border, not the tallest sample.
    if model == "gaussian2d":
        border = np.any(
            (x == x.min(axis=1, keepdims=True))
            | (x == x.max(axis=1, keepdims=True)),
            axis=0,
        )
    else:
        border = np.argsort(x)[[0, -1]]
    b = np.median(y[..., border], axis=-1)
    d = y - b[..., None]
    peak = np.argmax(abs(d), axis=-1)
    a = np.take_along_axis(d, peak[..., None], axis=-1)[..., 0]
    if model == "gaussian2d":
        # Half-height extents bridge disconnected structures. Use a centroid
        # and RMS radii of the high-contrast core, relative to the peak pixel.
        contrast = d * np.sign(a[..., None])
        mass = np.maximum(contrast - 0.25 * abs(a[..., None]), 0) ** 2
        total = mass.sum(axis=-1, keepdims=True)
        mass /= np.where(total > 0, total, 1)
        centers, widths = [], []
        for axis in x:
            origin = axis[peak]
            offset = np.sum(mass * (axis - origin[..., None]), axis=-1)
            center = origin + offset
            variance = np.sum(mass * (axis - center[..., None]) ** 2, axis=-1)
            spacing = np.ptp(axis) / max(1, np.unique(axis).size - 1)
            centers.append(center)
            widths.append(np.maximum(np.sqrt(variance), spacing))
        return np.stack((a, *centers, *widths, b), axis=-1)
    half = d * np.sign(a[..., None]) >= 0.5 * abs(a[..., None])
    left = np.min(np.where(half, x, np.inf), axis=-1)
    right = np.max(np.where(half, x, -np.inf), axis=-1)
    spacing = np.ptp(x) / max(1, np.unique(x).size - 1)
    c, w = x[peak], np.maximum((right - left + spacing) / 2, spacing)
    if model == "voigt":
        # At this fixed gamma/sigma the peak density scales as 1/w.
        sigma, gamma = 0.6 * w, 0.45 * w
        params = (a * w * 2.5, c, sigma, gamma, b)
    else:
        params = (a, c, w if model == "lorentzian" else w / 1.17741, b)
    return np.stack(params, axis=-1)
