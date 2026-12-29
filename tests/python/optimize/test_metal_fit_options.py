"""Exercise the options kernel explicitly; no automatic routing in parity checks."""

import numpy as np
import pytest
from scipy.special import voigt_profile

from metalsci.optimize import curve_fit


@pytest.mark.parametrize(
    "model", ["gaussian", "exponential", "lorentzian", "voigt", "gaussian2d"]
)
@pytest.mark.parametrize("absolute", [True, False])
def test_weighted_covariance(model, absolute):
    x = np.linspace(-4, 4, 97)
    grid = x
    if model == "gaussian":
        signal = np.exp(-0.5 * ((x - 0.5) / 0.8) ** 2)
    elif model == "exponential":
        signal = np.exp(-x / 2)
    elif model == "lorentzian":
        signal = 1 / (1 + ((x - 0.3) / 0.8) ** 2)
    elif model == "voigt":
        signal = 2 * voigt_profile(x - 0.3, 0.6, 0.25)
    else:
        v = np.linspace(-3, 3, 21)
        grid = (x, v)
        signal = np.exp(
            -0.5 * (((x - 0.5) / 0.8) ** 2 + ((v[:, None] + 0.1) / 0.7) ** 2)
        )
    y = signal + np.random.default_rng(15).normal(
        0, 0.001, (2, 3, *signal.shape)
    )
    w = np.linspace(0.3, 1.7, len(x))
    w[:4] = 0
    opts = dict(weights=w, covariance=True, absolute_sigma=absolute)
    gpu = curve_fit(model, grid, y, backend="metal", **opts)
    ref = curve_fit(model, grid, y, backend="scipy", **opts)
    assert (
        gpu.backend == "metal" and gpu.converged.all() and ref.converged.all()
    )
    np.testing.assert_allclose(gpu.params, ref.params, atol=3e-5, rtol=3e-5)
    np.testing.assert_allclose(gpu.rss, ref.rss, rtol=0.002, atol=1e-9)
    # Dimensionless covariance errors, including off-diagonals close to zero.
    scale = ref.stderr[..., :, None] * ref.stderr[..., None, :]
    np.testing.assert_allclose(
        gpu.covariance / scale, ref.covariance / scale, atol=0.001
    )


def test_bounds_and_invalid_rows():
    x = np.linspace(-4, 4, 97)
    signal = np.exp(-0.5 * ((x - 0.5) / 0.8) ** 2)
    y = np.stack([signal, signal[::-1], signal, signal])
    start = np.tile([1.0, 0.0, 0.8, 0.0], (4, 1))
    start[2, 1] = 0.4
    weights = np.ones_like(y)
    weights[3, 3:] = 0
    opts = dict(
        weights=weights,
        bounds=([-2, -0.2, 0.1, -2], [2, 0.2, 2, 2]),
        covariance=True,
    )
    gpu = curve_fit("gaussian", x, y, start, backend="metal", **opts)
    ref = curve_fit("gaussian", x, y, start, backend="scipy", **opts)
    np.testing.assert_array_equal(gpu.status, [0, 0, 2, 3])
    np.testing.assert_allclose(gpu.params[:2], ref.params[:2], atol=3e-5)
    np.testing.assert_allclose(gpu.params[:2, 1], [0.2, -0.2])
    assert np.isnan(gpu.covariance).all()


def test_zero_weight_outlier_and_degrees_of_freedom():
    x = np.linspace(-3, 3, 31)
    y = np.exp(-0.5 * x**2)
    y[0] = 100
    w = np.ones_like(x)
    w[0] = 0
    r = curve_fit("gaussian", x, y, [1, 0, 1, 0], weights=w, covariance=True)
    assert r.converged and r.backend == "metal" and r.rss > 9900
    np.testing.assert_allclose(r.params, [1, 0, 1, 0], atol=1e-6)
    w[:] = 0
    w[[7, 12, 15, 20]] = 1
    r = curve_fit("gaussian", x, y, [1, 0, 1, 0], weights=w, covariance=True)
    assert r.converged and np.isnan(r.stderr).all()
