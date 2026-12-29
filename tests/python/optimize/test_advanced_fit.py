import numpy as np
import pytest
from scipy.special import voigt_profile

from metalsci.optimize import curve_fit


@pytest.mark.parametrize("model", ["gaussian", "exponential"])
def test_auto_and_refined(model):
    x = np.linspace(0, 7, 97)
    if model == "gaussian":
        p = np.array([1.173, 3.289, 0.945, 0.22])
        y = p[0] * np.exp(-0.5 * ((x - p[1]) / p[2]) ** 2) + p[3]
    else:
        p = np.array([1.173, 1.321, 0.22])
        y = p[0] * np.exp(-x / p[1]) + p[2]
    y = np.stack([y, -y])
    truth = np.stack([p, p])
    truth[1, [0, -1]] *= -1
    fast = curve_fit(model, x, y)
    fine = curve_fit(model, x, y, precision="refined")
    assert fast.backend == "metal" and fine.backend == "hybrid"
    assert fine.converged.all() and fast.converged.all()
    np.testing.assert_allclose(fine.params, truth, atol=2e-12, rtol=0)
    assert np.max(abs(fast.params - truth)) > 1e-9


def test_image_batch_axes():
    x, y = np.linspace(-4, 4, 41), np.linspace(-3, 3, 27)
    image = (
        2
        * np.exp(
            -0.5 * (((x - 0.61) / 0.5) ** 2 + ((y[:, None] + 0.3) / 0.9) ** 2)
        )
        + 0.25
    )
    r = curve_fit(
        "gaussian2d",
        (x, y),
        np.stack([image, image * 2]),
        covariance=True,
        backend="scipy",
    )
    assert r.converged.all() and r.params.shape == (2, 6)
    np.testing.assert_allclose(
        r.params[1], [4, 0.61, -0.3, 0.5, 0.9, 0.5], atol=1e-9
    )
    assert r.covariance.shape == (2, 6, 6)
    fast = curve_fit(
        "gaussian2d", (x, y), np.stack([image, image * 2]), backend="metal"
    )
    assert fast.converged.all() and fast.backend == "metal"
    np.testing.assert_allclose(fast.params, r.params, atol=3e-5)


@pytest.mark.parametrize("model", ["lorentzian", "voigt"])
def test_spectra(model):
    x = np.linspace(-6, 6, 201)
    if model == "lorentzian":
        y, truth = 2 / (1 + ((x - 0.2) / 0.7) ** 2) + 0.05, [2, 0.2, 0.7, 0.05]
    else:
        y, truth = (
            2 * voigt_profile(x - 0.2, 0.45, 0.15) + 0.05,
            [2, 0.2, 0.45, 0.15, 0.05],
        )
    r = curve_fit(model, x, y)
    assert r.converged and r.backend == "metal"
    ref = curve_fit(model, x, y, backend="scipy")
    np.testing.assert_allclose(ref.params, truth, atol=1e-9)
    np.testing.assert_allclose(r.params, ref.params, atol=5e-6)


def line(x, a, b):
    return a * x + b


def test_custom_weighted_covariance():
    x = np.linspace(0, 5, 51)
    y = 1.5 * x + 2 + np.sin(x * 3) * 0.1
    w = np.linspace(0, 1, len(x))
    j = np.stack([x, np.ones_like(x)], axis=1)
    cov = np.linalg.inv(j.T @ (w[:, None] * j))
    p = cov @ j.T @ (w * y)
    r = curve_fit(
        line, x, y, [1, 1], weights=w, covariance=True, absolute_sigma=True
    )
    assert r.converged
    np.testing.assert_allclose(r.params, p)
    np.testing.assert_allclose(r.covariance, cov)
    np.testing.assert_allclose(r.stderr, np.sqrt(np.diag(cov)))
    r = curve_fit(line, x, y, [1, 1], weights=w, covariance=True)
    np.testing.assert_allclose(r.covariance, cov * (w @ (j @ p - y) ** 2) / 48)


def test_robust_and_bounds():
    x = np.linspace(0, 5, 51)
    y = 1.5 * x + 2
    y[-1] += 100
    r = curve_fit(line, x, y, [1, 1], loss="huber", f_scale=0.05)
    assert r.converged and abs(r.params[0] - 1.5) < 0.002
    b = curve_fit(
        line, x, y, [1, 1], bounds=([0, 0], [1.3, 10]), covariance=True
    )
    assert (
        b.converged
        and np.isclose(b.params[0], 1.3)
        and np.isnan(b.stderr).all()
    )


def test_input_errors_and_isolation():
    x = np.linspace(0, 5, 51)
    y = np.exp(-x)
    for kwargs in [
        dict(loss="cauchy", covariance=True),
        dict(weights=-1),
        dict(bounds=(1, 0)),
        dict(precision="f64", backend="metal"),
        dict(backend="metal", loss="cauchy"),
        dict(backend="hybrid", weights=1),
    ]:
        with pytest.raises(ValueError):
            curve_fit("exponential", x, y, **kwargs)
    with pytest.raises(ValueError):
        curve_fit(line, x, y)
    r = curve_fit(
        "exponential", x, np.stack([y, y * np.nan, y * 0]), precision="f64"
    )
    np.testing.assert_array_equal(r.status, [0, 2, 3])
