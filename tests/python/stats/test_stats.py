"""Fixed-seed inference checks on actual Metal refits."""

import numpy as np
import pytest

from metalsci import stats
from metalsci.optimize import curve_fit


X = np.linspace(-4, 4, 97)
PEAK = np.exp(-0.5 * ((X - 0.3) / 0.8) ** 2)


@pytest.mark.parametrize("method", ["parametric", "residual"])
def test_coverage_and_chunk_invariance(method):
    y = PEAK + np.random.default_rng(42).normal(0, 0.03, (10, 10, X.size))
    opts = dict(seed=123, method=method, n_resamples=250, backend="metal")
    r = stats.bootstrap("gaussian", X, y, **opts)
    assert r.fit.backend == "metal" and r.samples.shape == (10, 10, 250, 4)
    assert r.n_converged.min() >= 245
    covered = (r.lower[..., 1] <= 0.3) & (0.3 <= r.upper[..., 1])
    assert 85 <= covered.sum() <= 99
    again = stats.bootstrap("gaussian", X, y, chunk_size=721, **opts)
    np.testing.assert_array_equal(r.samples, again.samples)
    np.testing.assert_array_equal(r.status, again.status)
    other = stats.bootstrap(
        "gaussian", X, y, seed=124, method=method, n_resamples=2
    )
    assert not np.array_equal(r.samples[..., :2, :], other.samples)


@pytest.mark.parametrize("method", ["parametric", "residual"])
def test_draws_match_explicit_refits(method):
    x = np.linspace(0, 5, 80)
    rng = np.random.default_rng(17)
    y = 2 * np.exp(-x / 1.2) + 0.4 + rng.normal(0, 0.02, (2, len(x)))
    sigma = np.array([0.01, 0.05]) if method == "parametric" else None
    r = stats.bootstrap(
        "exponential",
        x,
        y,
        method=method,
        sigma=sigma,
        seed=80,
        n_resamples=7,
        chunk_size=3,
        confidence=0.8,
    )
    a, tau, b = r.fit.params.astype(float).T[:, :, None]
    mean = a * np.exp(-x / tau) + b
    rng = np.random.default_rng(80)
    shape = (7, 2, len(x))
    if sigma is not None:
        noise = rng.standard_normal(shape) * sigma[:, None]
    else:
        residual = y - mean
        residual -= residual.mean(axis=-1, keepdims=True)
        noise = residual[
            np.arange(2)[:, None], rng.integers(len(x), size=shape)
        ]
    ref = curve_fit(
        "exponential", x, mean + noise, r.fit.params, backend="metal"
    )
    assert ref.converged.all()
    np.testing.assert_array_equal(r.samples, ref.params.swapaxes(0, 1))
    np.testing.assert_allclose(
        [r.lower, r.upper], np.quantile(ref.params, [0.1, 0.9], axis=0)
    )


def test_nonconvergence_excluded_not_imputed():
    r = stats.bootstrap(
        "gaussian",
        X,
        [PEAK, np.ones_like(X)],
        [1, 0.3, 0.8, 0],
        max_iter=4,
        sigma=0.2,
        seed=13,
        n_resamples=100,
        min_success=0.95,
    )
    assert 0 < r.n_converged[0] < 95
    assert not r.fit.converged[1] and np.all(r.status[1] == -1)
    assert np.isnan(r.samples[r.status != 0]).all()
    assert np.isnan(r.lower).all() and np.isnan(r.upper).all()


@pytest.mark.parametrize(
    "count, threshold, accepted",
    [
        (14, 0.14, True),
        (14, np.nextafter(0.14, 1.0), False),
        (13, 0.14, False),
        (1, 0, False),
    ],
)
def test_exact_success_threshold(monkeypatch, count, threshold, accepted):
    def controlled_refits(model, x, y, *args, **kwargs):
        result = curve_fit(model, x, y, *args, **kwargs)
        if y.ndim == 2:
            result.status[:] = np.arange(100) >= count
        return result

    monkeypatch.setattr(stats, "curve_fit", controlled_refits)
    result = stats.bootstrap(
        "gaussian",
        X,
        PEAK,
        [1, 0.3, 0.8, 0],
        seed=20,
        n_resamples=100,
        sigma=0.01,
        min_success=threshold,
    )
    assert result.n_converged == count
    assert np.isfinite([result.lower, result.upper]).all() == accepted


def test_partial_bootstrap_uses_only_successes():
    r = stats.bootstrap(
        "gaussian",
        X,
        PEAK,
        [1, 0.3, 0.8, 0],
        max_iter=4,
        sigma=0.2,
        seed=13,
        n_resamples=100,
        min_success=0,
    )
    assert 2 <= r.n_converged < 100
    expected = np.quantile(r.samples[r.status == 0], [0.025, 0.975], axis=0)
    np.testing.assert_allclose([r.lower, r.upper], expected)


def test_image_and_voigt():
    v = np.linspace(-3, 3, 19)
    image = PEAK * np.exp(-0.5 * v[:, None] ** 2)
    r = stats.bootstrap(
        "gaussian2d", (X, v), image, seed=2, n_resamples=12, sigma=0.01
    )
    assert r.lower.shape == (6,) and r.n_converged == 12
    voigt = pytest.importorskip("scipy.special").voigt_profile
    r = stats.bootstrap(
        "voigt",
        X,
        voigt(X - 0.3, 0.6, 0.25),
        seed=2,
        n_resamples=12,
        sigma=0.001,
    )
    assert r.upper.shape == (5,) and r.n_converged == 12
    y = voigt(X - 0.3, 0.6, 0.25) + np.random.default_rng(9).normal(
        0, 0.001, len(X)
    )
    c = stats.compare_models(["gaussian", "voigt"], X, y)
    assert c.bic[1] < c.bic[0]
    np.testing.assert_allclose(
        c.bic - c.aic, (np.log(X.size) - 2) * np.array([5, 6])
    )


@pytest.mark.parametrize("sigma", [None, 0.03])
def test_comparison(sigma):
    lorentz = 1 / (1 + ((X - 0.3) / 0.8) ** 2)
    y = np.array([[PEAK, lorentz]]) + np.random.default_rng(42).normal(
        0, 0.03, (1, 2, X.size)
    )
    c = stats.compare_models(["gaussian", "lorentzian"], X, y, sigma=sigma)
    assert c.aic.shape == (1, 2, 2)
    for score in (c.aic, c.bic):
        np.testing.assert_array_equal(score.argmin(axis=-1), [[0, 1]])
    for i, f in enumerate(c.fits):
        assert f.converged.all() and f.backend == "metal"
        variance = f.rss.astype(float) / X.size if sigma is None else sigma**2
        ll = -0.5 * (
            X.size * np.log(2 * np.pi * variance)
            + f.rss.astype(float) / variance
        )
        k = 5 if sigma is None else 4
        np.testing.assert_allclose(c.aic[..., i], 2 * k - 2 * ll)
        np.testing.assert_allclose(c.bic[..., i], k * np.log(X.size) - 2 * ll)


def test_bad_inputs_and_no_fallback(monkeypatch):
    for opts in [
        dict(sigma=0),
        dict(method="residual", sigma=1),
        dict(confidence=1),
        dict(n_resamples=1),
        dict(chunk_size=0),
        dict(backend="scipy"),
    ]:
        with pytest.raises(ValueError):
            stats.bootstrap("gaussian", X, PEAK, **opts)
    with pytest.raises(ValueError):
        stats.compare_models(
            ["gaussian", "lorentzian"], X, PEAK, sigma=np.ones(X.size)
        )
    c = stats.compare_models(["gaussian", "lorentzian"], X, np.ones_like(X))
    assert np.isnan(c.bic).all() and np.isnan(c.aic).all()

    def unavailable(*args, backend, **kwargs):
        assert backend == "metal"
        raise RuntimeError("Metal unavailable")

    monkeypatch.setattr(stats, "curve_fit", unavailable)
    with pytest.raises(RuntimeError, match="Metal unavailable"):
        stats.bootstrap("gaussian", X, PEAK, backend="metal")
