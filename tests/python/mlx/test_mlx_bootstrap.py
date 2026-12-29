"""Resident samples against explicit keyed draws and the real Metal fitter."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from metalsci import mlx  # noqa: E402 — require MLX before importing its adapter


@pytest.mark.parametrize("method", ["parametric", "residual"])
def test_explicit_exponential_draws(method):
    x = mx.linspace(0, 5, 81)
    y = (
        2 * mx.exp(-x / 1.2)
        + 0.4
        + 0.02 * mx.random.normal((2, 81), key=mx.random.key(9))
    )
    sigma = mx.array([0.01, 0.05]) if method == "parametric" else None
    r = mlx.bootstrap(
        "exponential",
        x,
        y,
        [2, 1, 0.3],
        method=method,
        sigma=sigma,
        seed=80,
        n_resamples=7,
        chunk_size=3,
        confidence=0.8,
    )
    assert r.fit.backend == "mlx"
    for value in (r.samples, r.status, r.n_converged, r.lower, r.upper):
        assert isinstance(value, mx.array)
    a, tau, b = r.fit.params.T[:, :, None]
    mean = a * mx.exp(-x / tau) + b
    residual = y - mean
    residual = residual - mx.mean(residual, axis=-1, keepdims=True)
    keys = mx.random.split(mx.random.key(80), 14)
    traces = []
    for i in range(14):
        row = i % 2
        if sigma is None:
            noise = residual[row, mx.random.randint(0, 81, (81,), key=keys[i])]
        else:
            noise = sigma[row] * mx.random.normal((81,), key=keys[i])
        traces.append(mean[row] + noise)
    expected = mlx.curve_fit(
        "exponential", x, mx.stack(traces).reshape(7, 2, 81), r.fit.params
    )
    assert mx.all(expected.converged).item()
    np.testing.assert_array_equal(
        np.asarray(r.samples), np.asarray(expected.params).swapaxes(0, 1)
    )
    np.testing.assert_allclose(
        np.stack([r.lower, r.upper]),
        np.quantile(np.asarray(expected.params), [0.1, 0.9], axis=0),
        rtol=2e-7,
    )


@pytest.mark.parametrize("method", ["parametric", "residual"])
def test_gaussian_chunk_invariance_and_seed(method, monkeypatch):
    x = mx.linspace(-4, 4, 97)
    y = mx.exp(-0.5 * ((x - 0.3) / 0.8) ** 2) + 0.03 * mx.random.normal(
        (2, 2, 97), key=mx.random.key(42)
    )
    calls = []
    original = mlx.curve_fit

    def check_resident(model, grid, rows, initial, **kwargs):
        assert all(isinstance(a, mx.array) for a in (grid, rows, initial))
        calls.append(rows.shape)
        return original(model, grid, rows, initial, **kwargs)

    monkeypatch.setattr(mlx, "curve_fit", check_resident)
    args = ("gaussian", x, y, mx.array([1, 0.3, 0.8, 0]))
    r = mlx.bootstrap(
        *args, method=method, n_resamples=17, chunk_size=3, seed=17
    )
    assert calls == [(2, 2, 97)] + [(3, 97)] * 22 + [(2, 97)]
    assert r.samples.shape == (2, 2, 17, 4)
    assert mx.min(r.n_converged).item() >= 16
    assert mx.all(r.upper > r.lower).item()
    again = mlx.bootstrap(*args, method=method, n_resamples=17, seed=17)
    other = mlx.bootstrap(*args, method=method, n_resamples=17, seed=18)
    np.testing.assert_array_equal(
        np.asarray(r.samples), np.asarray(again.samples)
    )
    np.testing.assert_array_equal(
        np.asarray(r.status), np.asarray(again.status)
    )
    assert not mx.array_equal(other.samples, r.samples, equal_nan=True).item()


def test_partial_and_invalid_rows():
    x = mx.linspace(-4, 4, 97)
    peak = mx.exp(-0.5 * ((x - 0.3) / 0.8) ** 2)
    opts = dict(max_iter=4, seed=13, n_resamples=100)
    r = mlx.bootstrap(
        "gaussian", x, peak, [1, 0.3, 0.8, 0], sigma=0.2, min_success=0, **opts
    )
    assert 2 <= r.n_converged.item() < 100
    assert r.lower.shape == (4,)
    np.testing.assert_allclose(
        np.stack([r.lower, r.upper]),
        np.nanquantile(np.asarray(r.samples), [0.025, 0.975], axis=0),
        atol=2e-7,
    )
    y = mx.stack([peak, mx.ones_like(x), peak])
    r = mlx.bootstrap(
        "gaussian",
        x,
        y,
        [1, 0.3, 0.8, 0],
        sigma=[0.2, 0.2, 0],
        min_success=1,
        **opts,
    )
    assert 0 < r.n_converged[0].item() < 100
    assert mx.all(r.status[1:] == -1).item()
    assert np.isnan(np.asarray(r.samples)[np.asarray(r.status) != 0]).all()
    assert mx.all(mx.isnan(r.lower) & mx.isnan(r.upper)).item()


def test_estimated_noise_and_exact_success_threshold():
    from metalsci._integrations.mlx_bootstrap import _interval

    x = mx.linspace(-4, 4, 97)
    y = mx.exp(-0.5 * ((x - 0.3) / 0.8) ** 2) + 0.02 * mx.sin(7 * x)
    args = ("gaussian", x, y, [1, 0.3, 0.8, 0])
    estimated = mlx.bootstrap(*args, seed=20, n_resamples=20, chunk_size=1)
    known = mlx.bootstrap(
        *args, seed=20, n_resamples=20, sigma=mx.sqrt(estimated.fit.rss / 93)
    )
    np.testing.assert_array_equal(
        np.asarray(estimated.samples), np.asarray(known.samples)
    )

    # At exactly 14/100 successes, rounding .14 * 100 upwards must not reject.
    samples = mx.arange(100, dtype=mx.float32)[:, None]
    for count, threshold, accepted in [
        (14, 0.14, True),
        (14, np.nextafter(0.14, 1.0), False),
        (13, 0.14, False),
        (1, 0, False),
    ]:
        status = (mx.arange(100) >= count).astype(mx.int32)
        bounds = np.stack(_interval(samples, status, 0.8, threshold))
        if accepted:
            np.testing.assert_allclose(bounds[:, 0], [1.3, 11.7], rtol=2e-7)
        else:
            assert np.isnan(bounds).all()


def test_validation_and_no_cpu_fallback(monkeypatch):
    args = ("exponential", mx.arange(8), mx.ones(8), [2, 1, 0.3])
    for options in (
        dict(n_resamples=1),
        dict(chunk_size=0),
        dict(confidence=1),
        dict(min_success=-0.1),
        dict(method="residual", sigma=0.1),
        dict(seed=-1),
    ):
        with pytest.raises(ValueError):
            mlx.bootstrap(*args, **dict({"seed": 1}, **options))

    def unavailable():
        raise RuntimeError("GPU unavailable")

    monkeypatch.setattr(mlx, "_kernel", unavailable)
    with pytest.raises(RuntimeError, match="GPU unavailable"):
        mlx.bootstrap(*args, seed=1)
