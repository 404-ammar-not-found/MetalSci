"""Independent float64 validation and failure isolation for batched fitting."""

import numpy as np
import pytest
from scipy.optimize import least_squares

from metalsci.optimize import curve_fit


def gaussian(x, a, c, w, b):
    return a * np.exp(-0.5 * ((x - c) / w) ** 2) + b


def exponential(x, a, tau, b):
    return a * np.exp(-x / tau) + b


@pytest.mark.parametrize("samples", [17, 64, 129])
@pytest.mark.parametrize("fn", [gaussian, exponential])
def test_noisy_against_scipy(samples, fn):
    rng = np.random.default_rng(71)
    x = np.linspace(0, 6, samples)
    p0 = np.array([1.0, 3.0, 0.8, 0.0] if fn is gaussian else [1.0, 1.0, 0.0])
    truth = p0 + rng.uniform(-0.25, 0.25, (24, len(p0)))
    y = fn(x, *truth.T[..., None]) + rng.normal(0, 0.01, (24, samples))
    r = curve_fit(fn.__name__, x, y.reshape(2, 12, samples), p0)
    assert r.params.shape == (2, 12, len(p0)) and r.status.shape == (2, 12)
    assert r.converged.all(), r.status
    for i, row in enumerate(y):
        ref = least_squares(lambda p: fn(x, *p) - row, p0, method="lm")
        assert ref.success
        np.testing.assert_allclose(
            r.params.reshape(24, -1)[i], ref.x, atol=6e-5, rtol=4e-5
        )
        np.testing.assert_allclose(
            r.rss.flat[i], 2 * ref.cost, rtol=1e-4, atol=1e-8
        )


def test_bad_rows_do_not_poison_neighbors():
    x = np.linspace(-4, 4, 63)
    y = np.tile(gaussian(x, 1, 0.3, 0.8, 0.1), (7, 1))
    p = np.tile([1.0, 0.0, 1.0, 0.0], (7, 1))
    p[1, 2] = 0
    y[2, 0] = np.nan
    y[3] = 2
    p[4, 0] = 0
    p[5, 3] = np.inf
    r = curve_fit("gaussian", x, y, p)
    np.testing.assert_array_equal(r.status, [0, 2, 2, 3, 3, 2, 0])
    np.testing.assert_array_equal(r.params[0], r.params[-1])
    np.testing.assert_allclose(r.params[0], [1.0, 0.3, 0.8, 0.1], atol=2e-5)
    assert not curve_fit("gaussian", np.ones_like(x), y[0], p[0]).converged


def test_iteration_limit_and_noncontiguous_input():
    x = np.linspace(0, 5, 96)[::2]
    y = exponential(x, 1.3, 0.65, 0.05)
    r = curve_fit("exponential", x, y, [1, 1, 0], max_iter=1)
    assert r.status == 1 and r.iterations == 1 and not r.converged
    assert r.params.shape == (3,) and r.rss.shape == ()
    np.testing.assert_allclose(
        r.rss, np.sum((exponential(x, *r.params) - y) ** 2), rtol=1e-4
    )
    exact = curve_fit("exponential", x, y, [1.3, 0.65, 0.05])
    assert exact.iterations == 0 and exact.converged


def test_invalid_arguments():
    x = np.arange(10.0)
    for model, y, p in [
        ("custom", x, [1, 1, 0]),
        ("gaussian", x, [1, 1, 0]),
        ("exponential", x[:-1], [1, 1, 0]),
        ("exponential", x, np.ones((2, 3))),
        ("exponential", np.zeros((0, 10)), [1, 1, 0]),
    ]:
        with pytest.raises(ValueError):
            curve_fit(model, x, y, p)
    with pytest.raises(TypeError):
        curve_fit("exponential", x, x + 1j, [1, 1, 0])
    for limit in [0, 257]:
        with pytest.raises(ValueError):
            curve_fit("exponential", x, x, [1, 1, 0], max_iter=limit)


@pytest.mark.parametrize("fn", [gaussian, exponential])
@pytest.mark.parametrize("batch", [1, 257])
def test_mlx_resident(fn, batch):
    mx = pytest.importorskip("mlx.core")
    from metalsci import mlx

    x = np.linspace(0, 6, 67, dtype="f")
    p = [1.0, 3.0, 0.8, 0.0] if fn is gaussian else [1.0, 1.0, 0.0]
    y = np.tile(fn(x, *p), (batch, 1)) + 0.05
    expected = curve_fit(fn.__name__, x, y, p)
    result = mlx.curve_fit(fn.__name__, mx.array(x), mx.array(y), mx.array(p))
    assert isinstance(result.params, mx.array)
    assert mx.all(result.converged).item()
    np.testing.assert_allclose(
        np.asarray(result.params), expected.params, atol=2e-6
    )
    np.testing.assert_array_equal(np.asarray(result.status), expected.status)
