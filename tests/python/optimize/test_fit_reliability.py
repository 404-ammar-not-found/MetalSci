import numpy as np
import pytest

from metalsci.optimize import curve_fit
from metalsci.optimize._models import evaluate


@pytest.mark.parametrize("loss", ["huber", "soft_l1"])
@pytest.mark.parametrize(
    "model,p",
    [
        ("exponential", [2, 1, 0.1]),
        ("gaussian", [2, 0.2, 0.7, 0.1]),
        ("lorentzian", [2, 0.2, 0.7, 0.1]),
        ("voigt", [2, 0.2, 0.7, 0.2, 0.1]),
        ("gaussian2d", [2, 0.2, -0.3, 0.7, 0.9, 0.1]),
    ],
)
def test_weighted_objective(model, p, loss):
    pytest.importorskip("scipy")
    grid = x = np.linspace(0 if model == "exponential" else -4, 4, 101)
    if model == "gaussian2d":
        grid = (x[::5], x[::5])
        x = np.stack(np.meshgrid(*grid)).reshape(2, -1)
    y = evaluate(model, x, np.array(p))
    y[[0, 12, 30]] += [10, 5, -2]
    y += 0.01 * np.sin(np.arange(y.size))
    if model == "gaussian2d":
        y = y.reshape(21, 21)
    weights = np.linspace(0, 2, y.shape[-1])
    options = dict(weights=weights, loss=loss, f_scale=0.05)
    fit, ref = [
        curve_fit(model, grid, y, np.array(p) * 0.9, backend=b, **options)
        for b in ("metal", "scipy")
    ]
    assert fit.backend == "metal" and fit.converged and ref.converged
    assert fit.objective.shape == ()
    np.testing.assert_allclose(fit.params, ref.params, atol=4e-5, rtol=0)
    np.testing.assert_allclose(fit.objective, ref.objective, rtol=2e-6)
    np.testing.assert_allclose(fit.rss, ref.rss, rtol=1e-5)


@pytest.mark.parametrize("loss", ["huber", "soft_l1"])
def test_accept_robust_decrease_even_when_rss_increases(loss):
    x = np.linspace(-4, 4, 101)
    peak = np.exp(-0.5 * ((x - 0.2) / 0.7) ** 2)
    y = 2 * peak + 0.1
    y[52] += 10
    previous = np.inf
    for limit in (1, 2, 40):
        r = curve_fit(
            "gaussian",
            x,
            y,
            [2.5, 0.2, 0.7, 0.1],
            backend="metal",
            loss=loss,
            f_scale=0.1,
            max_iter=limit,
        )
        assert r.rss > np.sum((2.5 * peak + 0.1 - y) ** 2)
        assert r.objective < previous
        previous = r.objective
        a = abs(evaluate("gaussian", x, r.params.astype(float)) - y) / 0.1
        rho = (
            np.where(a <= 1, a * a, 2 * a - 1)
            if loss == "huber"
            else 2 * (np.hypot(1, a) - 1)
        )
        np.testing.assert_allclose(r.objective, 0.01 * rho.sum(), rtol=1e-6)
        assert r.status == (1 if limit < 3 else 0)


def test_spikes_bounds_and_failed_rows():
    x = np.linspace(-4, 4, 101)
    y = 2 * np.exp(-0.5 * ((x - 0.2) / 0.7) ** 2) + 0.1
    y[12] += 10
    rows = np.stack([y, y * 0, y * np.nan, y]).reshape(2, 2, -1)
    r = curve_fit(
        "gaussian",
        x[::-1],
        rows[..., ::-1],
        loss="huber",
        f_scale=0.05,
        precision="f32",
        bounds=(-np.inf, [1.99, np.inf, np.inf, np.inf]),
    )
    assert r.backend == "metal" and r.objective.shape == (2, 2)
    np.testing.assert_array_equal(r.status, [[0, 3], [2, 0]])
    np.testing.assert_allclose(
        r.params[0, 0], [1.99, 0.2, 0.7, 0.1], atol=0.005
    )
    assert np.isinf(r.objective[~r.converged]).all()


@pytest.mark.parametrize(
    "opts",
    [
        dict(loss="arctan"),
        dict(loss="soft_l1", covariance=True),
        dict(loss="huber", f_scale=1e-50),
        dict(loss="soft_l1", f_scale=1e40),
    ],
)
def test_no_fallback(opts):
    x = np.arange(10.0)
    with pytest.raises(ValueError):
        curve_fit("exponential", x, np.exp(-x), backend="metal", **opts)


def test_noisy_patches():
    x = np.arange(-8.0, 9.0)
    image = 60 + 160 * np.exp(
        -0.5 * (((x - 0.4) / 3) ** 2 + ((x[:, None] + 0.5) / 2) ** 2)
    )
    images = image + np.random.default_rng(31).normal(0, 16, (4, 8, 17, 17))
    fit = curve_fit("gaussian2d", (x, x), images, backend="metal")
    assert fit.converged.all() and fit.params.shape == (4, 8, 6)
    assert np.max(abs(fit.params[..., 1:3] - [0.4, -0.5])) < 0.4
    np.testing.assert_array_equal(fit.objective, fit.rss)
