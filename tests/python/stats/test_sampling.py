import numpy as np
import pytest

import metalsci as ms


def test_correlation():
    x = np.random.default_rng(4).normal(size=(100, 6))
    np.testing.assert_allclose(
        ms.stats.correlation(x), np.corrcoef(x.T), atol=1e-6
    )
    x[:, 0] = 1
    result = ms.stats.correlation(ms.tensor(x)).numpy()
    assert np.isnan(result[:, 0]).all()


def test_monte_carlo():
    samples = np.random.default_rng(3).normal(size=(101, 3))
    mean, se = ms.stats.monte_carlo(
        lambda rng, n: rng.normal(size=(n, 3)), 101, batch_size=10, seed=3
    )
    np.testing.assert_allclose(mean, samples.mean(0))
    np.testing.assert_allclose(
        se, samples.std(0, ddof=1) / np.sqrt(len(samples))
    )


def test_resampling():
    data = np.arange(12).reshape(6, 2)
    low, high = ms.stats.bootstrap_ci(
        data, lambda x: x.mean(0), seed=5, n_resamples=100
    )
    estimates = np.random.default_rng(5).choice(6, (100, 6))
    np.testing.assert_allclose(
        [low, high],
        np.quantile(data[estimates].mean(1), [0.025, 0.975], axis=0),
    )
    stat, p = ms.stats.permutation_test(
        np.zeros(8), np.ones(8), lambda x, y: x.mean() - y.mean(), seed=4
    )
    assert stat == -1 and 0 < p < 0.01


def test_density():
    x = np.random.default_rng(9).normal(size=(51, 3))
    q = x[:9]
    h = 0.6
    d = ((q[:, None] - x) ** 2).sum(axis=2)
    expected = np.exp(-d / (2 * h * h)).mean(1) / (np.sqrt(2 * np.pi) * h) ** 3
    np.testing.assert_allclose(
        ms.stats.gaussian_kde(x, q, h, block_size=4), expected, rtol=2e-6
    )


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_batched_nonlinear(device):
    grid = np.linspace(0, 1, 21)
    params = np.array([[1, -0.4], [2, -0.7], [1.1, -1.5]])

    def model(p):
        return p[:, 0, None] * np.exp(p[:, 1, None] * grid)

    def jac(p):
        return np.stack(
            [np.exp(p[:, 1, None] * grid), model(p) * grid], axis=-1
        )

    result, cost, done = ms.optimize.batched_least_squares(
        lambda x: model(x) - model(params),
        jac,
        np.tile([1.0, -0.4], (3, 1)),
        device=device,
    )
    assert done.all() and cost.max() < 1e-11
    np.testing.assert_allclose(result, params, atol=2e-6)


def test_optimizers():
    pytest.importorskip("scipy")

    def f(x):
        return float(np.sum((x - 2) ** 2))

    assert ms.optimize.lbfgs(f, [0]).x[0] == pytest.approx(2)
    assert ms.optimize.lbfgs(f, [0], bounds=[(-1, 1)]).x[0] == pytest.approx(1)
    assert ms.optimize.least_squares(lambda x: x**2 - 4, [1]).x[
        0
    ] == pytest.approx(2)
    assert ms.optimize.differential_evolution(f, [(-5, 5)], seed=2).fun < 1e-10
