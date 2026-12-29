import numpy as np
import pytest

import metalsci as ms


def test_draws():
    rng = ms.random.MetalGenerator(0)
    u = rng.uniform((65536,)).numpy()
    # First word of the Philox4x32-10 zero-key, zero-counter reference vector.
    assert u[0] == ((0x6627E8D5 >> 9) + 0.5) * 2**-23
    assert 0 < u.min() < u.max() < 1
    assert abs(u.mean() - 0.5) < 0.005
    assert not np.array_equal(u, rng.uniform(u.shape).numpy())
    assert np.array_equal(
        u, ms.random.MetalGenerator(0).uniform(u.shape).numpy()
    )
    with pytest.raises(ValueError):
        ms.random.MetalGenerator(2**32)


@pytest.mark.parametrize("resident", [False, True])
def test_trial_blocks(resident):
    run = ms.stats.monte_carlo_metal if resident else ms.stats.monte_carlo
    values = np.array(
        [[2, 4], [1, 2], [8, 9], [0, 3], [12, 1]], dtype=np.float32
    )
    blocks = iter(np.split(values, [2, 4]))

    def simulate(rng, count):
        block = next(blocks)
        assert len(block) == count
        return ms.tensor(block) if resident else block

    mean, error = run(simulate, 5, batch_size=2)
    np.testing.assert_allclose(
        mean.numpy() if resident else mean, values.mean(0), rtol=1e-6
    )
    expected = values.std(0, ddof=1) / np.sqrt(len(values))
    np.testing.assert_allclose(
        error.numpy() if resident else error, expected, rtol=1e-6
    )
    blocks = iter((values[:2], values[2:4, 0]))
    with pytest.raises(ValueError, match="shape"):
        run(simulate, 4, batch_size=2)


def test_metal_trials(monkeypatch):
    def simulate(rng, count):
        return rng.normal((count, 2)) * 2 + 4

    with monkeypatch.context() as patch:
        patch.setattr(
            ms.DeviceBuffer, "download", lambda *args: pytest.fail("download")
        )
        mean, se = ms.stats.monte_carlo_metal(simulate, 131073, seed=5)
    rng = ms.random.MetalGenerator(5)
    samples = np.concatenate(
        [simulate(rng, n).numpy() for n in (65536, 65536, 1)]
    ).astype(float)
    np.testing.assert_allclose(mean.numpy(), samples.mean(0), atol=1e-6)
    np.testing.assert_allclose(
        se.numpy(), samples.std(0, ddof=1) / np.sqrt(len(samples)), rtol=2e-6
    )
    np.testing.assert_allclose(mean.numpy(), 4, atol=0.025)
    np.testing.assert_allclose(
        se.numpy(), 2 / np.sqrt(len(samples)), rtol=0.01
    )
    with pytest.raises(ValueError):
        ms.stats.monte_carlo_metal(lambda r, n: np.ones(n), 5)


@pytest.mark.parametrize("count", [1, 17, 257, 2049, 65537])
def test_resident_particle_moments(count):
    x = np.random.default_rng(9).normal(size=(count, 3))
    logw = -0.5 * np.sum(x * x, axis=1)
    w = np.exp(logw)
    w /= w.sum()
    result = ms.control.particle_filter_metal(
        [0], x, lambda p, r: p, lambda p, z: (p * p).sum(1) * -0.5, seed=12
    )
    expected = w @ x
    np.testing.assert_allclose(result.states[0], expected, atol=2e-5)
    np.testing.assert_allclose(
        result.covariances[0],
        ((x - expected).T * w) @ (x - expected),
        atol=2e-5,
    )


def test_particle_noise_replay():
    def run(seed):
        return ms.control.particle_filter_metal(
            [0.5, 1, 2],
            ms.zeros((4096, 1)),
            lambda p, r: p + r.normal(p.shape),
            lambda p, z: (p - z) * (p - z) * -0.5,
            seed=seed,
        )

    expected = ms.kalman_filter(
        [[0.5], [1], [2]], [[1]], [[1]], [[1]], [[1]], [0], [[0]], device="cpu"
    )
    result = run(23)
    np.testing.assert_array_equal(result.states, run(23).states)
    np.testing.assert_allclose(result.states, expected.states, atol=0.08)
    np.testing.assert_allclose(
        result.covariances, expected.covariances, atol=0.08
    )


def test_systematic_replay():
    def run():
        return ms.control.particle_filter_metal(
            [0, 0],
            [[0], [1], [2], [3]],
            lambda p, r: p,
            lambda p, z: ms.tensor([-np.inf, 0, -np.inf, -np.inf]),
            seed=11,
        )

    result = run()
    np.testing.assert_array_equal(result.states, [[1], [1]])
    np.testing.assert_array_equal(result.covariances, 0)
    with pytest.raises(ValueError, match="log weights"):
        ms.control.particle_filter_metal(
            [0], [[0]], lambda p, r: p, lambda p, z: ms.tensor([-np.inf])
        )
