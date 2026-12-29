import itertools

import numpy as np
import pytest

import metalsci as ms


@pytest.mark.parametrize("device", ["metal", "cpu"])
def test_missing_and_individual(device):
    z = np.array([[[1, np.nan], [np.nan, 2]], [[np.nan, np.nan], [3, 4]]])
    args = (np.eye(2), np.eye(2), np.zeros((2, 2)), np.eye(2), [0, 0])
    p = np.array([np.eye(2), 2 * np.eye(2)])
    result = ms.kalman_filter(z, *args, p, missing="skip", device=device)
    np.testing.assert_allclose(
        result.states,
        [[[0.5, 0], [0, 4 / 3]], [[0.5, 0], [2, 2.4]]],
        rtol=2e-6,
    )
    np.testing.assert_allclose(result.covariances[1, 1], np.diag([2 / 3, 0.4]))
    smooth = ms.control.rts_smooth(result, args[0], args[2])
    np.testing.assert_allclose(smooth.states[0], result.states[-1], atol=1e-6)
    with pytest.raises(ValueError):
        ms.kalman_filter(z, *args, p, device=device)


def test_rts_shared():
    fit = ms.kalman_filter(
        [[[1], [3]], [[2], [4]]], [[1]], [[1]], [[0]], [[1]], [0], [[1]]
    )
    smooth = ms.control.rts_smooth(fit, [[1]], [[0]])
    np.testing.assert_allclose(
        smooth.states[:, :, 0], [[1, 7 / 3], [1, 7 / 3]]
    )
    np.testing.assert_allclose(smooth.covariances, np.full((2, 1, 1), 1 / 3))
    assert fit.states[0, 0, 0] == 0.5


@pytest.mark.parametrize("method", ["extended_kalman", "unscented_kalman"])
def test_nonlinear_linear_limit(method):
    f = np.array([[1, 0.1], [0, 1.0]])
    h = np.array([[1.0, 0]])
    z = np.random.default_rng(4).normal(size=(20, 1))
    args = (np.eye(2) * 0.1, [[0.2]], [0, 0], np.eye(2))
    expected = ms.kalman_filter(z, f, h, *args, device="cpu")
    kw = {}
    if method == "extended_kalman":
        kw = dict(
            transition_jacobian=lambda x: f, observation_jacobian=lambda x: h
        )
    result = getattr(ms.control, method)(
        z, lambda x: f @ x, lambda x: h @ x, *args, **kw
    )
    np.testing.assert_allclose(result.states, expected.states, atol=1e-12)
    np.testing.assert_allclose(
        result.covariances, expected.covariances, atol=1e-12
    )


def test_particle_weights_and_replay():
    def run():
        return ms.control.particle_filter(
            [1, 1],
            [[0], [2]],
            lambda x, rng: x,
            lambda x, z: np.log([0.25, 0.75]),
            seed=4,
        )

    result = run()
    assert result.states[0, 0] == pytest.approx(1.5)
    assert result.covariances[0, 0, 0] == pytest.approx(0.75)
    np.testing.assert_array_equal(result.states, run().states)


def test_hmm_enumeration():
    initial = np.array([0.2, 0.8])
    transition = np.array([[0.8, 0.2], [0.4, 0.6]])
    emissions = np.array([[0.4, 0.6], [0.9, 0.1], [0.05, 0.95]])
    masses = {}
    posterior = np.zeros_like(emissions)
    for path in itertools.product(range(2), repeat=3):
        weight = initial[path[0]] * np.prod(emissions[np.arange(3), path])
        weight *= transition[path[0], path[1]] * transition[path[1], path[2]]
        masses[path] = weight
        posterior[np.arange(3), path] += weight
    args = initial, transition, emissions
    evidence, probability = ms.sequence.forward_backward(*args)
    score, best = ms.sequence.viterbi(*args)
    assert np.exp(evidence) == pytest.approx(sum(masses.values()))
    np.testing.assert_allclose(probability, posterior / sum(masses.values()))
    assert tuple(best) == max(masses, key=masses.get)
    assert np.exp(score) == pytest.approx(max(masses.values()))
    with pytest.raises(ValueError, match="impossible"):
        ms.sequence.forward_backward(initial, transition, emissions * 0)


def test_warping():
    assert ms.sequence.dtw([0, 1, 2], [0, 1, 1, 2]) == 0
    x = [[1, 2], [2, 3], [1, 0]]
    assert ms.sequence.dtw(x, np.zeros_like(x), window=0) == pytest.approx(
        np.linalg.norm(x)
    )
    with pytest.raises(ValueError):
        ms.sequence.dtw([1], [1, 2], window=0)
