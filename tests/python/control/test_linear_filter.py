from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

import metalsci as ms

tracker = run_path(
    str(Path(__file__).resolve().parents[3] / "examples/control/kalman.py")
)
model, simulate, kf_numpy = (
    tracker["model"],
    tracker["simulate"],
    tracker["kf_numpy"],
)


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_batched_tracker(device):
    f, q, h, r = model()
    x, p, _, z = simulate(67, 80, seed=13)
    expected, covariance = kf_numpy(z, x, p, f, q, h, r)
    result = ms.kalman_filter(z, f, h, q, r, x, p, device=device)
    assert result.states.dtype == (
        np.float32 if device == "metal" else np.float64
    )
    assert result.covariances.shape == (80, 4, 4)
    tol = 2e-5 if device == "metal" else 1e-12
    np.testing.assert_allclose(result.states, expected, rtol=tol, atol=tol)
    np.testing.assert_allclose(
        result.covariances, covariance[:, 0], atol=1e-13
    )
    np.testing.assert_array_equal(
        result.covariances, result.covariances.transpose(0, 2, 1)
    )
    assert np.linalg.eigvalsh(result.covariances).min() > 0


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_scalar_predict_before_update(device):
    result = ms.control.kalman_filter(
        [[4]], [[2]], [[1]], [[1]], [[5]], [1], [[1]], device=device
    )
    np.testing.assert_allclose(result.states, [[3]])
    np.testing.assert_allclose(result.covariances, [[[2.5]]])


def test_resume_with_individual_initial_states():
    f, q, h, r = model()
    _, p, _, z = simulate(3, 10, seed=0)
    x = np.arange(12).reshape(3, 4)
    full = ms.kalman_filter(z, f, h, q, r, x, p)
    first = ms.kalman_filter(z[:4], f, h, q, r, x, p)
    rest = ms.kalman_filter(
        z[4:], f, h, q, r, first.states[-1], first.covariances[-1]
    )
    np.testing.assert_allclose(rest.states, full.states[4:], atol=1e-6)
    for i in range(3):
        single = ms.kalman_filter(z[:, i], f, h, q, r, x[i], p)
        np.testing.assert_allclose(single.states, full.states[:, i], atol=1e-6)


def test_metal_state_limit():
    for n in (16, 17):
        args = (
            [[1]],
            np.eye(n),
            np.ones((1, n)),
            np.zeros((n, n)),
            [[1]],
            np.zeros(n),
            np.eye(n),
        )
        expected = ms.kalman_filter(*args, device="cpu")
        if n == 16:
            np.testing.assert_allclose(
                ms.kalman_filter(*args).states, expected.states
            )
        else:
            with pytest.raises(ms.errors.ShapeError):
                ms.kalman_filter(*args)


@pytest.mark.parametrize(
    "field,value",
    [
        ("observations", [[np.nan]]),
        ("observations", []),
        ("observations", [[1, 2]]),
        ("initial_state", [1]),
        ("initial_covariance", [[1, 2], [2, 1]]),
        ("process_noise", [[1, 1], [0, 1]]),
        ("measurement_noise", [[-1]]),
        ("transition", [[1, 1]]),
        ("device", "other"),
    ],
)
def test_invalid_model(field, value):
    args = dict(
        observations=[[1]],
        transition=np.eye(2),
        observation=[[1, 0]],
        process_noise=np.eye(2),
        measurement_noise=[[1]],
        initial_state=[0, 0],
        initial_covariance=np.eye(2),
    )
    args[field] = value
    with pytest.raises(ValueError):
        ms.kalman_filter(**args)


def test_singular_innovation():
    with pytest.raises(ValueError, match="step 0"):
        ms.kalman_filter([[1]], [[1]], [[1]], [[0]], [[0]], [0], [[0]])
