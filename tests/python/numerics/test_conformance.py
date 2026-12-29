"""Independent controls for conditioning, exceptional values and float32 rounding."""

import numpy as np
import pytest

import metalsci as ms
from metalsci.testing import assert_ulp, backward_error


def test_diagnostic_controls():
    x = np.array([-1.0, -0.0, 0.0, 1.0], "f")
    assert_ulp(x, np.nextafter(x, np.float32(np.inf)))
    assert_ulp(x[1:2], x[2:3], maxulp=0)
    with pytest.raises(AssertionError):
        assert_ulp(x, np.nextafter(x, np.float32(np.inf)), maxulp=0)
    with pytest.raises(ValueError):
        assert_ulp(np.array([np.inf], "f"), np.ones(1, "f"))
    assert backward_error(np.eye(2), [0, 0], [0, 0]) == 0
    assert backward_error(np.eye(2), [0, 0], [1, 2]) == 1
    with pytest.raises(ValueError):
        backward_error(np.eye(2), [1, 2], [np.nan, 0])


@pytest.mark.parametrize("condition", [1, 100, 10000])
@pytest.mark.parametrize("parallel", [False, True])
def test_spd_conditioning(condition, parallel):
    q, _ = np.linalg.qr(np.random.default_rng(17).normal(size=(33, 33)))
    a = ((q * np.geomspace(1, condition, 33)) @ q.T).astype("f")
    b = np.linspace(-1, 1, 33, dtype="f")
    A, B = ms.tensor(a), ms.tensor(b)
    result = ms.linalg.solve_spd(A, B, parallel=parallel)
    ref = np.linalg.solve(a.astype(float), b)
    assert ms.testing.relative_error(result, ref) < 2e-7
    assert backward_error(A, result, B) < 1e-7
    assert backward_error(A, result + 1.0, B) > 1e-6


def test_nonfinite_rounding_paths():
    a = np.array(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            np.finfo("f").max,
            np.finfo("f").tiny,
            np.nan,
            np.inf,
        ],
        "f",
    )
    x = ms.tensor(a)
    for scalar in (np.float64(1.00000001), -0.0, 2.0):
        with np.errstate(all="ignore"):
            ref = a * np.float32(scalar)
        with ms.compile_graph(lambda v: v * scalar, x) as g:
            for y in (x * scalar, x.view() * scalar, g.execute()):
                ms.testing.assert_close(y, ref, rtol=0, atol=0, equal_nan=True)
    for mag in (1e-25, 1e25):
        data = np.array([mag, -mag], "f")
        with np.errstate(all="ignore"):
            assert np.sum(data * data) == 0 or np.isinf(np.sum(data * data))
        for parallel in (False, True):
            assert_ulp(
                ms.linalg.norm(ms.tensor(data), parallel=parallel),
                np.array([np.linalg.norm(data.astype(float))], "f"),
                maxulp=2,
            )


@pytest.mark.parametrize("backend", ["metal", "mps"])
def test_backend_precision(backend):
    rng = np.random.default_rng(123)
    a, b = rng.standard_normal((2, 65, 65), dtype="f")
    ref = a.astype(float) @ b.astype(float)
    for result in [
        ms.matmul(ms.tensor(a), ms.tensor(b), device=backend),
        ms.linalg.matmul_cpu(a, b),
    ]:
        assert ms.testing.relative_error(result, ref) < 1e-6
