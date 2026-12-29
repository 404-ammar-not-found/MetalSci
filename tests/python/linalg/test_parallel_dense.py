import numpy as np
import pytest

import metalsci as ms
from metalsci.testing import assert_close, assert_same_bits


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("transpose", [False, True])
def test_parallel_triangular(upper, transpose):
    rng = np.random.default_rng(42)
    n = 517
    a = rng.standard_normal((n, n), dtype="f") / n + np.eye(n, dtype="f")
    rhs = rng.standard_normal((n, 3), dtype="f")
    x, b = map(ms.tensor, (a, rhs))
    result = ms.linalg.solve_triangular(
        x, b, upper=upper, transpose=transpose, parallel=True
    )
    assert_same_bits(
        result,
        ms.linalg.solve_triangular(x, b, upper=upper, transpose=transpose),
    )
    tri = np.triu(a) if upper else np.tril(a)
    assert_close(
        (tri.T if transpose else tri).astype(float) @ result.numpy(),
        rhs,
        rtol=5e-6,
        atol=1e-6,
    )


def test_parallel_refine():
    rng = np.random.default_rng(11)
    a = rng.standard_normal((257, 257), dtype="f")
    a = a @ a.T + np.eye(257, dtype="f") * 10
    b = rng.standard_normal(257, dtype="f")
    A, B = ms.tensor(a), ms.tensor(b)
    x = ms.linalg.solve_spd(A, B, parallel=True)
    assert (
        ms.testing.relative_error(x, np.linalg.solve(a.astype(float), b))
        < 1e-7
    )
    r = ms.linalg.residual(A, x, B, parallel=True)
    assert_close(r, b - a.astype(float) @ x.numpy(), rtol=1e-6, atol=1e-12)
    assert_close(
        ms.linalg.norm(A, parallel=True),
        [np.linalg.norm(a.astype(float))],
        rtol=2e-7,
        atol=0,
    )
    for value in [1e25, 1e-25, 0.0, np.inf, np.nan]:
        assert_close(
            ms.linalg.norm(ms.full(257, value), parallel=True),
            [np.sqrt(257) * value],
            rtol=2e-7,
            atol=0,
            equal_nan=True,
        )
