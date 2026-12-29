import numpy as np
import pytest

import metalsci as ms
from metalsci._capi import tensor as native


@pytest.mark.parametrize("steps", [1, 8, 129])
def test_rk4_native_recurrence(steps):
    x = ms.tensor(np.linspace(0.1, 1.0, 11))
    before = x.numpy()
    calls = []

    def slope(y):
        calls.append(1)
        return -(y * y)

    got = ms.integrate.rk4_autonomous(slope, x, 0, 1, steps=steps)
    assert len(calls) == 4
    ref = ms.integrate.rk4(lambda t, y: -(y * y), x, 0, 1, steps=steps)
    ms.testing.assert_same_bits(got, ref)
    ms.testing.assert_same_bits(x, before)
    if steps >= 8:
        np.testing.assert_allclose(
            got.numpy(), before / (1 + before), rtol=2e-6
        )


def test_invalid_recurrence():
    x = ms.ones((2, 3))
    with pytest.raises(ms.errors.ShapeError):
        ms.integrate.rk4_autonomous(lambda y: y.sum(1), x, 0, 1, steps=3)
    with pytest.raises(ValueError):
        ms.integrate.rk4_autonomous(lambda y: -y, x, 0, 1, steps=0)


@pytest.mark.parametrize("steps", [0, 1, 2, 5])
@pytest.mark.parametrize("parallel", [False, True])
def test_native_corrections_preserve_order(steps, parallel):
    rng = np.random.default_rng(41)
    m = rng.normal(size=(31, 31))
    a = ms.tensor(m.T @ m + 0.01 * np.eye(31))
    b = ms.tensor(rng.normal(size=31))
    lower = ms.linalg.cholesky(a)

    def solve(rhs):
        work = ms.linalg.solve_triangular(lower, rhs, parallel=parallel)
        return ms.linalg.solve_triangular(
            lower, work, parallel=parallel, transpose=True
        )

    x = solve(b)
    for _ in range(steps):
        x = x + solve(ms.linalg.residual(a, x, b, parallel=parallel))
    ms.testing.assert_same_bits(
        ms.linalg.solve_spd(a, b, steps=steps, parallel=parallel), x
    )


def test_native_guards_and_generation_isolation():
    pool = ms.MemoryPool(64)
    with pool:
        live = ms.ones(16)
    with pool:
        live.close()
        assert pool.cached_bytes == 0
        x, y = ms.ones(6), ms.ones(12)
        with pytest.raises(ms.errors.ExecutionError):
            native.fft(x._buffer(), y._buffer(), False)
        with pytest.raises(ms.errors.ExecutionError):
            native.corrections(
                x._buffer(), x._buffer(), x._buffer(), y._buffer(), 2, False
            )
        np.testing.assert_array_equal(y.numpy(), np.ones(12))


def test_emeans_revival_failure_and_noncontiguous(monkeypatch):
    data = np.asfortranarray(np.arange(120.0).reshape(30, 4))
    a = ms.emeans(data, 3, batch_size=7, epochs=2)
    b = ms.emeans(data.copy(), 3, batch_size=7, epochs=2)
    np.testing.assert_array_equal(a.labels, b.labels)

    def fail(*args):
        raise RuntimeError("donor failure")

    monkeypatch.setattr(ms.cluster, "_revive", fail)
    with pytest.raises(RuntimeError, match="donor failure"):
        ms.emeans(np.zeros((20, 2)), 4, batch_size=2)
