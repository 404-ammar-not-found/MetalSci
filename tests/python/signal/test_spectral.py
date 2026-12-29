import math

import numpy as np
import pytest

import metalsci as ms
from metalsci.testing import assert_close


@pytest.mark.parametrize("n", [1, 2, 8, 256, 4096])
def test_fft(n):
    a = np.random.default_rng(42).normal(size=(n, 2)).astype("f")
    for x in [a, a[:, 0]]:
        data = (
            x[:, 0].astype(float) + 1j * x[:, 1]
            if x.ndim == 2
            else x.astype(float)
        )
        ref = np.fft.fft(data)
        got = ms.fft.fft(ms.tensor(x))
        assert (
            ms.testing.relative_error(got, np.stack([ref.real, ref.imag], 1))
            < 1e-6
        )
        assert_close(
            ms.fft.ifft(got),
            np.stack([data.real, data.imag], 1),
            rtol=1e-5,
            atol=2e-6,
        )


def test_convolution():
    a, b = np.arange(17, dtype="f"), np.array([-1.0, 2.0, 7.0, 1.0], "f")
    assert_close(
        ms.fft.convolve(ms.tensor(a), ms.tensor(b)),
        np.convolve(a, b),
        rtol=0,
        atol=0,
    )
    with pytest.raises(ms.errors.ShapeError):
        ms.fft.fft(ms.ones(7))


def test_nonuniform_and_special():
    x = np.array([-3.0, -0.5, 0.0, 2.0, 9.0], "f")
    y = x**2
    q = np.linspace(-10, 10, 2001, dtype="f")
    t, u, v = map(ms.tensor, (q, x, y))
    assert_close(
        ms.interp_grid(t, u, v), np.interp(q, x, y), atol=1e-6, rtol=2e-7
    )
    assert_close(
        ms.integrate.trapezoid_grid(v, u),
        [np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2)],
        atol=0,
        rtol=0,
    )
    assert_close(
        ms.special.expit(t),
        1 / (1 + np.exp(-q.astype(float))),
        atol=1e-7,
        rtol=2e-7,
    )
    assert_close(
        ms.special.erf(t), [math.erf(i) for i in q], atol=5e-7, rtol=0
    )


def test_rk4():
    x = ms.tensor([1.0, 2.0])
    coarse, fine = [
        ms.integrate.rk4(lambda t, y: -y, x, 0.0, 1.0, steps=n) for n in [2, 8]
    ]
    ref = np.array([1.0, 2.0]) / np.e
    assert (
        ms.testing.relative_error(fine, ref)
        < ms.testing.relative_error(coarse, ref) / 50
    )
    assert_close(fine, ref, atol=0, rtol=3e-6)
    with pytest.raises(ms.errors.ShapeError):
        ms.integrate.rk4(lambda t, y: ms.ones(3), x, 0.0, 1.0, steps=1)
