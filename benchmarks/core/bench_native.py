"""Compare native scheduling against Python orchestration."""

import sys
from pathlib import Path

import numpy as np

import metalsci as ms
from metalsci._capi import tensor as native

if __package__:
    from .._timing import measure
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _timing import measure


def python_fft(x):
    x = ms.stack([x, ms.zeros(x.size)], axis=1)
    outputs = [ms.empty(x.shape) for _ in range(2)]
    commands = []
    for stage in range(x.shape[0].bit_length() - 1):
        dest = outputs[stage % 2]
        commands.append(
            (13, x._buffer(), None, dest._buffer(), dict(left=(2 << stage,)))
        )
        x = dest
    native.arrays(commands)
    return x


def python_spd(a, b, steps, parallel):
    lower = ms.linalg.cholesky(a)
    work = ms.empty(b.shape)

    def correction(rhs):
        ms.linalg.solve_triangular(lower, rhs, out=work, parallel=parallel)
        return ms.linalg.solve_triangular(
            lower, work, transpose=True, parallel=parallel
        )

    x = correction(b)
    for _ in range(steps):
        x = x + correction(ms.linalg.residual(a, x, b, parallel=parallel))
    return x


def compare(name, before, after):
    ms.testing.assert_same_bits(before(), after())
    print(name, measure({"Python": before, "native": after}, 31))


if __name__ == "__main__":
    rng = np.random.default_rng(17)
    x = ms.tensor(rng.normal(size=4096))
    compare(
        "RK4",
        lambda: ms.integrate.rk4(lambda t, y: -y, x, 0, 1, steps=8),
        lambda: ms.integrate.rk4_autonomous(lambda y: -y, x, 0, 1, steps=8),
    )
    compare("FFT", lambda: python_fft(x), lambda: ms.fft.fft(x))
    rows = x.reshape(64, 64)
    compare(
        "variance",
        lambda: ms.squared_sum(rows - rows.mean(1, keepdims=True), 1) / 64,
        lambda: ms.variance(rows, 1),
    )
    compare(
        "quadrature",
        lambda: (
            ms.sum_axis(
                rows[:, :-1].contiguous() * 0.5
                + rows[:, 1:].contiguous() * 0.5,
                1,
            )
            * 0.25
        ),
        lambda: ms.trapezoid(rows, dx=0.25),
    )
    m = rng.normal(size=(128, 128))
    a, b = ms.tensor(m.T @ m + np.eye(128)), ms.tensor(rng.normal(size=128))
    compare(
        "SPD",
        lambda: python_spd(a, b, 2, True),
        lambda: ms.linalg.solve_spd(a, b, parallel=True),
    )
