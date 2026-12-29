"""Compare serial and opt-in parallel dense paths with preallocated results."""

import sys
from pathlib import Path

import numpy as np

import metalsci as ms

if __package__:
    from .._timing import measure
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _timing import measure


def compare(name, op, args, shape):
    a, b = ms.empty(shape), ms.empty(shape)
    rows = measure(
        {
            "serial": lambda: op(*args, out=a),
            "parallel": lambda: op(*args, out=b, parallel=True),
        },
        15,
    )
    ms.testing.assert_close(a, b, atol=1e-7, rtol=1e-6)
    print(name, rows)


if __name__ == "__main__":
    n = 1024
    rng = np.random.default_rng(4)
    matrix = ms.tensor(
        np.eye(n, dtype="f") + rng.standard_normal((n, n), dtype="f") / n
    )
    x = ms.ones(n)
    compare("norm", ms.linalg.norm, (matrix,), 1)
    compare("residual", ms.linalg.residual, (matrix, x, x), n)
    compare("triangular", ms.linalg.solve_triangular, (matrix, x), n)
