"""Compare identical preallocated work with separate vs single blocking submissions."""

import sys
from pathlib import Path

import numpy as np

import metalsci as ms

if __package__:
    from .._timing import measure
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _timing import measure


def compare(n):
    rng = np.random.default_rng(17)
    a, b, c, d = (
        ms.tensor(rng.standard_normal((n, n), dtype=np.float32))
        for _ in range(4)
    )
    eager, tmp, result = (ms.empty(a.shape) for _ in range(3))

    def separate():
        ms.add(a, b, out=eager)
        ms.mul(eager, c, out=tmp)
        ms.sub(tmp, d, out=eager)

    with ms.PointwisePlan(a.shape, ("add", b), ("mul", c), ("sub", d)) as plan:
        rows = measure(
            {
                "separate": separate,
                "scheduled": lambda: plan.execute(a, out=result),
            },
            31,
        )
        ms.testing.assert_same_bits(result, eager)
        for name, row in rows.items():
            print(
                f"{n:4} {name:10} {row['median_us']:8.2f} ± {row['mad_us']:.2f} µs"
            )


if __name__ == "__main__":
    print(ms.device_name(), "median ± MAD, (a+b)*c-d")
    for size in (64, 512, 1024):
        compare(size)
