"""Measure metadata-only views and blocking arithmetic with and without output reuse."""

from timeit import repeat
from statistics import median

import numpy as np

import metalsci as ms

if __package__:
    from .._timing import measure
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _timing import measure


def main():
    print(ms.device_name(), "median ± MAD (µs), 31 alternating samples")
    rng = np.random.default_rng(1)
    for n in (64, 1024):
        a = rng.standard_normal((n, n), dtype=np.float32)
        b = rng.standard_normal((n, n), dtype=np.float32)
        with ms.tensor(a) as x, ms.tensor(b) as y, ms.empty(a.shape) as out:
            view_us = (
                median(repeat(lambda: x.reshape(-1), number=1000, repeat=7))
                * 1000
            )
            print(f"{n}×{n} reshape: {view_us:.2f} µs")
            cases = {
                "add": (lambda: x + y, lambda: ms.add(x, y, out=out), a + b),
                "scale": (lambda: x * 2, lambda: ms.mul(x, 2, out=out), a * 2),
                "transpose": (
                    lambda: x.T,
                    lambda: ms.transpose(x, out=out),
                    a.T,
                ),
            }
            for name, (allocate, reuse, ref) in cases.items():
                rows = measure({"allocate": allocate, "reuse": reuse}, 31)
                for fn in (allocate, reuse):
                    np.testing.assert_array_equal(fn().numpy(), ref)
                for path, row in rows.items():
                    print(
                        f"  {name:10} {path:9} {row['median_us']:8.2f} ± {row['mad_us']:.2f}"
                    )


if __name__ == "__main__":
    main()
