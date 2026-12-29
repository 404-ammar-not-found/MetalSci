"""Resident graph, reduction and allocation controls. Run without competing GPU jobs."""

import sys
from pathlib import Path

import numpy as np

import metalsci as ms

if __package__:
    from .._timing import measure
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _timing import measure


def report(calls):
    for name, row in measure(calls, 31).items():
        print(f"{name:20} {row['median_us']:8.2f} ± {row['mad_us']:.2f} µs")


def mixed():
    a, b, bias = ms.ones((128, 64)), ms.eye(64), ms.ones(64)
    tmp, y, result, eager = (
        ms.empty(a.shape),
        ms.empty(a.shape),
        ms.empty(128),
        ms.empty(128),
    )

    def separate():
        ms.matmul(a, b, out=tmp)
        ms.add(tmp, bias, out=y)
        ms.mean(y, 1, out=eager)

    with ms.Graph() as g:
        g.matmul(a, b, out=tmp)
        g.pointwise("add", tmp, bias, out=y)
        g.reduce(y, 1, mean=True, out=result)
        report({"eager": separate, "mixed graph": g.execute})
        ms.testing.assert_same_bits(result, eager)


def reductions():
    data = np.random.default_rng(7).standard_normal((8, 131072), dtype="f")
    x, squares = ms.tensor(data), ms.empty(data.shape)
    outputs = [ms.empty(8) for _ in range(3)]
    with ms.Graph() as split, ms.Graph() as fused, ms.Graph() as serial:
        split.pointwise("mul", x, x, out=squares)
        split.reduce(squares, 1, parallel=True, out=outputs[0])
        fused.reduce(x, 1, parallel=True, square=True, out=outputs[1])
        serial.reduce(x, 1, square=True, out=outputs[2])
        report(
            {
                "split parallel": split.execute,
                "fused parallel": fused.execute,
                "fused serial": serial.execute,
            }
        )
        ms.testing.assert_same_bits(outputs[0], outputs[1])
        for out in outputs:
            ms.testing.assert_close(
                out, (data.astype(float) ** 2).sum(1), atol=0, rtol=2e-7
            )


def bandwidth():
    shape = (1024, 8192)
    x, tmp = ms.ones(shape), ms.empty(shape)
    a, b = ms.empty(shape[0]), ms.empty(shape[0])
    with ms.Graph() as split, ms.Graph() as fused:
        split.pointwise("mul", x, x, out=tmp)
        split.reduce(tmp, 1, parallel=True, out=a)
        fused.reduce(x, 1, parallel=True, square=True, out=b)
        report({"large split": split.execute, "large fused": fused.execute})
        ms.testing.assert_same_bits(a, b)


def allocations():
    def allocate():
        ms.empty((1024, 1024)).close()

    report({"fresh 4 MiB": allocate})
    with ms.MemoryPool(4 << 20) as pool:
        report({"cached 4 MiB": allocate})
        assert pool.hits >= 31


if __name__ == "__main__":
    print(ms.device_name(), "median ± MAD")
    mixed()
    reductions()
    bandwidth()
    allocations()
