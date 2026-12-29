"""Compare completed CSR schedules and e-means permutation modes on one device."""

import argparse
import sys
from pathlib import Path

import numpy as np

import metalsci as ms

if __package__:
    from .._timing import measure
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _timing import measure


def replay(reps):
    """Compare warmed resident snapshots, including scheduling and completion."""

    def expression(x, scale):
        shared = x * scale
        z = shared + shared
        for _ in range(42):
            z = z + shared
        return z - shared

    compiled = ms.compile_pointwise(expression, dag=True, broadcast=True)
    print(ms.device_name())
    for rows in (32, 256, 1024):
        x = ms.randn(rows, 256, seed=40)
        y = ms.randn(256, seed=41)
        ms.testing.assert_same_bits(expression(x, y), compiled(x, y))
        print(
            "DAG",
            x.shape,
            measure(
                {
                    "eager": lambda: expression(x, y),
                    "native": lambda: compiled(x, y),
                },
                reps,
            ),
        )
    for batch, n in ((256, 32), (16, 64), (4, 128)):
        _, report = ms.scheduling.calibrate(batch, n, reps, lu=True)
        print("LU", batch, n, report["lu"])


def run(reps):
    rng = np.random.default_rng(7)
    lengths = rng.integers(0, 5, size=32768)
    lengths[::32] = 512
    nz = int(lengths.sum())
    a = ms.sparse.CSR(
        rng.normal(size=nz),
        rng.integers(0, 512, size=nz),
        np.r_[0, lengths.cumsum()],
        (len(lengths), 512),
    )
    print(ms.device_name())
    for width in (1, 4, 16, 32):
        x = ms.tensor(rng.normal(size=(512, width)))
        out = ms.empty((len(lengths), width))
        calls = {
            mode: lambda mode=mode: a.matmul(x, out=out, schedule=mode)
            for mode in ("stored", "length", "auto")
        }
        ref = calls["stored"]().numpy().view("u4")
        for fn in calls.values():
            np.testing.assert_array_equal(ref, fn().numpy().view("u4"))
        print("CSR width", width, measure(calls, reps))
    data = rng.normal(size=(16384, 16))
    calls = {
        str(mode): lambda mode=mode: ms.emeans(
            data,
            16,
            seed=3,
            epochs=3,
            batch_size=2048,
            device="resident",
            gpu_shuffle=mode,
        )
        for mode in (False, True, "parallel")
    }
    for name, fit in calls.items():
        model = fit()
        error = np.square(data - model.centers[model.labels]).sum()
        np.testing.assert_allclose(error, model.inertia, rtol=1e-6)
        print(name, "training MSE", error / len(data))
    print("resident fits", measure(calls, reps))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=31)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    (replay if args.replay else run)(args.reps)
