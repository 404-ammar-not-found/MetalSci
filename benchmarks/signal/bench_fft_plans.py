"""Completed FFT plan setup and replay; run once per METALSCI_DYLIB build."""

import argparse

import numpy as np
import scipy.fft

import metalsci as ms

if __package__:
    from .._timing import measure
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _timing import measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=31)
    args = parser.parse_args()
    rng = np.random.default_rng(81)
    print(ms.device_name(), ms.library_path())
    for shape, axes in [
        ((16, 48, 64), (-2, -1)),
        ((8, 257), (-1,)),
        ((4, 1031), (-1,)),
        ((64, 1024), (-1,)),
    ]:
        data = rng.standard_normal(shape, dtype="f")
        x = ms.tensor(data)
        expected = np.fft.fftn(data.astype(float), axes=axes)
        plan = ms.fft.FFTPlan(shape, axes)
        out = plan.execute(x)
        error = np.linalg.norm(out.numpy() - expected) / np.linalg.norm(
            expected
        )
        assert error < 2e-6
        timings = measure(
            {
                "setup": lambda: ms.fft.FFTPlan(shape, axes),
                "replay": lambda: plan.execute(x, out=out),
                "scipy": lambda: scipy.fft.fftn(data, axes=axes),
            },
            args.reps,
        )
        print(shape, f"relative error {error:.2g}", timings)


if __name__ == "__main__":
    main()
