"""End-to-end warmed Metal timings; optionally compare joint SciPy fits."""

import argparse
from time import perf_counter

import numpy as np

from metalsci.optimize import fit_peaks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument(
        "--scipy",
        type=int,
        default=0,
        help="number of rows for independent comparison",
    )
    args = parser.parse_args()
    x = np.linspace(-5, 5, 201)
    start = np.array([[1.0, -0.6, 0.5], [1.0, 0.6, 0.5]])

    def model(p):
        a, c, w, b, d, s, offset, slope = p
        return (
            a * np.exp(-0.5 * ((x - c) / w) ** 2)
            + b * np.exp(-0.5 * ((x - d) / s) ** 2)
            + offset
            + slope * x
        )

    y = model([2, -0.7, 0.6, 1.5, 0.7, 0.6, 0.3, 0.05])
    rows = y + np.random.default_rng(0).normal(0, 0.001, (args.batch, x.size))
    for initial in (None, start):
        elapsed = []
        for _ in range(6):
            t = perf_counter()
            r = fit_peaks(
                x,
                rows,
                2,
                initial=initial,
                background="linear",
                backend="metal",
            )
            elapsed.append(perf_counter() - t)
        print(
            "auto" if initial is None else "explicit",
            f"{np.median(elapsed[1:]) * 1e3:.2f} ms",
            f"{r.converged.sum()}/{args.batch} converged",
        )
    if args.scipy:
        from scipy.optimize import least_squares

        subset = rows[: args.scipy]
        t = perf_counter()
        refs = [
            least_squares(
                lambda p: model(p) - row, np.r_[start.ravel(), 0.0, 0.0]
            )
            for row in subset
        ]
        print(f"SciPy {len(refs)} rows {(perf_counter() - t) * 1e3:.2f} ms")
        if (
            not all(ref.success for ref in refs)
            or not r.converged[: len(refs)].all()
        ):
            raise RuntimeError("comparison contains unsuccessful fits")
        centers = np.array([ref.x[[1, 4]] for ref in refs])
        print(
            "max center difference",
            np.max(np.abs(centers - r.centers[: len(refs)])),
        )


if __name__ == "__main__":
    main()
