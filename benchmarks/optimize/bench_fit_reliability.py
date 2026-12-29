"""End-to-end forced Metal fitting, including copies; no timing assertions."""

from time import perf_counter

import numpy as np

from metalsci.optimize import curve_fit


def main():
    rng = np.random.default_rng(42)
    x = np.linspace(-4, 4, 129)
    center = rng.uniform(-1, 1, (2048, 1))
    y = (
        2 * np.exp(-0.5 * ((x - center) / 0.7) ** 2)
        + 0.1
        + rng.normal(0, 0.01, (len(center), len(x)))
    )
    y[np.arange(len(y)), rng.integers(0, len(x), len(y))] += 5
    initial = np.column_stack(
        (
            np.full(len(y), 1.8),
            center + 0.1,
            np.full(len(y), 0.8),
            np.zeros(len(y)),
        )
    )
    for loss in ("linear", "huber", "soft_l1"):
        times = []
        for _ in range(8):
            start = perf_counter()
            r = curve_fit(
                "gaussian",
                x,
                y,
                initial,
                loss=loss,
                f_scale=0.03,
                backend="metal",
            )
            times.append((perf_counter() - start) * 1000)
        ok = r.converged
        error = abs(r.params[ok, 1] - center[ok, 0])
        print(
            loss,
            "status counts",
            np.bincount(r.status, minlength=5),
            "p90 center error",
            np.percentile(error, 90),
            "median ms",
            np.median(times[1:]),
        )


if __name__ == "__main__":
    main()
