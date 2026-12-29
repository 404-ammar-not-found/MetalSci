"""End-to-end host sampling, Metal refits and percentile reduction."""

from time import perf_counter

import numpy as np

from metalsci import device_name, stats


def main():
    x = np.linspace(-4, 4, 97)
    y = np.exp(-0.5 * ((x - 0.3) / 0.8) ** 2) + np.random.default_rng(
        42
    ).normal(0, 0.03, (100, len(x)))
    print(device_name(), "100 curves x 250 replicates x 97 observations")
    for method in ("parametric", "residual"):
        baseline = None
        for chunk in (100, 1024, 25000):
            times = []
            for _ in range(4):
                start = perf_counter()
                r = stats.bootstrap(
                    "gaussian",
                    x,
                    y,
                    seed=123,
                    method=method,
                    n_resamples=250,
                    chunk_size=chunk,
                    backend="metal",
                )
                times.append(perf_counter() - start)
            if baseline is not None:
                np.testing.assert_array_equal(r.samples, baseline)
            baseline = r.samples
            covered = ((r.lower[:, 1] <= 0.3) & (r.upper[:, 1] >= 0.3)).sum()
            print(
                f"{method} chunk={chunk:5d}: {1e3 * np.median(times[1:]):.1f} ms, "
                f"{r.n_converged.sum()} converged, 95% center coverage {covered}/100"
            )


if __name__ == "__main__":
    main()
