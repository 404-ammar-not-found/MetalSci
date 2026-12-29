"""Weighted Voigt fits: full host path with automatic guesses and covariance."""

from time import perf_counter

import numpy as np
from scipy.special import voigt_profile

from metalsci.optimize import curve_fit


def main():
    rng = np.random.default_rng(15)
    x = np.linspace(-4, 4, 97)
    y = 2 * voigt_profile(x - 0.3, 0.6, 0.25) + rng.normal(
        0, 0.001, (10_000, x.size)
    )
    weights = np.linspace(0.3, 1.7, x.size)
    weights[:4] = 0
    options = dict(weights=weights, covariance=True)
    times = []
    for _ in range(8):
        start = perf_counter()
        result = curve_fit("voigt", x, y, backend="metal", **options)
        times.append((perf_counter() - start) * 1000)
    ref = curve_fit("voigt", x, y[:100], backend="scipy", **options)
    print(
        "Median ms:",
        np.median(times[1:]),
        "status counts:",
        np.bincount(result.status, minlength=5),
    )
    if not ref.converged.all() or not result.converged[:100].all():
        raise RuntimeError("failed fit in comparison sample")
    diff = np.max(abs(result.params[:100] - ref.params))
    stderr = np.max(abs(result.stderr[:100] / ref.stderr - 1))
    print(
        "First 100: max parameter difference",
        diff,
        "max relative stderr difference",
        stderr,
    )
    if not (diff < 5e-5 and stderr < 0.001):
        raise RuntimeError("Voigt parity failed")


if __name__ == "__main__":
    main()
