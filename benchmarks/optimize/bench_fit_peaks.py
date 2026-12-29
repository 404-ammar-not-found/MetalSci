"""Warmed host-to-host Metal fits with automatic seeds, including initialization."""

from time import perf_counter

import numpy as np

from metalsci.optimize import curve_fit


def main():
    rng = np.random.default_rng(42)
    for model in ("lorentzian", "gaussian2d"):
        n = 10_000
        image = model == "gaussian2d"
        x = np.linspace(-4, 4, 21 if image else 65)
        c = rng.uniform(-0.6, 0.6, (n, 1))
        w = rng.uniform(0.6, 1.2, (n, 1))
        if image:
            y = (
                np.exp(
                    -0.5
                    * (
                        ((x - c[:, None]) / w[:, None]) ** 2
                        + ((x[:, None] + 0.3) / 0.9) ** 2
                    )
                )
                + 0.25
            )
        else:
            y = 1 / (1 + ((x - c) / w) ** 2) + 0.25
        grid = (x, x) if image else x
        y += rng.normal(0, 0.003, y.shape)
        times = []
        for _ in range(8):
            t = perf_counter()
            r = curve_fit(model, grid, y, backend="metal")
            times.append((perf_counter() - t) * 1000)
        ref = curve_fit(model, grid, y[:100], backend="scipy")
        if not (ref.converged.all() and r.converged[:100].all()):
            raise RuntimeError("reference sample did not converge")
        diff = np.max(abs(r.params[:100] - ref.params))
        print(
            f"{model}: {np.median(times[1:]):.2f} ms; {r.converged.sum()}/{n} converged; "
            f"max |parameter - SciPy| on first 100: {diff:.3g}"
        )


if __name__ == "__main__":
    main()
