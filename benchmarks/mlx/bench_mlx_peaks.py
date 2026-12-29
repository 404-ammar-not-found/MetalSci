"""Warmed end-to-end doublet fit, resident MLX vs host-facing Metal."""

import argparse
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np

from metalsci import mlx, optimize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    x = np.linspace(-5, 5, 201, dtype=np.float32)
    y = (
        2 * np.exp(-0.5 * ((x + 0.7) / 0.6) ** 2)
        + 1.5 * np.exp(-0.5 * ((x - 0.7) / 0.6) ** 2)
        + 0.3
        + 0.05 * x
    )
    rows = y + np.random.default_rng(0).normal(
        0, 0.001, (args.batch, x.size)
    ).astype("f")
    start = np.array([[1.0, -0.6, 0.5], [1.0, 0.6, 0.5]], dtype="f")
    gx, gy, gp = map(mx.array, (x, rows, start))
    mx.eval(gx, gy, gp)
    for mode in ("automatic", "explicit"):
        for api, axis, data, seed in [
            (optimize, x, rows, start),
            (mlx, gx, gy, gp),
        ]:
            elapsed = []
            for _ in range(args.repeat + 1):
                t = perf_counter()
                r = api.fit_peaks(
                    axis,
                    data,
                    2,
                    background="linear",
                    initial=seed if mode == "explicit" else None,
                )
                if api is mlx:
                    mx.eval(
                        r.centers,
                        r.widths,
                        r.amplitudes,
                        r.background,
                        r.residuals,
                        r.rss,
                        r.status,
                        r.iterations,
                    )
                elapsed.append(perf_counter() - t)
            ok = np.asarray(r.converged)
            error = (
                np.max(np.abs(np.asarray(r.centers)[ok] - [-0.7, 0.7]))
                if ok.any()
                else np.nan
            )
            print(
                mode,
                r.backend,
                f"{median(elapsed[1:]) * 1000:.2f} ms",
                f"{ok.sum()}/{args.batch} converged, max center error {error:.3g}",
            )


if __name__ == "__main__":
    main()
