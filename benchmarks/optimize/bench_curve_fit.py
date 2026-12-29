"""Compare warmed complete fits on identical noisy curves. No extrapolated timings."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples.scientific.fit_curves import demo, predict

from metalsci.optimize import curve_fit


def timed(fn, reps):
    fn()
    times = []
    for _ in range(reps):
        start = perf_counter()
        result = fn()
        times.append((perf_counter() - start) * 1000)
    return np.median(times), result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=100000)
    parser.add_argument("--compare", type=int, default=1000)
    parser.add_argument("--mlx", action="store_true")
    args = parser.parse_args()
    if args.batch < 1 or args.compare < 1:
        parser.error("positive --batch and --compare required")
    count = min(args.compare, args.batch)
    for model in ["gaussian", "exponential"]:
        x, y, p = demo(model, args.batch)
        ms, r = timed(lambda: curve_fit(model, x, y, p), 7)
        print(
            f"{model}: Metal host {ms:.2f} ms for {len(y):,}, "
            f"{r.converged.sum():,} converged, {1000 * len(y) / ms:,.0f} fits/s"
        )
        if args.mlx:
            import mlx.core as mx

            from metalsci import mlx

            data = [mx.array(a) for a in (x, y, p)]
            mx.eval(*data)

            def resident():
                result = mlx.curve_fit(model, *data)
                mx.eval(
                    result.params, result.rss, result.status, result.iterations
                )
                return result

            runtime, out = timed(resident, 7)
            print(
                f"  MLX resident {runtime:.2f} ms, {mx.sum(out.converged).item():,} converged"
            )
        subset = y[:count]
        grid = x.astype(float)

        def cpu():
            return [
                least_squares(
                    lambda q: predict(model, grid, q) - row, p, method="lm"
                )
                for row in subset
            ]

        cpu_ms, refs = timed(cpu, 3)
        gpu_ms, fits = timed(lambda: curve_fit(model, x, subset, p), 7)
        if not fits.converged.all() or not all(f.success for f in refs):
            raise RuntimeError("failed fit in comparison subset")
        error = np.max(np.abs(fits.params - np.stack([f.x for f in refs])))
        print(
            f"  Matched {count:,} curves: Metal host {gpu_ms:.3f} ms, "
            f"SciPy float64 LM loop {cpu_ms:.2f} ms, max |parameter delta| {error:.3g}"
        )


if __name__ == "__main__":
    main()
