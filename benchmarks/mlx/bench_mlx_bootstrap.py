"""End-to-end resident bootstrap vs host sampling with Metal refits."""

import argparse
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np

from metalsci import mlx, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--samples", type=int, default=97)
    parser.add_argument("--resamples", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    x = np.linspace(-4, 4, args.samples, dtype=np.float32)
    peak = np.exp(-0.5 * ((x - 0.3) / 0.8) ** 2)
    y = peak + np.random.default_rng(42).normal(
        0, 0.03, (args.batch, x.size)
    ).astype("f")
    host = (x, y, np.array([1, 0.3, 0.8, 0], dtype="f"))
    resident = tuple(map(mx.array, host))
    mx.eval(*resident)
    print(args)
    for method in ("parametric", "residual"):
        for module, inputs in ((stats, host), (mlx, resident)):
            times = []
            for _ in range(args.repeat + 1):
                start = perf_counter()
                r = module.bootstrap(
                    "gaussian",
                    *inputs,
                    seed=123,
                    method=method,
                    n_resamples=args.resamples,
                    chunk_size=args.chunk_size,
                )
                if module is mlx:
                    mx.eval(r.samples, r.status, r.lower, r.upper)
                times.append(perf_counter() - start)
            elapsed = median(times[1:])
            successes = np.asarray(r.n_converged).sum()
            print(
                f"{method:10} {module.__name__:16} {elapsed * 1000:8.2f} ms  "
                f"{args.batch * args.resamples / elapsed:9.0f} refits/s  {successes} converged"
            )


if __name__ == "__main__":
    main()
