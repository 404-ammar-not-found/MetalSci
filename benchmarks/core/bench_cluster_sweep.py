"""Host-to-host e-means latency, quality and owned Metal storage by seed and budget."""

import argparse
import json

import numpy as np

import metalsci as ms

if __package__:
    from .._timing import measure
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _timing import measure


def mse(x, centers):
    # Independent float64 evaluation, bounded temporary size even at larger k.
    total = 0.0
    for start in range(0, len(x), 128):
        diff = x[start : start + 128, None] - centers
        total += np.einsum("ijk,ijk->ij", diff, diff).min(axis=1).sum()
    return total / len(x)


def sweep(shape, seed, budgets, reps):
    n, d, k = shape
    rng = np.random.default_rng(seed)
    reference = rng.standard_normal((k, d)) * 2
    x = reference[rng.integers(k, size=n + n // 4)] + rng.standard_normal(
        (n + n // 4, d)
    )
    train, test = x[:n], x[n:]
    target = (
        1.1 * d
    )  # within 10% of expected noise energy, not an optimality bound
    best = {}
    for epochs in budgets:

        def fit(device, shuffle=False):
            return ms.emeans(
                train,
                k,
                seed=seed,
                epochs=epochs,
                device=device,
                gpu_shuffle=shuffle,
                batch_size=512,
            )

        calls = {
            "cpu": lambda: fit("cpu"),
            "metal": lambda: fit("metal"),
            "resident": lambda: fit("resident"),
            "shuffle": lambda: fit("resident", True),
        }
        timings = measure(calls, reps)
        for name, run in calls.items():
            ms.memory.empty_cache()
            ms.memory.reset_peak_stats()
            base = ms.memory.stats()["allocated_bytes"]
            result = run()
            peak = ms.memory.stats()["peak_allocated_bytes"] - base
            train_error = mse(train, result.centers)
            np.testing.assert_allclose(
                train_error, result.inertia / n, rtol=1e-6
            )
            error = mse(test, result.centers)
            if error <= target:
                best[name] = min(
                    best.get(name, np.inf), timings[name]["median_us"]
                )
            print(
                json.dumps(
                    dict(
                        shape=shape,
                        seed=seed,
                        epochs=epochs,
                        backend=name,
                        train=train_error,
                        heldout=error,
                        revivals=result.revivals,
                        peak_extra_metal_bytes=peak,
                        **timings[name],
                    )
                )
            )
    print(
        json.dumps(
            dict(
                shape=shape,
                seed=seed,
                heldout_target=target,
                best_tested_us={name: best.get(name) for name in calls},
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=11)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    configs = [(4096, 16, 16), (16384, 32, 32), (32768, 64, 64)]
    for shape in configs[:1] if args.quick else configs:
        for seed in range(args.seeds):
            sweep(shape, seed, (1, 3, 8), args.reps)
