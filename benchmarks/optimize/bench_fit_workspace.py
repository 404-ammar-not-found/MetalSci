"""Warmed, forced-Metal fitting: compare fresh allocation and reuse in separate processes."""

import argparse
import ctypes
import hashlib
import os
import subprocess
import sys
from time import perf_counter_ns


def measure(batch, reps):
    import numpy as np

    from metalsci._capi._runtime import lib
    from metalsci.optimize import curve_fit, fit_peaks

    def stats():
        values = (ctypes.c_uint64 * 4)()
        if lib.metal_fit_pool_stats(values):
            raise RuntimeError("failed to query fit pool")
        return tuple(values)

    x = np.linspace(-4, 4, 129)
    rows = np.tile(
        1.2 * np.exp(-0.5 * ((x - 0.2) / 0.8) ** 2) + 0.15, (batch, 1)
    )
    start = [1.0, 0.0, 1.0, 0.0]
    w = np.linspace(0.5, 1.5, x.size)
    mode = "fresh" if "METALSCI_DISABLE_FIT_POOL" in os.environ else "reuse"
    digest = hashlib.sha256()
    for name, fn in [
        (
            "curve",
            lambda: curve_fit("gaussian", x, rows, start, backend="metal"),
        ),
        (
            "options",
            lambda: curve_fit(
                "gaussian",
                x,
                rows,
                start,
                backend="metal",
                weights=w,
                covariance=True,
            ),
        ),
        (
            "multi",
            lambda: fit_peaks(
                x, rows, initial=[[1.0, 0.0, 1.0]], backend="metal"
            ),
        ),
    ]:
        fn()
        a, h, *_ = stats()
        elapsed = []
        for _ in range(reps):
            t = perf_counter_ns()
            result = fn()
            elapsed.append(perf_counter_ns() - t)
            if result.backend != "metal" or not result.converged.all():
                raise RuntimeError("expected successful Metal fits")
        alloc, hits, entries, size = stats()
        for value in vars(result).values():
            if isinstance(value, np.ndarray):
                digest.update(value.tobytes())
        print(
            f"{mode} {name:7} {np.median(elapsed) / 1000:8.1f} us median  "
            f"allocations={alloc - a} hits={hits - h} idle={entries} ({size} bytes)",
            file=sys.stderr,
        )
    print(digest.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument(
        "--worker", action="store_true", help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if min(args.batch, args.reps) <= 0:
        parser.error("batch and reps must be positive")
    if args.worker:
        measure(args.batch, args.reps)
    else:
        env = os.environ.copy()
        env.pop("METALSCI_DISABLE_FIT_POOL", None)
        cmd = [sys.executable, __file__, "--worker", *sys.argv[1:]]
        fresh = subprocess.check_output(
            cmd, env=dict(env, METALSCI_DISABLE_FIT_POOL="1")
        )
        pooled = subprocess.check_output(cmd, env=env)
        if pooled != fresh:
            raise RuntimeError("fresh and pooled results differ")
        print("Final output arrays match bitwise across modes.")
