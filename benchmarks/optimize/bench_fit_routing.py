"""Calibrate host routing with interleaved, warmed public calls (no runtime tuning)."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples.scientific.fit_curves import demo

from metalsci.optimize import curve_fit


def measure(model, batch, samples, args):
    x, y, start = demo(model, batch, samples, args.seed)
    if args.estimate:
        start = None
    times = {"cpu": [], "metal": []}
    results = {}
    for i in range(args.reps + 1):
        for backend in reversed(times) if i % 2 else times:
            t = perf_counter()
            r = curve_fit(model, x, y, start, backend=backend)
            elapsed = perf_counter() - t
            if r.backend != backend:
                raise RuntimeError(f"expected {backend}, got {r.backend}")
            results[backend] = r
            if i:
                times[backend].append(1000 * elapsed)
    cpu, metal = (np.median(t) for t in times.values())
    auto = curve_fit(model, x, y, start, backend="auto")
    mismatch = np.count_nonzero(
        results["cpu"].status != results["metal"].status
    )
    print(
        f"{model},{batch},{samples},{cpu:.4f},{metal:.4f},{metal / cpu:.2f},"
        f"{auto.backend},{mismatch},{auto.converged.sum()}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batches", type=int, nargs="+", default=[1, 128, 1024, 16384]
    )
    parser.add_argument(
        "--samples", type=int, nargs="+", default=[32, 64, 128, 256, 512]
    )
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--estimate", action="store_true")
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")
    print(
        "model,batch,samples,cpu_ms,metal_ms,speedup_cpu,auto,status_mismatches,converged"
    )
    for model in ("gaussian", "exponential"):
        for batch in args.batches:
            for samples in args.samples:
                measure(model, batch, samples, args)


if __name__ == "__main__":
    main()
