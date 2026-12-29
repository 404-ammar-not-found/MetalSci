"""Warm resident spectral processing; compare identical outputs, no readback in timing."""

from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np

from metalsci import signal


def measure(fn):
    elapsed = []
    for _ in range(12):
        start = perf_counter()
        outputs = fn()
        mx.eval(*outputs)
        elapsed.append(1000 * (perf_counter() - start))
    return median(elapsed[2:]), outputs


def main():
    x = np.linspace(-1, 1, 1024, dtype="f")
    grid = mx.array(x)
    baseline = signal.BaselinePlan(grid, device="metal")
    plan = signal.SpectralPlan(grid, 15, 3, device="metal")
    print("1024 samples, resident Metal, median ms (10 warm evaluations)")
    print(
        " rows  baseline  planned   pipeline    fused  speedup  max_abs  mask_diffs"
    )
    for batch in (1, 256, 4096):
        centers = np.random.default_rng(10).uniform(-0.6, 0.6, (batch, 1))
        y = mx.array(
            (2 + x + x * x + np.exp(-(((x - centers) / 0.045) ** 2))).astype(
                "f"
            )
        )
        mx.eval(grid, y)

        def pipeline():
            smooth = signal.savgol_filter(y, 15, 3, device="metal")
            clean = signal.baseline_correct(grid, smooth, device="metal")
            return clean, signal.find_peaks(clean, height=0.5, device="metal")

        plain, (a,) = measure(
            lambda: (signal.baseline_correct(grid, y, device="metal"),)
        )
        cached, (b,) = measure(lambda: (baseline(y),))
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        separate, (ref, peaks) = measure(pipeline)
        fused, (out, mask) = measure(lambda: plan(y, height=0.5))
        error = mx.max(mx.abs(out - ref)).item()
        different = mx.sum(mask != peaks).item()
        print(
            f"{batch:5d} {plain:9.3f} {cached:8.3f} {separate:10.3f} {fused:8.3f} "
            f"{separate / fused:7.2f}x {error:8.2g} {different:8d}"
        )
        np.testing.assert_allclose(
            np.asarray(out), np.asarray(ref), rtol=0, atol=5e-6
        )
        np.testing.assert_array_equal(
            np.asarray(mask), np.asarray(signal.find_peaks(out, height=0.5))
        )


if __name__ == "__main__":
    main()
