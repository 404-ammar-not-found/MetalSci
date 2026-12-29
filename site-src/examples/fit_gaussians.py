"""Fit 10,000 noisy Gaussian peaks in one Metal dispatch.

Each row of y is an independent trace on a shared x grid. With initial omitted,
MetalSci estimates starting parameters. The parameter order for 'gaussian' is
(amplitude, centre, sigma, baseline). Only use rows where result.converged.

    .venv/bin/python fit_gaussians.py
"""
import time

import numpy as np

import metalsci

rng = np.random.default_rng(3)
batch, samples = 10_000, 64
x = np.linspace(-5, 5, samples)
true = np.column_stack([
    rng.uniform(0.5, 2.0, batch),    # amplitude
    rng.uniform(-1.5, 1.5, batch),   # centre
    rng.uniform(0.4, 1.2, batch),    # sigma
    rng.uniform(-0.1, 0.1, batch),   # baseline
])
A, c, s, b0 = (true[:, i:i + 1] for i in range(4))
y = A * np.exp(-0.5 * ((x - c) / s) ** 2) + b0
y = (y + rng.normal(0, 0.02, y.shape)).astype(np.float32)

metalsci.optimize.curve_fit("gaussian", x, y)          # warm-up (compiles kernels)
t = time.perf_counter()
result = metalsci.optimize.curve_fit("gaussian", x, y)
ms = 1e3 * (time.perf_counter() - t)

ok = np.asarray(result.converged)
p = np.asarray(result.params)
print(f"{batch:,} traces x {samples} samples, backend = {result.backend}, {ms:.1f} ms")
print(f"converged: {ok.sum():,} / {batch:,}")
print(f"{'parameter':<11}{'median |error|':>16}{'p99 |error|':>14}")
for i, name in enumerate(["amplitude", "centre", "sigma", "baseline"]):
    err = np.abs(p[ok, i] - true[ok, i])
    print(f"{name:<11}{np.median(err):>16.2e}{np.percentile(err, 99):>14.2e}")
print("\nfirst trace  true:", np.round(true[0], 4))
print("first trace  fit: ", np.round(p[0], 4))
assert ok.mean() > 0.99
