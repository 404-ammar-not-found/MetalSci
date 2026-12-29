"""Seeded host-to-host workloads. Input generation and reference checks are not timed."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import metalsci as ms

if __package__:
    from .._timing import measure
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _timing import measure


def workloads(reps):
    rng = np.random.default_rng(2026)
    state = rng.uniform(0.1, 1.0, 4096).astype("f")
    t = np.linspace(0, 5, 64, dtype="f")
    truth = rng.uniform([0.7, 0.5, -0.1], [1.5, 1.25, 0.1], (512, 3)).astype(
        "f"
    )
    a, tau, offset = truth.T[:, :, None]
    observations = (
        a * np.exp(-t / tau)
        + offset
        + 0.001 * rng.standard_normal((512, 64), dtype="f")
    )
    samples = rng.standard_normal(4096, dtype="f")
    window = np.hanning(samples.size).astype("f")
    features = rng.standard_normal((1024, 32), dtype="f")
    targets = rng.standard_normal((1024, 1), dtype="f")

    def simulation():
        return ms.integrate.rk4(
            lambda t, x: -x, ms.tensor(state), 0, 1, steps=8
        ).numpy()

    def optimization():
        fit = ms.optimize.curve_fit(
            "exponential", t, observations, [1, 1, 0], backend="metal"
        )
        return fit.params, fit.converged

    def signal():
        spectrum = ms.fft.fft(ms.tensor(samples) * ms.tensor(window))
        return ms.squared_sum(spectrum, 1).numpy()

    def estimation():
        x, y = ms.tensor(features), ms.tensor(targets)
        gram = x.view().T @ x + ms.eye(x.shape[1])
        rhs = (x.view().T @ y).ravel()
        return ms.linalg.solve_spd(gram, rhs, parallel=True).numpy()

    calls = {
        "decay/4096": simulation,
        "fit/512x64": optimization,
        "periodogram/4096": signal,
        "ridge/1024x32": estimation,
    }
    rows = measure(calls, reps)
    ms.testing.assert_close(
        simulation(), state.astype(float) / np.e, rtol=4e-6, atol=0
    )
    params, ok = optimization()
    if np.mean(ok) < 0.99 or np.median(np.abs(params - truth)) > 0.003:
        raise AssertionError("exponential fit quality regression")
    power = np.abs(np.fft.fft(samples.astype(float) * window)) ** 2
    if ms.testing.relative_error(signal(), power) > 3e-6:
        raise AssertionError("periodogram accuracy regression")
    design = features.astype(float)
    ref = np.linalg.solve(
        design.T @ design + np.eye(32), design.T @ targets
    ).ravel()
    if ms.testing.relative_error(estimation(), ref) > 1e-5:
        raise AssertionError("ridge accuracy regression")
    return rows


def compiler_controls(reps):
    rows = {}
    for shape in [(8, 131072), (1024, 1024)]:
        x = ms.tensor(
            np.random.default_rng(7).standard_normal(shape, dtype="f")
        )

        def expression(a):
            return ((a + 1) * (a + 1)).sum(1)

        with (
            ms.compile_graph(expression, x, optimize=False) as raw,
            ms.compile_graph(expression, x, fusion="off") as cse,
            ms.compile_graph(expression, x) as auto,
            ms.compile_graph(expression, x, fusion="force") as fused,
        ):
            plans = {"raw": raw, "cse": cse, "auto": auto, "forced": fused}
            rows.update(
                measure(
                    {
                        f"{key}/{shape[0]}": graph.execute
                        for key, graph in plans.items()
                    },
                    reps,
                )
            )
            ref = raw.execute()
            for graph in plans.values():
                ms.testing.assert_same_bits(graph.execute(), ref)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=11)
    args = parser.parse_args()
    if args.reps < 3:
        parser.error("need at least three samples")
    print(
        ms.device_name(),
        "median ± MAD (µs); host-to-host science, resident graph controls",
    )
    for name, row in (
        workloads(args.reps) | compiler_controls(args.reps)
    ).items():
        print(f"{name:24} {row['median_us']:10.2f} ± {row['mad_us']:.2f}")
