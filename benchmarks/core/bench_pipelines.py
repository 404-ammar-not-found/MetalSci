"""Completed batched projections and row normalisation; timings in microseconds."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import metalsci as ms

if __package__:
    from .._timing import measure
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _timing import measure


def project(x, w, parallel=False):
    z = x @ w
    return (z - z.mean(-1, keepdims=True)) / (
        z.std(-1, keepdims=True, parallel=parallel) + 1e-6
    )


def reference(a, b):
    z = a @ b
    return (z - z.mean(-1, keepdims=True)) / (z.std(-1, keepdims=True) + 1e-6)


def run(shape, reps):
    batch, m, k, n = shape
    rng = np.random.default_rng(702)
    a, b = (
        rng.standard_normal(s, dtype=np.float32)
        for s in [(batch, m, k), (batch, k, n)]
    )
    expected = reference(a.astype("d"), b.astype("d"))
    x, w = ms.tensor(a), ms.tensor(b)
    cached = ms.compile(project)
    start = perf_counter_ns()
    serial = ms.compile_graph(project, x, w)
    trace_us = (perf_counter_ns() - start) / 1000
    with (
        serial,
        ms.compile_graph(lambda u, v: project(u, v, True), x, w) as parallel,
    ):
        calls = {
            "numpy_host": lambda: reference(a, b),
            "eager_resident": lambda: project(x, w),
            "cached_snapshot": lambda: cached(x, w),
            "serial_replay": serial.execute,
            "simd_replay": parallel.execute,
            "serial_host": lambda: serial.execute(
                ms.tensor(a), ms.tensor(b)
            ).numpy(),
        }
        errors = {}
        for name, fn in calls.items():
            value = fn()
            actual = value.numpy() if isinstance(value, ms.Tensor) else value
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
            errors[name] = float(np.max(np.abs(actual - expected)))
        times = measure(calls, reps)
        details = serial.explain()
    cached.cache_clear()

    def chain(t):
        return (t * 1.125 - 0.5) / 1.75 + 2.0

    with (
        ms.compile_graph(chain, x, fusion="force") as fused,
        ms.compile_graph(chain, x, fusion="off") as plain,
    ):
        ms.testing.assert_same_bits(fused.execute(), plain.execute())
        times.update(
            measure(
                {"scalar_fused": fused.execute, "scalar_plain": plain.execute},
                reps,
            )
        )
    return dict(
        device=ms.device_name(),
        shape=shape,
        reps=reps,
        trace_us=trace_us,
        serial_plan=details,
        max_abs_error=errors,
        times=times,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape", type=int, nargs=4, default=(32, 128, 128, 256)
    )
    parser.add_argument("--reps", type=int, default=31)
    args = parser.parse_args()
    print(json.dumps(run(args.shape, args.reps), indent=2))
