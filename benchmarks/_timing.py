"""Timing for synchronous benchmarks. best returns seconds; measure reports median and MAD in microseconds."""

from statistics import median
from time import perf_counter, perf_counter_ns


def best(fn, reps: int = 5) -> float:
    """Warm up once, then return the least-perturbed run."""
    fn()
    elapsed = float("inf")
    for _ in range(reps):
        start = perf_counter()
        fn()
        elapsed = min(elapsed, perf_counter() - start)
    return elapsed


def measure(calls, reps):
    """Alternate order to limit clock drift between synchronous implementations."""
    samples = {name: [] for name in calls}
    for fn in calls.values():
        for _ in range(3):
            fn()
    order = list(calls.items())
    for _ in range(reps):
        for name, fn in order:
            start = perf_counter_ns()
            fn()
            samples[name].append((perf_counter_ns() - start) / 1000)
        if len(order) == 2:
            order.reverse()
        else:
            order = order[1:] + order[:1]
    rows = {}
    for name, times in samples.items():
        center = median(times)
        rows[name] = {
            "median_us": center,
            "mad_us": median(abs(t - center) for t in times),
        }
    return rows
