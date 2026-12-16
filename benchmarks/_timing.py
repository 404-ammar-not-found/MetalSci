"""Timing for synchronous benchmarks. Durations are in seconds."""
from time import perf_counter


def best(fn, reps: int = 5) -> float:
    """Warm up once, then return the least-perturbed run."""
    fn()
    elapsed = float("inf")
    for _ in range(reps):
        start = perf_counter()
        fn()
        elapsed = min(elapsed, perf_counter() - start)
    return elapsed
