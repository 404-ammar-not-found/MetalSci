"""Paired completed-call comparisons shared by graph and operation routing."""

from collections.abc import Callable
from statistics import median
from time import perf_counter_ns


def compare_schedules(fn: Callable, alternative: str, reps: int):
    samples: dict[str, list[float]] = {"serial": [], alternative: []}
    for i in range(reps):
        for mode in tuple(samples)[:: 1 if i % 2 else -1]:
            start = perf_counter_ns()
            fn(mode == alternative)
            samples[mode].append((perf_counter_ns() - start) / 1000)
    times = {k: median(v) for k, v in samples.items()}
    mad = {k: median(abs(t - times[k]) for t in v) for k, v in samples.items()}
    choose = reps >= 9 and times["serial"] - times[alternative] > max(
        0.15 * times["serial"], 3 * max(mad.values())
    )
    return choose, times, mad
