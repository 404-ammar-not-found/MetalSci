"""Compare synchronized spectral pipelines with identical host input values."""

from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np

from metalsci import signal


def pipeline(x, y, device="auto"):
    y = signal.savgol_filter(y, 15, 3, device=device)
    y = signal.baseline_correct(x, y, 2, device=device)
    return signal.find_peaks(y, height=0.5, device=device)


def measure(fn):
    elapsed = []
    for _ in range(12):
        start = perf_counter()
        out = fn()
        if isinstance(out, mx.array):
            mx.eval(out)
        elapsed.append((perf_counter() - start) * 1000)
    return median(elapsed[2:]), np.asarray(out)


if __name__ == "__main__":
    print("batch x 1024: median ms (10 warm runs)")
    x = np.linspace(-1, 1, 1024, dtype="f")
    for batch in (1, 256, 4096):
        centers = np.random.default_rng(10).uniform(-0.6, 0.6, (batch, 1))
        y = (2 + x + x * x + np.exp(-(((x - centers) / 0.045) ** 2))).astype(
            "f"
        )
        dx, dy = mx.array(x), mx.array(y)
        mx.eval(dx, dy)
        cpu, ref = measure(lambda: pipeline(x, y))
        host, mask = measure(lambda: pipeline(x, y, "metal"))
        gpu, resident = measure(lambda: pipeline(dx, dy))
        np.testing.assert_array_equal(mask, resident)
        different = np.count_nonzero(np.any(mask != ref, axis=-1))
        print(
            f"{batch:4d}: numpy={cpu:.3f} host-metal={host:.3f} resident={gpu:.3f} "
            f"rows differing from float64={different}"
        )
