"""Example 3 — the GPU win is real, but only for *resident* operands.

    python examples/intro/resident_speed.py

Compares MPS on GPU-resident buffers vs Accelerate (CPU BLAS). MPS wins at large
N — but only because the operands already live on the GPU (no per-call copies).
Compare this with the host-array timings in benchmarks/linalg/bench_matmul.py.
"""

import time

import numpy as np

import metalsci as ms


def timed(fn, iters):
    fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters


def main():
    print("Metal GPU:", ms.device_name())
    print(
        f"{'N':>6} {'MPS (resident)':>16} {'CPU (Accelerate)':>18} {'MPS/CPU':>8}"
    )
    rng = np.random.default_rng(0)
    for n in (512, 1024, 2048, 4096):
        a = rng.standard_normal((n, n), dtype=np.float32)
        b = rng.standard_normal((n, n), dtype=np.float32)
        iterations = 5 if n <= 2048 else 3

        # Upload once. Neither allocation nor transfer is part of the GPU timing.
        with (
            ms.DeviceBuffer.from_numpy(a) as da,
            ms.DeviceBuffer.from_numpy(b) as db,
            ms.DeviceBuffer(n * n) as dc,
        ):
            mps = timed(
                lambda: ms.linalg.matmul_resident_mps(da, db, dc, n, n, n),
                iterations,
            )
        cpu = timed(lambda: ms.linalg.matmul_cpu(a, b), iterations)

        f = 2 * n**3
        winner = "GPU wins" if mps < cpu else "cpu wins"
        print(
            f"{n:6d} {f / mps / 1e9:12.0f} GF/s {f / cpu / 1e9:14.0f} GF/s {cpu / mps:7.2f}x  {winner}"
        )


if __name__ == "__main__":
    main()
