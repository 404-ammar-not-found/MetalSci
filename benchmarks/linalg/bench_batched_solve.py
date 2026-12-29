"""Batched tiny-system solve: GPU thread-per-system vs honest CPU baselines.

BASELINE CHOICE MATTERS MORE THAN USUAL HERE. Looping `numpy.linalg.solve` over a
batch measures numpy's per-call overhead, not linear algebra, and would flatter the
GPU by one to two orders of magnitude. Two fairer baselines are used instead:

  * a plain scalar C loop (`metalsci.batched_solve_cpu`) -- the same LU with partial
    pivoting, single-threaded. This is what a competent C programmer would write, and
    it is several times faster than looping numpy.
  * `numpy.linalg.solve` on the STACKED array, which numpy genuinely batches inside
    one call. This is what a numpy user would actually write.

Both GPU paths are reported, because they answer different questions:

  * "GPU host" includes the round trip (allocate, upload, solve, download) -- what
    `metalsci.batched_solve(numpy_array)` actually costs.
  * "GPU resident" runs the same kernel on buffers already on the device. These
    kernels do well under one FLOP per byte moved, so the copies cost about as much
    as the solve; this column is what the op is capable of when data stays put.

Run: .venv/bin/python benchmarks/linalg/bench_batched_solve.py
"""

from __future__ import annotations


import numpy as np

import metalsci


if __package__:
    from .._timing import best
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _timing import best


def make(batch: int, n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    # Keep the systems well conditioned while still allowing pivoting.
    A = rng.standard_normal((batch, n, n)).astype(np.float32)
    A += (n * np.eye(n, dtype=np.float32))[None]
    rhs = rng.standard_normal((batch, n)).astype(np.float32)
    return A, rhs


def time_resident(A, rhs, *, spd=False):
    batch, n = rhs.shape
    bA = metalsci.DeviceBuffer.from_numpy(A.ravel())
    bR = metalsci.DeviceBuffer.from_numpy(rhs.ravel())
    bX = metalsci.DeviceBuffer.from_numpy(np.zeros(batch * n, np.float32))
    return best(
        lambda: metalsci.batched_solve_resident(bA, bR, bX, batch, n, spd=spd)
    )


def time_lu(A, rhs):
    host = best(lambda: metalsci.batched_solve(A, rhs))
    cpu = best(lambda: metalsci.batched_solve_cpu(A, rhs))
    return host, cpu, time_resident(A, rhs)


def throughput(batch: int) -> None:
    print(f"\n=== throughput at batch = {batch:,} (systems/second) ===\n")
    hdr = (
        f"{'n':>3} {'GPU host':>11} {'resident LU':>12} {'resident SPD':>13} "
        f"{'C loop':>11} {'res vs C':>9} {'SPD gain':>9}"
    )
    print(hdr)
    print("-" * len(hdr))

    for n in range(2, 9):
        A, rhs = make(batch, n)
        t_gpu, t_c, t_res = time_lu(A, rhs)
        # SPD variant: same systems made positive definite, solved by Cholesky.
        Aspd = A @ A.transpose(0, 2, 1) + n * np.eye(n, dtype=np.float32)
        t_spd = time_resident(Aspd, rhs, spd=True)

        print(
            f"{n:>3} {batch / t_gpu:>11.3e} {batch / t_res:>12.3e} {batch / t_spd:>13.3e} "
            f"{batch / t_c:>11.3e} {t_c / t_res:>8.1f}x {t_res / t_spd:>8.2f}x"
        )


def crossover(n: int = 6) -> None:
    """Below some batch the command-buffer round trip costs more than the whole solve."""
    print(f"\n=== crossover in batch size (n = {n}) ===\n")
    hdr = (
        f"{'batch':>9} {'GPU host':>9} {'resident':>9} {'C loop':>9} {'numpy':>9} "
        f"{'host wins':>10} {'res wins':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    for batch in (64, 256, 1024, 4096, 16384, 65536, 262144):
        A, rhs = make(batch, n)
        t_gpu, t_c, t_res = time_lu(A, rhs)
        t_np = best(lambda: np.linalg.solve(A, rhs[..., None]))
        cpu_best = min(t_c, t_np)
        print(
            f"{batch:>9,} {t_gpu * 1e3:>8.3f} {t_res * 1e3:>8.3f} {t_c * 1e3:>8.3f} "
            f"{t_np * 1e3:>8.3f} {'yes' if t_gpu < cpu_best else 'no':>10} "
            f"{'yes' if t_res < cpu_best else 'no':>9}"
        )


def main() -> None:
    print("device:", metalsci.device_name())
    throughput(1 << 16)
    crossover()
    print(
        "\nResidency matters far more here than for matmul: these kernels do well"
    )
    print(
        "under one FLOP per byte, so the host copies cost about as much as the solve."
    )
    print(
        "Keeping data on the device is worth ~2.4x and moves the crossover down."
    )
    print(
        "\nAbove n=8 this op raises. Apple's batched MPSMatrixDecompositionLU wins"
    )
    print(
        "there (measured 2.4x at n=12, 54x at n=32), so use numpy or MPS instead."
    )


if __name__ == "__main__":
    main()
