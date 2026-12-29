"""Compare blocked GPU Cholesky with SciPy LAPACK and NumPy in float32.

The GPU timing includes restoring the input before each in-place factorisation.
SciPy receives a Fortran-ordered array and preserves its input. NumPy receives
an ordinary C-contiguous array. None of the timings includes triangular solves.

Run: .venv/bin/python benchmarks/linalg/bench_cholesky.py
"""

from __future__ import annotations


import numpy as np

import metalsci
from scipy.linalg.lapack import spotrf


def spd(n: int, seed: int = 0) -> np.ndarray:
    """Symmetric positive definite, conditioned so f32 has digits to spare."""
    rng = np.random.default_rng(seed)
    b = rng.standard_normal((n, n)).astype(np.float32)
    return np.ascontiguousarray(
        b @ b.T + n * np.eye(n, dtype=np.float32), dtype=np.float32
    )


if __package__:
    from .._timing import best
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _timing import best


def main() -> None:
    print("device:", metalsci.device_name())
    print("\nCholesky factorisation, f32. n^3/3 FLOPs.\n")
    hdr = (
        f"{'N':>6} {'metalsci':>10} {'GF/s':>7} {'spotrf':>10} {'GF/s':>7} "
        f"{'vs spotrf':>10} {'np.chol':>10} {'vs numpy':>9} {'resid':>8}"
    )
    print(hdr)
    print("-" * len(hdr))

    for n in (512, 1024, 2048, 4096):
        a = spd(n)
        flops = n**3 / 3.0

        buf = metalsci.DeviceBuffer.from_numpy(a.ravel())

        def gpu():
            buf.upload(a.ravel())
            info = metalsci.cholesky_resident(buf, n)
            if info:
                raise RuntimeError(f"not positive definite at column {info}")

        t_gpu = best(gpu, reps=3)

        L = buf.download((n, n))
        res = float(np.abs(L @ L.T - a).max() / np.abs(a).max())

        t_np = best(lambda: np.linalg.cholesky(a), reps=3)

        af = np.asfortranarray(a)

        def lap():
            spotrf(af, lower=1, overwrite_a=0)

        t_lap = best(lap, reps=3)

        print(
            f"{n:>6} {t_gpu * 1e3:>8.2f}ms {flops / t_gpu / 1e9:>7.0f} "
            f"{t_lap * 1e3:>8.2f}ms {flops / t_lap / 1e9:>7.0f} {t_lap / t_gpu:>9.2f}x "
            f"{t_np * 1e3:>8.2f}ms {t_np / t_gpu:>8.2f}x {res:>8.1e}"
        )
        buf.free()

    print(
        "\nGPU times include input upload; spotrf preserves its Fortran-ordered input."
    )


if __name__ == "__main__":
    main()
