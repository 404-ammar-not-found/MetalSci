"""Resident MPS and tiled Metal matrix products versus Accelerate.

    python benchmarks/linalg/bench_matmul.py

GPU timings exclude upload and download. The error column compares MPS to
Accelerate. The separate, untimed auto column reports the host router's pick.
"""

import time

import numpy as np

import metalsci as ms
from metalsci import _capi


def timeit(fn, iters):
    fn()  # Warm up before timing shader execution.
    t0 = time.perf_counter()
    out = None
    for _ in range(iters):
        out = fn()
    dt = (time.perf_counter() - t0) / iters
    return dt, out


def iters_for(n: int) -> int:
    # Fewer iterations for the big, slow sizes.
    if n <= 256:
        return 50
    if n <= 512:
        return 20
    if n <= 1024:
        return 8
    return 3


def main() -> int:
    print(f"Metal GPU : {ms.device_name()}")

    sizes = [128, 256, 512, 1024, 2048, 4096]

    # Compute-only (GPU-resident operands) GFLOP/s for three matmuls:
    #   mps  = MetalPerformanceShaders (Apple's tuned kernel — what PyTorch MPS uses)
    #   hand = our from-scratch register-tiled MSL kernel
    #   cpu  = Accelerate/BLAS (AMX)
    hdr = (
        f"{'N':>6} {'mps GF/s':>9} {'hand GF/s':>10} {'cpu GF/s':>9} "
        f"{'mps/cpu':>8} {'auto':>6} {'err':>9}"
    )
    print(hdr)
    print("-" * len(hdr))

    rng = np.random.default_rng(0)
    for n in sizes:
        a = rng.standard_normal((n, n), dtype=np.float32)
        b = rng.standard_normal((n, n), dtype=np.float32)
        it = iters_for(n)

        da = ms.DeviceBuffer.from_numpy(a)
        db = ms.DeviceBuffer.from_numpy(b)
        dc = ms.DeviceBuffer(n * n)
        mps_dt, _ = timeit(
            lambda: ms.linalg.matmul_resident_mps(da, db, dc, n, n, n), it
        )
        m_out = dc.download((n, n))
        hnd_dt, _ = timeit(
            lambda: ms.linalg.matmul_resident(da, db, dc, n, n, n), it
        )

        cpu_dt, c_out = timeit(lambda: ms.linalg.matmul_cpu(a, b), it)
        _, backend = _capi.matmul_auto(
            a, b, return_backend=True
        )  # host-operand router pick

        flops = 2.0 * n**3
        err = float(np.max(np.abs(m_out - c_out)))
        print(
            f"{n:6d} {flops / mps_dt / 1e9:9.0f} {flops / hnd_dt / 1e9:10.0f} {flops / cpu_dt / 1e9:9.0f} "
            f"{cpu_dt / mps_dt:8.2f} {backend:>6} {err:9.2e}"
        )

        da.free()
        db.free()
        dc.free()

    print(
        "\nmps/cpu > 1.0 means MPS (GPU) beat Accelerate (CPU) for resident operands."
    )
    print(
        "The auto column selects a backend for host arrays, including transfer costs."
    )
    print("It is not a prediction of the resident timing ratio.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
