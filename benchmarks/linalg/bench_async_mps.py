"""Median resident MPS wall time per product, including drain and job release.

python benchmarks/linalg/bench_async_mps.py --n 256 --depth 32 --repeats 7
"""

import argparse
from statistics import median
from time import perf_counter_ns

import numpy as np

from metalsci import DeviceBuffer, device_name, matmul_resident_mps_async
from metalsci.linalg import matmul_resident_mps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--depth", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    n, depth = args.n, args.depth
    if min(n, depth, args.repeats) < 1:
        parser.error("all arguments must be positive")
    rng = np.random.default_rng(6)
    a, b = [
        DeviceBuffer.from_numpy(rng.standard_normal((n, n), dtype=np.float32))
        for _ in range(2)
    ]
    outputs = [DeviceBuffer(n * n) for _ in range(depth)]

    def blocking():
        start = perf_counter_ns()
        for out in outputs:
            matmul_resident_mps(a, b, out, n, n, n)
        return (perf_counter_ns() - start) / depth / 1000

    def queued():
        start = perf_counter_ns()
        jobs = [
            matmul_resident_mps_async(a, b, out, n, n, n) for out in outputs
        ]
        submitted = perf_counter_ns()
        for job in jobs:
            job.wait()
            job.close()
        return (submitted - start) / depth / 1000, (
            perf_counter_ns() - start
        ) / depth / 1000

    blocking()
    ref = outputs[0].download().view("u4")
    poison = np.full(n * n, np.nan, dtype=np.float32)
    for out in outputs:
        out.upload(poison)
    queued()
    for out in outputs:
        np.testing.assert_array_equal(out.download().view("u4"), ref)
    samples = [(blocking(), *queued()) for _ in range(args.repeats)]
    sync, submit, total = map(median, zip(*samples))
    print(f"{device_name()} n={n} depth={depth} repeats={args.repeats}")
    print(
        f"median us/product: blocking={sync:.2f} submit-only={submit:.2f} "
        f"async-including-waits={total:.2f} speedup={sync / total:.2f}x"
    )


if __name__ == "__main__":
    main()
