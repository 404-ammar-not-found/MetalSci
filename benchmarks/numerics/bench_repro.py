"""Reproducible reductions: cost against the tree and Neumaier sums.

All three sums run on the same resident f32 buffer, so the timings measure the
reduction, not a host copy. Each is the best of `--reps` end-to-end calls
(encode + submit + wait + read the scalar), which includes the ~0.1-0.2 ms
command-buffer round trip that dominates small sizes.

    tree      reduce_sum(compensated=False)  uncompensated, NOT reproducible
    neumaier  reduce_sum(compensated=True)   accurate, NOT reproducible
    repro     metalsci.repro.sum             exact integer superaccumulator:
                                             correctly rounded AND bitwise reproducible

GB/s = 4 bytes * n / time (dot: 8 bytes * n). Also prints the repro dot rate and a
launch-shape sweep for the repro sum at 2^24.

Run: .venv/bin/python benchmarks/numerics/bench_repro.py [--max-log2 26] [--reps 20]
"""

from __future__ import annotations

import argparse

import numpy as np

import metalsci
from metalsci import repro


if __package__:
    from .._timing import best
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _timing import best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-log2", type=int, default=16)
    ap.add_argument("--max-log2", type=int, default=26)
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()

    print(f"device: {metalsci.device_name()}")
    print("\nsum, resident f32 (GB/s; time in ms)")
    print(
        f"{'n':>10} | {'tree':>14} | {'neumaier':>14} | {'repro':>14} | repro/tree"
    )
    print("-" * 78)
    rng = np.random.default_rng(0)
    for lg in range(args.min_log2, args.max_log2 + 1, 2):
        n = 1 << lg
        x = rng.standard_normal(n).astype(np.float32)
        buf = metalsci.DeviceBuffer.from_numpy(x)
        t_tree = best(
            lambda: metalsci.reduce_sum_resident(buf, n, compensated=False),
            args.reps,
        )
        t_neu = best(
            lambda: metalsci.reduce_sum_resident(buf, n, compensated=True),
            args.reps,
        )
        t_rep = best(lambda: repro.sum_resident(buf, n), args.reps)
        gb = lambda t: 4 * n / t / 1e9  # noqa: E731
        print(
            f"{'2^%d' % lg:>10} | {gb(t_tree):6.1f} {t_tree * 1e3:6.3f} | "
            f"{gb(t_neu):6.1f} {t_neu * 1e3:6.3f} | {gb(t_rep):6.1f} {t_rep * 1e3:6.3f} | "
            f"{t_rep / t_tree:5.2f}x"
        )
        buf.free()

    print("\nrepro dot, resident (GB/s over both vectors; time in ms)")
    for lg in (20, 22, 24):
        n = 1 << lg
        x = rng.standard_normal(n).astype(np.float32)
        y = rng.standard_normal(n).astype(np.float32)
        bx, by = (
            metalsci.DeviceBuffer.from_numpy(x),
            metalsci.DeviceBuffer.from_numpy(y),
        )
        t = best(lambda: repro.dot_resident(bx, by, n), args.reps)
        print(
            f"{'2^%d' % lg:>10} | {8 * n / t / 1e9:6.1f} GB/s {t * 1e3:7.3f} ms | {n / t / 1e9:6.2f} Gelem/s"
        )
        bx.free()
        by.free()

    n = 1 << 24
    x = rng.standard_normal(n).astype(np.float32)
    buf = metalsci.DeviceBuffer.from_numpy(x)
    print(
        "\nrepro sum launch sweep at 2^24 (ms; bits identical across all rows)"
    )
    bits = set()
    for g, tg in [
        (64, 256),
        (256, 256),
        (512, 256),
        (1024, 256),
        (2048, 256),
        (4096, 256),
        (1024, 128),
        (1024, 512),
        (1024, 1024),
    ]:
        t = best(
            lambda: repro.sum_resident(buf, n, groups=g, tg=tg), args.reps
        )
        bits.add(
            int(
                np.float32(repro.sum_resident(buf, n, groups=g, tg=tg)).view(
                    np.uint32
                )
            )
        )
        print(
            f"  groups={g:5d} tg={tg:5d}: {t * 1e3:7.3f} ms  {4 * n / t / 1e9:6.1f} GB/s"
        )
    print(f"  distinct result bits: {len(bits)}")
    buf.free()


if __name__ == "__main__":
    main()
