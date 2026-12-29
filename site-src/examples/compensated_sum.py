"""Neumaier compensated summation in float32 on the GPU.

Apple GPUs have no float64, so "accumulate in double" is not available on-device.
metalsci.reduce_sum(..., compensated=True) carries the rounding error alongside
the sum. This builds the adversarial input from benchmarks/core/bench_reduce.py --
1e8 in every GPU thread's first grid-stride slot, then ones, which are below
the f32 ulp of 1e8 (8) -- and compares the relative error of the compensated
sum, the plain GPU tree sum and numpy's pairwise f32 sum. The tree sum drops
every +1 inside a thread; compensation keeps them.

    .venv/bin/python compensated_sum.py
"""
import numpy as np

import metalsci

n = 1 << 24                  # 16.7M elements, 67 MB
GRID_STRIDE = 512 * 256      # threads in the default reduce launch
x = np.ones(n, np.float32)
x[:GRID_STRIDE] = 1e8
exact = float(np.sum(x, dtype=np.float64))


def rel(v):
    return abs(float(v) - exact) / abs(exact)


comp = metalsci.reduce_sum(x, compensated=True)
tree = metalsci.reduce_sum(x, compensated=False)
pairwise = np.sum(x, dtype=np.float32)

print(f"n = {n:,}   float64 reference = {exact:.10g}")
print(f"{'method':<28}{'value':>18}{'rel. error':>14}")
for name, v in [("GPU compensated (Neumaier)", comp),
                ("GPU tree sum", tree),
                ("numpy f32 pairwise", pairwise)]:
    print(f"{name:<28}{float(v):>18.10g}{rel(v):>14.2e}")
print(f"\nfloat32 machine epsilon: {np.finfo(np.float32).eps:.2e}")

assert rel(comp) <= rel(tree), "compensation should not lose to the tree sum"
