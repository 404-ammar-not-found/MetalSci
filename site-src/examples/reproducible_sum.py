"""Bitwise-reproducible f32 sums on the Apple GPU.

A float32 sum normally depends on the order of the additions: permute the input,
change the thread count or split the work differently and the last bits move.
metalsci.repro returns the correctly rounded exact sum, so every ordering and
launch shape, on the GPU and on the CPU reference, gives one bit pattern.

Run from a MetalSci source checkout after building the native library:
    .venv/bin/python reproducible_sum.py
"""
import numpy as np

import metalsci


def bits(v):
    return f"0x{np.float32(v).view(np.uint32):08x}"


rng = np.random.default_rng(0)
n = 1 << 20
# Heavy cancellation: large values of both signs plus small ones.
x = np.concatenate([rng.standard_normal(n // 2) * 1e6,
                    rng.standard_normal(n // 2)]).astype(np.float32)
exact = float(np.sum(x.astype(np.float64)))  # exact here: 1M f32 values fit in f64

print(f"n = {n:,}   float64 reference = {exact:.9g}")
print()
print("Plain float32 sums under reordering (numpy.sum, pairwise):")
naive = set()
for seed in range(5):
    p = np.random.default_rng(seed).permutation(n)
    s = np.sum(x[p], dtype=np.float32)
    naive.add(bits(s))
    print(f"  permutation {seed}: {s:.9g}  bits {bits(s)}")
print(f"  -> {len(naive)} distinct bit patterns")
print()

print("metalsci.repro.sum under reordering and launch shapes:")
repro = set()
for seed in range(5):
    p = np.random.default_rng(seed).permutation(n)
    repro.add(bits(metalsci.repro.sum(x[p])))
for groups, tg in [(1, 32), (7, 64), (64, 256), (0, 0), (1024, 1024)]:
    repro.add(bits(metalsci.repro.sum(x, groups=groups, tg=tg)))
cpu = metalsci.repro.sum(x, device="cpu")
repro.add(bits(cpu))
print(f"  value {cpu:.9g}  bits {bits(cpu)}")
print(f"  -> {len(repro)} distinct bit pattern(s) across 5 permutations, "
      f"5 launch shapes and the CPU reference")
print(f"  float64 reference rounded to f32: bits {bits(np.float32(exact))}")

assert len(repro) == 1, "reproducible sum changed bits"
