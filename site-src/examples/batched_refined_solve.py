"""Refine 100,000 tiny linear systems to float64 accuracy in one GPU dispatch.

metalsci.refine.batched_solve factors every n x n system (n = 2..8) on its own
GPU thread and refines the answer inside the same dispatch. The result is
compared with numpy's float64 LAPACK and the plain f32 GPU solve.
Timings are warm medians and depend on your machine.

    .venv/bin/python batched_refined_solve.py
"""
import time

import numpy as np

import metalsci

rng = np.random.default_rng(7)
batch, n = 100_000, 6
A = rng.standard_normal((batch, n, n)) + n * np.eye(n)
x_true = rng.standard_normal((batch, n))
b = np.einsum("bij,bj->bi", A, x_true)


def median_ms(f, reps=7):
    f()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return 1e3 * float(np.median(ts))


def fwd(x):
    return np.linalg.norm(x - x_true, axis=1) / np.linalg.norm(x_true, axis=1)


x_ref, info = metalsci.refine.batched_solve(A, b, return_info=True)
x_f32 = metalsci.batched_solve(A, b, device="gpu")
x_np = np.linalg.solve(A, b[..., None])[..., 0]

print(f"{batch:,} systems of size {n}x{n}")
print(f"{'solver':<26}{'median fwd err':>16}{'max fwd err':>14}{'ms':>9}")
rows = [
    ("f32 GPU batched_solve", x_f32,
     median_ms(lambda: metalsci.batched_solve(A, b, device="gpu"))),
    ("refined GPU (3 limbs)", x_ref,
     median_ms(lambda: metalsci.refine.batched_solve(A, b))),
    ("numpy f64 LAPACK", x_np,
     median_ms(lambda: np.linalg.solve(A, b[..., None]))),
]
for name, x, ms in rows:
    e = fwd(x)
    print(f"{name:<26}{np.median(e):>16.2e}{e.max():>14.2e}{ms:>9.2f}")

# info holds per-system diagnostics: check them before using the solutions.
print(f"\nrefined systems converged: {int(info['converged'].sum()):,} / {batch:,}")
print(f"singular systems flagged (pivmin == 0): {int((info['pivmin'] == 0).sum())}")
assert info["converged"].all() and np.median(fwd(x_ref)) < 1e-14
