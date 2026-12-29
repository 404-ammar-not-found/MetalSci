"""Solve a dense SPD system to float64 accuracy with an f32 GPU factor.

Metal has no float64. metalsci.solve(device="gpu") factors A in float32 on the
GPU and then corrects the answer with float64 residuals (iterative refinement).
reproducible=True computes each residual with the exact, order-independent
Metal kernel. Always check info.converged before trusting x.

    .venv/bin/python refined_solve.py
"""
import numpy as np

import metalsci

rng = np.random.default_rng(42)
n = 512
Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
eigs = np.logspace(0, 3, n)                   # condition number 1e3
A = (Q * eigs) @ Q.T
A = (A + A.T) / 2                             # exactly symmetric
x_true = rng.standard_normal(n)
b = A @ x_true


def fwd(x):
    return np.linalg.norm(x - x_true) / np.linalg.norm(x_true)


x, info = metalsci.solve(A, b, device="gpu", reproducible=True, return_info=True)
if not info.converged:
    raise SystemExit(f"refinement did not converge: {info}")

x32 = np.linalg.solve(A.astype(np.float32), b.astype(np.float32))
x64 = np.linalg.solve(A, b)

print(f"n = {n}, cond(A) = {np.linalg.cond(A):.2e}")
print(f"device = {info.device}, refinement steps = {info.iters}, "
      f"backward error = {info.final_bwd_err:.2e}")
print()
print(f"{'solver':<34}{'forward error':>14}")
print(f"{'float32 LAPACK (numpy)':<34}{fwd(x32):>14.2e}")
print(f"{'MetalSci f32 GPU factor + refine':<34}{fwd(x):>14.2e}")
print(f"{'float64 LAPACK (numpy)':<34}{fwd(x64):>14.2e}")

assert fwd(x) < 1e-10
