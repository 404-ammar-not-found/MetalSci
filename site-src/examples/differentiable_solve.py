"""Differentiate through 4,096 tiny GPU solves with JAX.

metalsci.bsolve.solve is a jax.jit-compatible XLA FFI call with a custom reverse
rule: for A x = b and cotangent g it solves A^T v = g, then dA = -v x^T, db = v.
This checks the f32 gradient against the same formula evaluated in float64 with
numpy, against pure-JAX jnp.linalg.solve (also f32), and against a central
finite difference. Requires the jax extra and an FFI-enabled build
(cmake ... -DJAX_FFI_INCLUDE_DIR=...).

    .venv/bin/python differentiable_solve.py
"""
import jax
import jax.numpy as jnp
import numpy as np

from metalsci import bsolve

if not bsolve.available():
    raise SystemExit("bsolve FFI not available: rebuild with -DJAX_FFI_INCLUDE_DIR")

rng = np.random.default_rng(11)
batch, n = 4096, 4
A64 = rng.standard_normal((batch, n, n)) + 2 * n * np.eye(n)  # well conditioned
b64 = rng.standard_normal((batch, n))
w64 = rng.standard_normal((batch, n))
A, b, w = (jnp.asarray(v, jnp.float32) for v in (A64, b64, w64))


def loss_metal(A, b):
    return jnp.sum(w * bsolve.solve(A, b))


def loss_jax(A, b):
    return jnp.sum(w * jnp.linalg.solve(A, b[..., None])[..., 0])


gA, gb = jax.jit(jax.grad(loss_metal, argnums=(0, 1)))(A, b)
jA, jb = jax.grad(loss_jax, argnums=(0, 1))(A, b)

# float64 reference gradient of L = sum(w * x): v = A^-T w, dA = -v x^T, db = v.
x64 = np.linalg.solve(A64, b64[..., None])[..., 0]
v64 = np.linalg.solve(np.swapaxes(A64, -1, -2), w64[..., None])[..., 0]
rA, rb = -v64[..., :, None] * x64[..., None, :], v64


def rel(a, r):
    a = np.asarray(a, np.float64)
    return float(np.linalg.norm(a - r) / np.linalg.norm(r))


print(f"{batch:,} systems of size {n}x{n}")
print(f"{'gradient':<10}{'MetalSci vs f64':>18}{'jnp.linalg (f32) vs f64':>26}")
print(f"{'dL/dA':<10}{rel(gA, rA):>18.2e}{rel(jA, rA):>26.2e}")
print(f"{'dL/db':<10}{rel(gb, rb):>18.2e}{rel(jb, rb):>26.2e}")

# Central finite difference along a random direction, in float64 on the host.
dA = rng.standard_normal((batch, n, n))


def f(M):
    return float(np.sum(w64 * np.linalg.solve(M, b64[..., None])[..., 0]))


h = 1e-6
fd = (f(A64 + h * dA) - f(A64 - h * dA)) / (2 * h)
ad = float(np.sum(np.asarray(gA, np.float64) * dA))
print(f"\ndirectional derivative  autodiff {ad:.6f}  finite diff {fd:.6f}  "
      f"rel diff {abs(ad - fd) / abs(fd):.1e}")
assert rel(gA, rA) < 1e-5 and rel(gb, rb) < 1e-5
