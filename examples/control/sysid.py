"""System identification by gradient descent *through* the GPU solver (Track B, B6).

Plant: a cart-pole (pendulum hanging below a cart; theta = 0 is straight down).
Its equations of motion have a genuinely coupled, configuration-dependent mass
matrix, so every integrator step needs a 2x2 linear solve:

    M(q) qdd = f(q, qd, u)
    M(q) = [[m_c + m_p,          m_p l cos th],
            [m_p l cos th,       m_p l^2     ]]
    f    = [u + m_p l thd^2 sin th - c_x xd,
            -m_p g l sin th - c_th thd]

Semi-implicit Euler:  qdd = bsolve.solve(M, f, spd=True);  v += dt qdd;  q += dt v.

Ground-truth trajectories come from an independent NumPy f64 simulator with the
true cart mass m_c* = 1.3 and a fixed random force input. Identification starts from
m_c = 0.5 and runs Adam (hand-written; optax is not a dependency) on the trajectory
MSE, with jax.grad flowing through every bsolve call -- forward solves and the
transposed backward solves both run on the GPU.

Run:  .venv/bin/python examples/control/sysid.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

M_POLE, LENGTH, GRAVITY = 0.3, 0.6, 9.81
C_X, C_TH = 0.05, 0.02            # viscous damping on cart / joint
DT = 0.02
M_TRUE = 1.3


# ------------------------------------------------------------------ dynamics (JAX)
def mass_matrix(m_cart, th):
    """[..., 2, 2] SPD mass matrix (for m_cart > 0)."""
    import jax.numpy as jnp
    c = M_POLE * LENGTH * jnp.cos(th)
    row0 = jnp.stack([m_cart + M_POLE, c], axis=-1)
    row1 = jnp.stack([c, jnp.full_like(th, M_POLE * LENGTH ** 2)], axis=-1)
    return jnp.stack([row0, row1], axis=-2)


def forces(q, v, u, gravity_sign=-1.0):
    """Generalised forces. gravity_sign=-1: theta=0 hangs down; +1: theta=0 is upright."""
    import jax.numpy as jnp
    th, xd, thd = q[..., 1], v[..., 0], v[..., 1]
    f0 = u + M_POLE * LENGTH * thd ** 2 * jnp.sin(th) - C_X * xd
    f1 = gravity_sign * M_POLE * GRAVITY * LENGTH * jnp.sin(th) - C_TH * thd
    return jnp.stack([f0, f1], axis=-1)


def step(m_cart, q, v, u, solver=None, gravity_sign=-1.0, dt=DT):
    """One semi-implicit Euler step for a batch. q, v [..., 2]; m_cart, u [...]."""
    from jaxmetal import bsolve
    if solver is None:
        solver = lambda M, f: bsolve.solve(M, f, spd=True)       # noqa: E731
    qdd = solver(mass_matrix(m_cart, q[..., 1]), forces(q, v, u, gravity_sign))
    v = v + dt * qdd
    q = q + dt * v
    return q, v


def simulate(m_cart, us, q0, v0, solver=None):
    """Roll out. m_cart [S], us [T,S], q0/v0 [S,2] -> positions [T,S,2]. f32, JAX."""
    import jax
    import jax.numpy as jnp
    m_cart = jnp.asarray(m_cart, jnp.float32)

    def body(carry, u):
        q, v = step(m_cart, *carry, u, solver)
        return (q, v), q

    _, qs = jax.lax.scan(body, (jnp.asarray(q0, jnp.float32), jnp.asarray(v0, jnp.float32)),
                         jnp.asarray(us, jnp.float32))
    return qs


# ------------------------------------------------------------- reference (NumPy f64)
def simulate_np(m_cart, us, q0, v0):
    m_cart = np.asarray(m_cart, np.float64)
    q, v = np.array(q0, np.float64), np.array(v0, np.float64)
    out = []
    for u in us:
        th, xd, thd = q[:, 1], v[:, 0], v[:, 1]
        c = M_POLE * LENGTH * np.cos(th)
        M = np.empty(th.shape + (2, 2))
        M[:, 0, 0] = m_cart + M_POLE; M[:, 0, 1] = M[:, 1, 0] = c; M[:, 1, 1] = M_POLE * LENGTH ** 2
        f = np.stack([u + M_POLE * LENGTH * thd ** 2 * np.sin(th) - C_X * xd,
                      -M_POLE * GRAVITY * LENGTH * np.sin(th) - C_TH * thd], -1)
        v = v + DT * np.linalg.solve(M, f[..., None])[..., 0]
        q = q + DT * v
        out.append(q.copy())
    return np.array(out)


def make_data(m_true, steps=100, seed=0):
    """Fixed-seed excitation and the f64 ground-truth trajectories for each system."""
    m_true = np.atleast_1d(np.asarray(m_true, np.float64))
    S = m_true.shape[0]
    rng = np.random.default_rng(seed)
    us = rng.normal(0.0, 3.0, size=(steps, S))
    q0 = rng.normal(0.0, 0.3, size=(S, 2))
    v0 = rng.normal(0.0, 0.3, size=(S, 2))
    return dict(us=us, q0=q0, v0=v0, qs=simulate_np(m_true, us, q0, v0), m_true=m_true)


def loss_fn(m_cart, data, solver=None):
    """Sum over systems of each system's trajectory MSE (separable across systems)."""
    import jax.numpy as jnp
    qs = simulate(m_cart, data["us"], data["q0"], data["v0"], solver)
    err = qs - jnp.asarray(data["qs"], jnp.float32)
    return jnp.sum(jnp.mean(err ** 2, axis=(0, 2)))


def fit(data, m_init=0.5, iters=500, lr=0.05, lr_final=2e-4, solver=None):
    """Adam with a cosine-decayed step size. Returns (m [S], history of m).

    beta2 = 0.9 rather than the usual 0.999: with a long second-moment memory the
    step shrinks in proportion to the gradient as m approaches m*, and systems with
    m* near 2.0 (furthest from the 0.5 start) were still 0.13 short after 500 steps.
    Measured on 48 hardest/easiest systems: beta2=0.99 -> max err 4.6e-2,
    beta2=0.9 -> 1.1e-5.
    """
    import jax
    import jax.numpy as jnp
    S = data["m_true"].shape[0]
    vg = jax.jit(jax.value_and_grad(lambda m: loss_fn(m, data, solver)))
    m = jnp.full((S,), m_init, jnp.float32)
    mu = jnp.zeros_like(m); nu = jnp.zeros_like(m)
    b1, b2, eps = 0.9, 0.9, 1e-12
    hist = []
    for k in range(1, iters + 1):
        _, g = vg(m)
        mu = b1 * mu + (1 - b1) * g
        nu = b2 * nu + (1 - b2) * g * g
        a = lr_final + 0.5 * (lr - lr_final) * (1 + np.cos(np.pi * (k - 1) / iters))
        m = m - a * (mu / (1 - b1 ** k)) / (jnp.sqrt(nu / (1 - b2 ** k)) + eps)
        hist.append(np.asarray(m))
    return np.asarray(m), np.array(hist)


def main():
    data = make_data(M_TRUE)
    t = time.perf_counter()
    m, hist = fit(data)
    print(f"single system: m = {m[0]:.6f} (true {M_TRUE}), |err| = {abs(m[0] - M_TRUE):.2e}, "
          f"{time.perf_counter() - t:.1f} s for 500 Adam steps")
    rng = np.random.default_rng(1)
    data = make_data(rng.uniform(0.8, 2.0, size=1024), seed=1)
    t = time.perf_counter()
    m, _ = fit(data)
    err = np.abs(m - data["m_true"])
    print(f"1024 systems: max |m - m*| = {err.max():.2e}, median {np.median(err):.2e}, "
          f"{time.perf_counter() - t:.1f} s")


if __name__ == "__main__":
    main()
