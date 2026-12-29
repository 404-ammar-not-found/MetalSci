"""MPPI stabilisation of an inverted cart-pole with GPU batched solves.

Model-predictive path integral control: every tick, K = 4096 perturbed control
sequences are rolled out over a short horizon through the cart-pole dynamics of
`sysid.py` (theta = 0 upright here), each integrator step solving the 2x2 mass
matrix system with `metalsci.bsolve.solve(..., spd=True)`. The sequences are
averaged with weights softmax(-cost / lambda), the first control is applied to
the plant, and the plan is shifted.

All 20 test episodes run in lock-step, so a rollout step is ONE batched GPU solve
of 20 x 4096 = 81,920 systems. The plant itself is integrated with an independent
closed-form 2x2 inverse (Cramer's rule), so the controller's model and the "real"
system do not share the solver.

Run:  .venv/bin/python examples/control/mppi.py
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import sysid  # noqa: E402  (cart-pole dynamics)

M_CART = 1.0
DT = 0.02
U_MAX = 20.0


def plant_step(q, v, u):
    """Reference plant: same equations, explicit 2x2 inverse, no bsolve."""
    import jax.numpy as jnp

    M = sysid.mass_matrix(jnp.full(u.shape, M_CART), q[..., 1])
    f = sysid.forces(q, v, u, gravity_sign=+1.0)
    det = M[..., 0, 0] * M[..., 1, 1] - M[..., 0, 1] * M[..., 1, 0]
    a0 = (M[..., 1, 1] * f[..., 0] - M[..., 0, 1] * f[..., 1]) / det
    a1 = (M[..., 0, 0] * f[..., 1] - M[..., 1, 0] * f[..., 0]) / det
    v = v + DT * jnp.stack([a0, a1], -1)
    return q + DT * v, v


def stage_cost(q, v, u):
    x, th = q[..., 0], q[..., 1]
    return (
        10.0 * th**2
        + 1.0 * x**2
        + 0.1 * v[..., 0] ** 2
        + 0.1 * v[..., 1] ** 2
        + 1e-3 * u**2
    )


def make_controller(
    n_samples=4096, horizon=30, sigma=6.0, lam=1.0, solver=None
):
    """Returns tick(q [E,2], v [E,2], U [E,H], key) -> (u0 [E], U_shifted [E,H])."""
    import jax
    import jax.numpy as jnp

    def tick(q, v, U, key):
        E = q.shape[0]
        eps = sigma * jax.random.normal(
            key, (E, n_samples, horizon), jnp.float32
        )
        Us = jnp.clip(U[:, None, :] + eps, -U_MAX, U_MAX)  # [E,K,H]
        qk = jnp.broadcast_to(q[:, None, :], (E, n_samples, 2))
        vk = jnp.broadcast_to(v[:, None, :], (E, n_samples, 2))
        m = jnp.full((E, n_samples), M_CART, jnp.float32)

        def body(carry, u):
            qk, vk, c = carry
            # one GPU batched solve of E*K 2x2 systems per horizon step
            qk, vk = sysid.step(m, qk, vk, u, solver, gravity_sign=+1.0, dt=DT)
            return (qk, vk, c + stage_cost(qk, vk, u)), None

        (qk, vk, cost), _ = jax.lax.scan(
            body, (qk, vk, jnp.zeros((E, n_samples))), jnp.moveaxis(Us, -1, 0)
        )
        cost = cost + 10.0 * stage_cost(
            qk, vk, jnp.zeros_like(cost)
        )  # terminal
        w = jax.nn.softmax(
            -(cost - cost.min(axis=1, keepdims=True)) / lam, axis=1
        )
        U = jnp.einsum("ek,ekh->eh", w, Us)
        u0 = U[:, 0]
        U = jnp.concatenate([U[:, 1:], jnp.zeros((E, 1), U.dtype)], axis=1)
        return u0, U

    return tick


def initial_states(n=20, seed=0):
    rng = np.random.default_rng(seed)
    q0 = np.stack([rng.uniform(-0.5, 0.5, n), rng.uniform(-0.4, 0.4, n)], -1)
    v0 = rng.uniform(-0.3, 0.3, (n, 2))
    return q0.astype(np.float32), v0.astype(np.float32)


def run(
    n_episodes=20, ticks=300, n_samples=4096, horizon=30, seed=0, solver=None
):
    """Closed loop for all episodes at once. Returns dict of trajectories (numpy)."""
    import jax
    import jax.numpy as jnp

    tick = make_controller(n_samples, horizon, solver=solver)

    @jax.jit
    def closed_loop(q, v, key):
        def body(carry, k):
            q, v, U = carry
            u, U = tick(q, v, U, k)
            q, v = plant_step(q, v, u)
            return (q, v, U), (q, v, u)

        keys = jax.random.split(key, ticks)
        U0 = jnp.zeros((q.shape[0], horizon), jnp.float32)
        _, (qs, vs, us) = jax.lax.scan(body, (q, v, U0), keys)
        return qs, vs, us

    q0, v0 = initial_states(n_episodes, seed)
    key = jax.random.PRNGKey(seed)
    t = time.perf_counter()
    qs, vs, us = closed_loop(jnp.asarray(q0), jnp.asarray(v0), key)
    qs = np.asarray(qs)
    wall = time.perf_counter() - t
    return dict(
        q0=q0,
        v0=v0,
        qs=qs,
        vs=np.asarray(vs),
        us=np.asarray(us),
        wall=wall,
        ticks=ticks,
        closed_loop=closed_loop,
    )


def main():
    import jax.numpy as jnp

    r = run()
    th = r["qs"][..., 1]
    print(
        f"MPPI: 20 episodes x 4096 rollouts x 30-step horizon, 300 ticks "
        f"(first call incl. compile {r['wall']:.2f} s)"
    )
    q0, v0 = initial_states()
    import jax

    t = time.perf_counter()
    out = r["closed_loop"](
        jnp.asarray(q0), jnp.asarray(v0), jax.random.PRNGKey(0)
    )
    np.asarray(out[0])
    dt = time.perf_counter() - t
    print(
        f"  steady-state: {dt:.2f} s -> {300 / dt:.1f} ticks/s for 20 episodes in lock-step "
        f"({20 * 300 / dt:.0f} episode-ticks/s)"
    )
    print(
        f"  initial |theta| max {np.abs(q0[:, 1]).max():.3f} rad; final |theta| max "
        f"{np.abs(th[-1]).max():.4f} rad; max over last 50 ticks {np.abs(th[-50:]).max():.4f}"
    )


if __name__ == "__main__":
    main()
