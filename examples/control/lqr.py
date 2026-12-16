"""Finite-horizon discrete LQR over thousands of parallel scenarios (Track B, B4).

The Riccati backward pass

    S_t   = R + B^T P_{t+1} B                     (SPD, nu x nu)
    K_t   = S_t^{-1} B^T P_{t+1} A                 <- jaxmetal.bsolve.solve(S_t, ., spd=True)
    P_t   = Q + K_t^T R K_t + (A - B K_t)^T P_{t+1} (A - B K_t)     (Joseph form)

is written in JAX (lax.scan over the horizon) and every S_t^{-1} is a batched GPU
Cholesky solve, one GPU thread per (scenario, column of B^T P A). The Joseph form
keeps P symmetric positive semi-definite in f32 where the textbook
`Q + A^T P A - A^T P B K` loses symmetry to cancellation.

Verified against `scipy.linalg.solve_discrete_are` in tests/python/test_control.py.

Run:  .venv/bin/python examples/control/lqr.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

# (nx, nu) groups; 4 x 1024 = 4096 scenarios. Batched solves need one n per call,
# so scenarios with the same dimensions are batched together.
GROUPS = ((2, 1), (4, 2), (6, 3), (8, 4))
PER_GROUP = 1024
R_SCALE = 0.1
MAX_CL_RADIUS = 0.9        # scenario screens, see make_scenarios
MAX_P_NORM = 1e3


def make_scenarios(nx, nu, count, seed):
    """Random stable *and unstable* (A, B) pairs, Q = I, R = 0.1 I. f64.

    A has spectral radius drawn from U[0.6, 1.4], so half the scenarios are
    open-loop unstable. Scenarios whose *optimal* closed loop (from scipy's DARE)
    decays slower than MAX_CL_RADIUS are redrawn: they are not wrong, but a 200-step
    rollout cannot show a 1e3x decay for them, so they would test patience rather
    than the solver. Scenarios with ||P_dare|| > MAX_P_NORM (an unstable mode that is
    nearly uncontrollable) are also redrawn: the f32 Riccati recursion overflows on
    them whichever solver is used -- measured with jnp.linalg.solve as well, e.g.
    ||P_dare|| = 3e5 goes non-finite at t ~ 310 -- so they test f32, not bsolve.
    The redraw rate is returned so the doc can report it.
    """
    from scipy.linalg import solve_discrete_are
    rng = np.random.default_rng(seed)
    As, Bs, Ps, Ks = [], [], [], []
    drawn = 0
    Q, R = np.eye(nx), R_SCALE * np.eye(nu)
    while len(As) < count:
        drawn += 1
        A = rng.standard_normal((nx, nx))
        A *= rng.uniform(0.6, 1.4) / np.max(np.abs(np.linalg.eigvals(A)))
        B = rng.standard_normal((nx, nu))
        try:
            P = solve_discrete_are(A, B, Q, R)
        except (np.linalg.LinAlgError, ValueError):
            continue
        if np.abs(P).max() > MAX_P_NORM:
            continue
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        if np.max(np.abs(np.linalg.eigvals(A - B @ K))) > MAX_CL_RADIUS:
            continue
        As.append(A); Bs.append(B); Ps.append(P); Ks.append(K)
    return dict(A=np.array(As), B=np.array(Bs), Q=Q, R=R, P_dare=np.array(Ps),
                K_dare=np.array(Ks), redraw_rate=1.0 - count / drawn)


def riccati(A, B, Q, R, Qf, horizon: int, solver=None):
    """Batched finite-horizon Riccati recursion in JAX (f32).

    A [S,nx,nx], B [S,nx,nu], Q [nx,nx], R [nu,nu], Qf [nx,nx].
    Returns (Ks [horizon,S,nu,nx] with Ks[0] = K_0, P0 [S,nx,nx]).
    `solver(S, G)` defaults to jaxmetal.bsolve.solve(S, G, spd=True).
    """
    import jax
    import jax.numpy as jnp
    from jaxmetal import bsolve

    if solver is None:
        solver = lambda S, G: bsolve.solve(S, G, spd=True)       # noqa: E731
    A = jnp.asarray(A, jnp.float32); B = jnp.asarray(B, jnp.float32)
    Q = jnp.asarray(Q, jnp.float32); R = jnp.asarray(R, jnp.float32)
    P_T = jnp.broadcast_to(jnp.asarray(Qf, jnp.float32), A.shape)
    Bt, At = jnp.swapaxes(B, -1, -2), jnp.swapaxes(A, -1, -2)

    def step(P, _):
        PB = P @ B
        S = R + Bt @ PB                                  # [S,nu,nu]
        G = Bt @ (P @ A)                                 # [S,nu,nx]
        K = solver(S, G)                                 # S^-1 G on the GPU
        Acl = A - B @ K
        P = Q + jnp.swapaxes(K, -1, -2) @ R @ K + jnp.swapaxes(Acl, -1, -2) @ P @ Acl
        P = 0.5 * (P + jnp.swapaxes(P, -1, -2))
        return P, K

    P0, Ks = jax.lax.scan(step, P_T, None, length=horizon)
    return Ks[::-1], P0                                  # scan ran t = T-1 ... 0


def rollout_cost(A, B, Q, R, Qf, Ks, x0):
    """Simulate x_{t+1} = (A - B K_t) x_t in f64 and return (cost, ||x_t|| trace)."""
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    Ks = np.asarray(Ks, np.float64)
    x = np.asarray(x0, np.float64)
    cost = np.zeros(x.shape[0])
    norms = [np.linalg.norm(x, axis=-1)]
    for K in Ks:
        u = -np.einsum("sij,sj->si", K, x)
        cost += np.einsum("si,ij,sj->s", x, Q, x) + np.einsum("si,ij,sj->s", u, R, u)
        x = np.einsum("sij,sj->si", A, x) + np.einsum("sij,sj->si", B, u)
        norms.append(np.linalg.norm(x, axis=-1))
    cost += np.einsum("si,ij,sj->s", x, Qf, x)
    return cost, np.array(norms)


def main():
    import jax
    horizon = 500
    print(f"LQR: {len(GROUPS) * PER_GROUP} scenarios, horizon {horizon}, "
          f"Riccati solves on the GPU (bsolve spd=True)")
    for gi, (nx, nu) in enumerate(GROUPS):
        sc = make_scenarios(nx, nu, PER_GROUP, seed=gi)
        f = jax.jit(lambda A, B: riccati(A, B, sc["Q"], sc["R"], sc["Q"], horizon))
        Ks, P0 = f(sc["A"], sc["B"]); jax.block_until_ready(Ks)
        t = time.perf_counter(); Ks, P0 = f(sc["A"], sc["B"]); jax.block_until_ready(Ks)
        dt = time.perf_counter() - t
        K0 = np.asarray(Ks[0], np.float64)
        rel = (np.linalg.norm(K0 - sc["K_dare"], axis=(1, 2))
               / np.linalg.norm(sc["K_dare"], axis=(1, 2)))
        rad = np.max(np.abs(np.linalg.eigvals(sc["A"] - sc["B"] @ K0)), axis=-1)
        print(f"  nx={nx} nu={nu}: {dt * 1e3:7.1f} ms   max rel|K0-K_dare| {rel.max():.2e}   "
              f"max closed-loop |eig| {rad.max():.3f}   redraw {sc['redraw_rate']:.0%}")


if __name__ == "__main__":
    main()
